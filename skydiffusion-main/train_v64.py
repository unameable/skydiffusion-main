"""Joint WHU fine-tuning followed by a separate fit of the discrete-move heads."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from bev.dataset import load_frame, WHUOMVSDataset
from bev.depth_feature_inference import install_depth_feature_residual
from bev.guided_voxel_gaussian import GuidedVoxelGaussian
from bev.height import target_world_height
from bev.local_reliability import signals_from_probabilities, tile_means, _smooth_tiles
from bev.output_blend import _features
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
from bev.source_depth import source_depth_loss
from bev.source_depth_data import SourceDepthDataset
from bev.trainable_depth_features import enable_trainable_depth

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "results" / "gs_pair_rank_20261214" / "replica" / "replica_checkpoints.json"
SPLITS = ROOT / "data_splits" / "source_depth_spatial_20261118"
WHU = Path("G:/datasets/WHU_OMVS")
HW = (96, 192)


def initial_model():
    refs = json.loads(ARCHIVE.read_bytes())
    paths = {}
    for name in ("blend", "depth", "gauss"):
        filename, digest = refs[name]
        paths[name] = Path(filename)
        if sha256(paths[name].read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Archived {name} checkpoint changed")
    model = OutputBlendModel.from_state(torch.load(paths["blend"], map_location="cpu"))
    install_depth_feature_residual(model.guided, paths["depth"], paths["blend"])
    state = torch.load(paths["gauss"], map_location="cpu")
    head = GuidedVoxelGaussian(**state["config"])
    head.load_state_dict(state["model"])
    model.with_guided_voxel_gaussian(head)
    if not model.support_weighted:
        raise ValueError("Expected the three-view support-weighted Curve checkpoint")
    return model


class Gate(nn.Module):
    """Train the active affine gate, keeping its feature normalization fixed."""
    def __init__(self, policy):
        super().__init__()
        self.tile = policy["tile_size"]
        fit = policy["blend"]
        for name in ("center", "scale"):
            self.register_buffer(name, torch.tensor(fit[name]).view(1, -1, 1, 1))
        self.coef = nn.Parameter(torch.tensor(fit["coef"]).view(1, -1, 1, 1))
        self.bias = nn.Parameter(torch.tensor(fit["intercept"]))

    def forward(self, features):
        z = (features - self.center) / self.scale
        return (self.bias + (z * self.coef).sum(1, keepdim=True)).clamp(0., 1.)

    def export(self, policy):
        policy["blend"].update(coef=self.coef.detach().flatten().tolist(), intercept=self.bias.item())


class JointFront(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = initial_model().requires_grad_(True).train()
        enable_trainable_depth(self.core.guided)
        self.local = Gate(self.core.local_policy)
        self.output = Gate(self.core.output_policy)
        self.strength = nn.Parameter(torch.tensor([float(self.core.guided.strength)]))

    def forward(self, x):
        g = self.core.guided
        g.strength = self.strength[0]
        source = g.depth({k: x[k] for k in ("images", "K", "c2w")})
        surface, signals = signals_from_probabilities(
            x, g, source["log_probabilities"].exp(), return_surface=True)
        curve = support_weighted_predictions(self.core.single, x)["support_ABC"]
        guided = surface["rgb"]
        maps = _smooth_tiles(tile_means(signals, self.local.tile), self.local.tile, HW)
        local = torch.lerp(curve, guided, self.local(maps))
        weight = self.output(_features(signals, guided, local, self.output.tile))
        return torch.lerp(guided, local, weight), curve, surface, source, signals

    def export(self):
        self.local.export(self.core.local_policy)
        self.output.export(self.core.output_policy)
        self.core.guided.strength = self.strength.item()
        return self.core


def load_for_inference(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu")
    if state["kind"] != "whu_v64_joint":
        raise ValueError("Expected a WHU V6.4 front.pt")
    model = JointFront()
    model.load_state_dict(state["model"])
    return model.export().requires_grad_(False).eval().to(device)


def training_sample(ds, i):
    # SourceDepthDataset samples EXR at native depth-bin grid centres.
    sample = ds[i]
    rec = ds.samples[i]
    target = load_frame(ds.root / rec["area"], rec["target"], True, HW)
    sample["inputs"].update(target_hw=np.array(HW), target_K=target["K"].astype(np.float32),
                            target_c2w=target["c2w"].astype(np.float32))
    sample["supervision"].update(target_depth=target["depth"], valid=target["depth_valid"],
                                 rgb=target["rgb"].transpose(2, 0, 1).astype(np.float32) / 255.)
    return default_collate([sample])


def on_device(data, device):
    return {k: v.to(device) for k, v in data.items()}


def objective(net, x, y):
    rgb, curve, surface, depth, _ = net(x)
    target = y["rgb"]
    mse = F.mse_loss(rgb, target)
    aux = F.mse_loss(curve, target) + F.mse_loss(surface["rgb"], target)
    depth_loss, _ = source_depth_loss(depth, y, net.core.guided.depth.depth_values)
    label = target_world_height(x, y["target_depth"])
    valid = y["valid"] & torch.isfinite(label)
    height_loss = F.l1_loss(surface["height"][valid], label[valid]) if valid.any() else mse * 0
    # Full-frame RGB is primary. Retain direct supervision on both geometry branches.
    return mse + .1 * aux + .001 * depth_loss + .0002 * height_loss, mse


def parameter_groups(net, args):
    g = net.core.guided
    modules = dict(curve=net.core.single, height=g.sweep, mvs=g.depth.original,
                   dav2=g.depth.extractor, residual=g.depth.head, gaussian=g.voxel_gaussian,
                   local_gate=net.local, final_gate=net.output)
    groups = {k: [p for p in m.parameters() if p.requires_grad] for k, m in modules.items()}
    groups["strength"] = [net.strength]
    flat = [id(p) for params in groups.values() for p in params]
    if sorted(flat) != sorted(id(p) for p in net.parameters() if p.requires_grad):
        raise RuntimeError("Optimizer does not cover every active parameter exactly once")
    return [dict(name=k, params=v, lr=args.dav_lr if k == "dav2" else args.lr)
            for k, v in groups.items()]


def check_gradients(net, optimizer):
    missing = [k for k, p in net.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError(f"Disconnected parameters: {missing}")
    return {g["name"]: sum(p.grad.detach().norm().item() ** 2 for p in g["params"]) ** .5
            for g in optimizer.param_groups}


@torch.no_grad()
def validate(net, ds, device, smoke):
    net.eval()
    rows = {}
    for i in range(1 if smoke else len(ds)):
        rec = ds.samples[i]
        x = on_device(default_collate([ds[i]])["inputs"], device)
        target = load_frame(ds.root / rec["area"], rec["target"], False, HW)["rgb"]
        y = torch.tensor(target, device=device).permute(2, 0, 1)[None].float() / 255
        rgb, curve, surface, _, signals = net(x)
        if smoke:
            # Hold splats fixed: CUDA scatter and depth ties can change between renders.
            restored = net.export().fuse_candidate(curve, surface["rgb"], signals)["rgb"]
            torch.testing.assert_close(rgb, restored, rtol=1e-6, atol=1e-6)
        rows[rec["sample_id"]] = -10 * math.log10(max(F.mse_loss(rgb, y).item(), 1e-12))
    return rows


def save_atomic(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(args, out):
    torch.manual_seed(args.seed)
    train_ds = SourceDepthDataset(WHU / "train/train", SPLITS / "train_manifest.json", "train")
    val_ds = WHUOMVSDataset(WHU / "test/test", WHU / "geometry_validation_20_20261020/manifest.json",
                            "val", False, HW, 3)
    if len(train_ds) != 48 or len(val_ds) != 20:
        raise ValueError("WHU split sizes changed")
    net = JointFront().to(args.device)
    groups = parameter_groups(net, args)
    counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
    print("Active parameters:", counts, flush=True)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    start, best = 0, -math.inf
    if args.resume:
        previous = torch.load(out / "last.pt", map_location="cpu")
        if previous["smoke"] or previous["seed"] != args.seed:
            raise ValueError("Use a full run and its original seed to resume")
        net.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        start, best = previous["epoch"], previous["best"]
        del previous
    else:
        (out / "config.json").write_text(json.dumps(dict(
            options=vars(args), counts=counts, initial=json.loads(ARCHIVE.read_bytes()),
            training=[rec["sample_id"] for rec in train_ds.samples],
            validation=[rec["sample_id"] for rec in val_ds.samples]),
            indent=2, default=str), encoding="utf-8")
    cache = {}
    for epoch in range(start + 1, args.epochs + 1):
        order = list(range(2 if args.smoke else len(train_ds)))
        random.Random(args.seed + epoch).shuffle(order)
        net.train()
        for j, index in enumerate(order, 1):
            if index not in cache:
                cache[index] = training_sample(train_ds, index)
            batch = cache[index]
            optimizer.zero_grad(set_to_none=True)
            loss, mse = objective(net, on_device(batch["inputs"], args.device),
                                  on_device(batch["supervision"], args.device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {batch['sample_id']}")
            loss.backward()
            if j == 1:
                norms = check_gradients(net, optimizer)
                print("Gradient norms:", norms, flush=True)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if j == 1 or j % 8 == 0 or j == len(order):
                print(f"Epoch {epoch}/{args.epochs}  {j}/{len(order)}  loss={loss.item():.6f}  "
                      f"RGB MSE={mse.item():.6f}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        rows = validate(net, val_ds, args.device, args.smoke)
        score = sum(rows.values()) / len(rows)
        if not math.isfinite(score):
            raise RuntimeError("Non-finite validation score")
        report = dict(epoch=epoch, front_psnr=score, by_image=rows, gradient_norms=norms)
        if args.device == "cuda":
            report["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(report, allow_nan=False) + "\n")
        print(f"Area2 front PSNR ({len(rows)} images, before moves): {score:.4f} dB", flush=True)
        weights = dict(kind="whu_v64_joint", model=net.state_dict(), epoch=epoch,
                       seed=args.seed, smoke=args.smoke, front_psnr=score)
        if score > best:
            best = score
            save_atomic(out / "front.pt", weights)
        save_atomic(out / "last.pt", dict(**weights, optimizer=optimizer.state_dict(), best=best))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=5, help="Total front-end epochs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dav-lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--smoke", action="store_true", help="Two updates and a tiny correction-head fit")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--resume", type=Path, help="Resume an interrupted run from its last complete epoch")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use the WHU virtual environment or pass --device cpu")
    if args.epochs < 1 or not all(0 < x < math.inf for x in (args.lr, args.dav_lr)):
        p.error("Epochs and both learning rates must be positive and finite")
    if args.smoke:
        if args.resume:
            p.error("Smoke runs are separate from resumable training")
        args.epochs = 1
    prefix = "smoke_v64_" if args.smoke else "full_v64_"
    out = (args.resume or args.out or ROOT / "training_runs" /
           (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if args.resume:
        if not (out / "last.pt").is_file() or (out / "heads").exists():
            p.error("Expected an interrupted run with last.pt and no completed heads directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    print("Run:", out, flush=True)
    torch.set_num_threads(1)
    train(args, out)
    if args.device == "cuda":
        torch.cuda.empty_cache()
    heads = out / ("heads_" + datetime.now().strftime("%H%M%S_%f"))
    command = [sys.executable, "-B", "-X", "utf8", str(ROOT.parent / "retrain_heads.py"),
               "--checkpoint", str(out / "front.pt"), "--out", str(heads), "--device", args.device]
    subprocess.run(command + (["--smoke"] if args.smoke else []), check=True)
    heads.rename(out / "heads")
    print("Completed:", out)


if __name__ == "__main__":
    main()
