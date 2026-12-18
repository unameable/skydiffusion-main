"""CPU comparison on fixed training/validation manifests; GT warp is diagnostic only."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.baseline import SingleViewBEV
from bev.height import PlaneHeightWarp, inverse_warp, target_world_height, target_directions
from bev.dataset import WHUOMVSDataset


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_checkpoint(path, kind, expected_step):
    state = torch.load(path, map_location="cpu")
    if state["step"] != expected_step:
        raise ValueError("Checkpoint step differs: {} is {}, expected {}".format(path, state["step"], expected_step))
    run = json.loads((path.parent / "run_config.json").read_text(encoding="utf-8"))
    if run["contract"] != state["contract"]:
        raise ValueError("Checkpoint/run_config contracts differ")
    model = (SingleViewBEV if kind == "bev" else PlaneHeightWarp)(**state["contract"]["model"]).eval()
    model.load_state_dict(state["model"])
    return model, state["contract"], run, {
        "path": str(path.resolve()), "sha256": digest(path), "step": state["step"],
        "contract": state["contract"],
    }


def gradient_vector(rgb, mask):
    y = (rgb * rgb.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(1)
    gx, gy = y[:, :, 1:] - y[:, :, :-1], y[:, 1:, :] - y[:, :-1, :]
    mx, my = mask[:, :, 1:] & mask[:, :, :-1], mask[:, 1:, :] & mask[:, :-1, :]
    return torch.cat([gx[mx], gy[my]])


def scores(rgb, target, mask):
    n = int(mask.sum())
    if not n:
        return {"pixels": 0, "rgb_l1": None, "psnr": None, "gradient_cosine": None}
    delta = (rgb - target).permute(0, 2, 3, 1)[mask]
    gp, gt = gradient_vector(rgb, mask), gradient_vector(target, mask)
    cosine = float(F.cosine_similarity(gp, gt, dim=0)) if gt.numel() and gt.norm() > 0 else None
    return {"pixels": n, "rgb_l1": float(delta.abs().mean()),
            "psnr": float(-10 * delta.square().mean().clamp_min(1e-12).log10()),
            "gradient_cosine": cosine}


def oracle_visibility(inputs, labels, oracle, tolerance):
    """GT target point visible if projected source depth agrees within tolerance."""
    h, w = labels["target_depth"].shape[-2:]
    target_xyz = (inputs["target_c2w"][:, :3, 3, None, None] +
                  target_directions(inputs, h, w) * labels["target_depth"][:, None])
    src = inputs["c2w"][:, 0]
    camera = torch.linalg.solve(src[:, :3, :3], (target_xyz - src[:, :3, 3, None, None]).flatten(2))
    z = camera[:, 2].reshape(-1, h, w)
    # Nearest avoids blending depths across surfaces; resized labels also use nearest.
    depth = F.grid_sample(labels["source_depth"][:, :1], oracle["grid"], mode="nearest",
                          align_corners=False, padding_mode="zeros")[:, 0]
    valid = F.grid_sample(labels["source_depth_valid"][:, :1].float(), oracle["grid"], mode="nearest",
                          align_corners=False, padding_mode="zeros")[:, 0] > .5
    return (oracle["in_bounds"] & labels["target_depth_valid"] & valid &
            torch.isfinite(depth) & torch.isfinite(z) & ((depth - z).abs() <= tolerance))


def mean_metrics(rows):
    result = {}
    for region in rows[0]["scores"]:
        result[region] = {}
        for key in ("rgb_l1", "psnr", "gradient_cosine"):
            values = [r["scores"][region][key] for r in rows if r["scores"][region][key] is not None]
            result[region][key] = sum(values) / len(values) if values else None
            result[region][key + "_n"] = len(values)
    for key in ("in_bounds_fraction", "height_mae"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            result[key] = sum(values) / len(values)
    return result


def to_image(rgb):
    return Image.fromarray((rgb[0].permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8))


def preview(path, rows, columns, image_hw):
    h, w = image_hw
    canvas = Image.new("RGB", (w * len(columns), len(rows) * (h + 35)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (sample_id, images) in enumerate(rows):
        y = i * (h + 35)
        for j, column in enumerate(columns):
            draw.text((j * w + 3, y + 3), column, fill="black")
            if j == 0:
                draw.text((j * w + 3, y + 17), sample_id, fill="black")
            canvas.paste(images[column], (j * w, y + 35))
    canvas.save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bev-checkpoint", required=True, type=Path)
    p.add_argument("--height-checkpoint", required=True, type=Path)
    p.add_argument("--no-height-checkpoint", required=True, type=Path)
    p.add_argument("--expect-step", type=int, default=2000)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--visibility-tolerance", type=float, default=1.)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a new directory")
    if args.visibility_tolerance <= 0:
        p.error("Visibility tolerance must be positive")
    torch.set_num_threads(2)
    specifications = [
        ("BEV", args.bev_checkpoint, "bev"),
        ("height RGB only", args.no_height_checkpoint, "height"),
        ("height supervised", args.height_checkpoint, "height"),
    ]
    loaded = {name: open_checkpoint(path, kind, args.expect_step) for name, path, kind in specifications}
    if loaded["height RGB only"][1].get("height_weight") != 0:
        raise ValueError("RGB-only checkpoint has height supervision enabled")
    if loaded["height supervised"][1].get("height_weight", 0) <= 0:
        raise ValueError("Supervised checkpoint must have positive height weight")
    ref = loaded["BEV"][1]
    shared = ("train_root", "val_root", "image_hw", "train_indices",
              "train_manifest_sha256", "val_manifest_sha256", "seed", "batch_size", "learning_rate")
    for name, (_, contract, run, _) in loaded.items():
        if any(contract[k] != ref[k] for k in shared):
            raise ValueError("Data protocol differs for " + name)
        for split in ("train", "val"):
            if digest(run["args"][split + "_manifest"]) != ref[split + "_manifest_sha256"]:
                raise ValueError("Manifest changed for " + name)
    height_cfg = loaded["height supervised"][1]["model"]
    if loaded["height RGB only"][1]["model"] != height_cfg:
        raise ValueError("Height-model architectures differ")
    plane_z = height_cfg.get("plane_z", 750.)
    report = {
        "checkpoints": {k: v[3] for k, v in loaded.items()},
        "plane_z": plane_z, "visibility_tolerance": args.visibility_tolerance,
        "notes": [
            "All methods evaluated on identical manifest hashes, train indices, image size and source-view order.",
            "Equal training steps do not imply equal supervision or architecture: height supervised uses target height; BEV uses source depth.",
            "full includes every target pixel, including unobservable regions and deterministic source-mean fill.",
            "fixed_plane is the same Z-plane in-bounds mask for every method, independent of model prediction and GT.",
            "gt_visible_diagnostic is the same GT target/source-depth agreement mask for every method; not available at inference.",
            "In-bounds coverage is geometric image support, not an occlusion/visibility test.",
            "GT height oracle uses GT target heights only to warp the source, without filling occlusions; diagnostic, not a trained method or rigorous upper bound.",
            "Metrics first computed per image then averaged equally; empty masks produce null and are counted explicitly.",
            "Luminance gradients are signed horizontal/vertical first differences; masked gradients require both pixels inside mask.",
            "Previews use first four manifest entries for each split, not cherry-picked samples.",
        ],
        "splits": {},
    }
    all_previews = {}
    for split in ("train", "val"):
        run = loaded["BEV"][2]
        ds = WHUOMVSDataset(ref[split + "_root"], run["args"][split + "_manifest"],
                            split, image_hw=tuple(ref["image_hw"]), num_views=1)
        ids = ref["train_indices"] if split == "train" else range(len(ds))
        methods = {k: [] for k in ["fixed plane", "BEV", "height RGB only", "height supervised", "GT height oracle"]}
        previews, checked_ids, coverages = [], [], []
        for idx in ids:
            item = ds[idx]
            batch = default_collate([item])
            inputs, labels = batch["inputs"], batch["supervision"]
            target = labels["target_rgb"]
            checked_ids.append(item["sample_id"])
            true_height = target_world_height(inputs, labels["target_depth"])
            gt_valid = labels["target_depth_valid"] & torch.isfinite(true_height)
            plane_height = torch.full_like(true_height, plane_z)
            plane = inverse_warp(inputs, plane_height)
            plane["height"] = plane_height
            oracle = inverse_warp(inputs, torch.where(gt_valid, true_height, plane_height))
            # Invalid GT pixels do not get a favorable plane fallback in oracle scores.
            oracle["in_bounds"] &= gt_valid
            fill = inputs["images"][:, 0].mean(dim=(2, 3), keepdim=True)
            oracle["rgb"] = torch.where(oracle["in_bounds"][:, None], oracle["rgb"], fill)
            oracle["height"] = true_height
            visibility = oracle_visibility(inputs, labels, oracle, args.visibility_tolerance)
            masks = {"full": torch.ones_like(gt_valid), "fixed_plane": plane["in_bounds"],
                     "gt_visible_diagnostic": visibility}
            outputs = {"fixed plane": plane, "GT height oracle": oracle}
            outputs.update({k: loaded[k][0](inputs) for k in loaded})
            coverages.append({k: float(mask.float().mean()) for k, mask in masks.items()})
            for name, out in outputs.items():
                row = {"sample_id": item["sample_id"],
                       "scores": {k: scores(out["rgb"], target, mask) for k, mask in masks.items()}}
                if "in_bounds" in out:
                    row["in_bounds_fraction"] = float(out["in_bounds"].float().mean())
                if "height" in out:
                    row["height_mae"] = float((out["height"] - true_height).abs()[gt_valid].mean()) if gt_valid.any() else None
                methods[name].append(row)
            if len(previews) < 4:
                images = {"source": to_image(inputs["images"][:, 0]), "target": to_image(target)}
                images.update({k: to_image(v["rgb"]) for k, v in outputs.items()})
                previews.append((item["sample_id"], images))
            print(split, item["sample_id"], flush=True)
        for name, (_, _, run, _) in loaded.items():
            if checked_ids != run[split + "_sample_ids"]:
                raise ValueError("Sample IDs differ from " + name + " recorded training run")
        report["splits"][split] = {
            "n": len(checked_ids), "sample_ids": checked_ids,
            "mean_mask_fraction": {k: sum(r[k] for r in coverages) / len(coverages) for k in coverages[0]},
            "methods": {name: {"means": mean_metrics(rows), "samples": rows} for name, rows in methods.items()},
        }
        all_previews[split] = previews
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparison.json").write_text(payload + "\n", encoding="utf-8")
    columns = ["source", "fixed plane", "BEV", "height RGB only", "height supervised", "GT height oracle", "target"]
    for split, rows in all_previews.items():
        preview(args.output / (split + "_comparison.png"), rows, columns, ref["image_hw"])
    print("Saved comparison to", args.output)


if __name__ == "__main__":
    main()
