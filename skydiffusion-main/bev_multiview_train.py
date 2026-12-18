"""Train a calibrated multi-view height warp with a fixed-plane comparator.

Target RGB/depth are labels only. All RGB errors use the full image, and a
separate comparison uses the SAME fixed-plane support for both methods.
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data._utils.collate import default_collate

from bev.dataset import WHUOMVSDataset
from bev.height import height_loss, target_world_height
from bev.multiview import MultiViewHeightWarp
from bev.height_distribution import height_distribution_loss
from bev_train import digest, to_device

KIND = "multiview_height"


def image8(value):
    return (value.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()*255).round().astype(np.uint8)


def rgb_metrics(prediction, target, mask=None):
    error = prediction-target
    if mask is not None:
        if not mask.any():
            return {"l1": None, "psnr": None}
        error = error.permute(0, 2, 3, 1)[mask]
    return {"l1": float(error.abs().mean()),
            "psnr": float(-10*torch.log10(error.square().mean().clamp_min(1e-12)))}


def save_preview(path, rows):
    h, w = rows[0][1][0].shape[:2]
    titles = ["first source", "fixed-plane fusion", "predicted height warp", "target", "predicted world Z"]
    canvas = Image.new("RGB", (5*w, len(rows)*(h+24)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (sample_id, pictures) in enumerate(rows):
        y = r*(h+24)
        for c, (title, picture) in enumerate(zip(titles, pictures)):
            draw.text((c*w+3, y+4), sample_id if c == 0 else title, fill="black")
            canvas.paste(Image.fromarray(picture), (c*w, y+24))
    canvas.save(path)


@torch.no_grad()
def evaluate(model, cache, device, output, label, step):
    model.eval()
    stem = "{}_step_{:06d}".format(label, step)
    pictures_dir = output/(stem+"_predictions")
    pictures_dir.mkdir(exist_ok=True)
    scores, rows = [], []
    cfg = model.config
    for index, sample in enumerate(cache):
        batch = to_device(default_collate([sample]), device)
        inputs, labels = batch["inputs"], batch["supervision"]
        result = model(inputs)
        target = labels["target_rgb"]
        if not all(torch.isfinite(result[key]).all() for key in ("rgb", "plane_rgb", "height")):
            raise RuntimeError("Nonfinite evaluation result")
        # This mask is fixed by calibration and plane_z, independent of learned height.
        fixed_mask = result["plane_in_bounds"]
        full = rgb_metrics(result["rgb"], target)
        plane_full = rgb_metrics(result["plane_rgb"], target)
        same = rgb_metrics(result["rgb"], target, fixed_mask)
        plane_same = rgb_metrics(result["plane_rgb"], target, fixed_mask)
        truth_height = target_world_height(inputs, labels["target_depth"])
        valid_height = labels["target_depth_valid"] & torch.isfinite(truth_height)
        height_error = (result["height"]-truth_height).abs()
        plane_height_error = (cfg["plane_z"]-truth_height).abs()
        height_mae = float(height_error[valid_height].mean()) if valid_height.any() else None
        plane_height_mae = float(plane_height_error[valid_height].mean()) if valid_height.any() else None
        gt_in_range = valid_height & (truth_height >= cfg["z_min"]) & (truth_height <= cfg["z_max"])
        filename = "{:04d}.png".format(index)
        prediction8 = image8(result["rgb"][0])
        Image.fromarray(prediction8).save(pictures_dir/filename)
        row = {
            "sample_id": sample["sample_id"], "prediction_file": str(Path(pictures_dir.name)/filename),
            "rgb_l1": full["l1"], "psnr": full["psnr"],
            "plane_rgb_l1": plane_full["l1"], "plane_psnr": plane_full["psnr"],
            "fixed_support_rgb_l1": same["l1"], "fixed_support_psnr": same["psnr"],
            "fixed_support_plane_rgb_l1": plane_same["l1"], "fixed_support_plane_psnr": plane_same["psnr"],
            "fixed_support_pixels": int(fixed_mask.sum()),
            "plane_in_bounds_fraction": float(fixed_mask.float().mean()),
            "in_bounds_fraction": float(result["in_bounds"].float().mean()),
            "mean_source_support_count": float(result["support_count"].float().mean()),
            "multiple_source_support_fraction": float((result["support_count"] >= 2).float().mean()),
            "height_mae": height_mae, "plane_height_mae": plane_height_mae,
            "valid_height_pixels": int(valid_height.sum()),
            "height_labels_in_range_fraction": float(gt_in_range.sum()/valid_height.sum()) if valid_height.any() else None,
        }
        scores.append(row)
        if index < 4:
            normalized = ((result["height"][0]-cfg["z_min"])/(cfg["z_max"]-cfg["z_min"])).clamp(0, 1)
            gray = (normalized.cpu().numpy()*255).round().astype(np.uint8)
            rows.append((sample["sample_id"], [image8(inputs["images"][0, 0]), image8(result["plane_rgb"][0]),
                                               prediction8, image8(target[0]), np.repeat(gray[..., None], 3, axis=2)]))
    metric_names = [k for k in scores[0] if k not in ("sample_id", "prediction_file")]
    means = {}
    for key in metric_names:
        values = [row[key] for row in scores if row[key] is not None]
        means[key] = float(np.mean(values)) if values else None
    payload = {
        "summary": means, "samples": scores, "sample_count": len(scores),
        "aggregation": "Arithmetic mean of per-image metrics; null metrics omitted, empty masks remain null.",
        "fixed_support_definition": "plane_in_bounds for both predicted and fixed-plane RGB; no learned mask filtering.",
        "support_is_visibility": False,
        "height_preview_range": [cfg["z_min"], cfg["z_max"]],
    }
    (output/(stem+".json")).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    save_preview(output/(stem+".png"), rows)
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-root", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--num-views", type=int, choices=(1,3), default=3)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--height-weight", type=float, default=1.0)
    parser.add_argument("--plane-z", type=float, default=750.)
    parser.add_argument("--z-min", type=float, default=700.)
    parser.add_argument("--z-max", type=float, default=850.)
    parser.add_argument("--height-bins", type=int, default=49)
    parser.add_argument("--channels", type=int, default=12)
    parser.add_argument("--match-stride", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=.0025)
    parser.add_argument("--candidate-policy", choices=("strict","neutral_missing"),default="strict")
    parser.add_argument("--distribution-weight",type=float,default=0.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1 or args.limit_train < 0:
        parser.error("Invalid training counts")
    if args.height < 16 or args.width < 16 or args.height % 4 or args.width % 4:
        parser.error("Image dimensions must be >=16 and divisible by four")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or not np.isfinite(args.height_weight) or args.height_weight < 0:
        parser.error("Invalid learning rate or height weight")
    if not (np.isfinite([args.plane_z,args.z_min,args.z_max]).all() and args.z_min < args.plane_z < args.z_max
            and args.channels >= 4 and args.channels % 4 == 0):
        parser.error("Invalid model configuration")
    if (args.height_bins < 2 or args.match_stride < 1 or
            args.height % args.match_stride or args.width % args.match_stride or
            not np.isfinite(args.temperature) or args.temperature <= 0):
        parser.error("Invalid height matching configuration")
    if not np.isfinite(args.distribution_weight) or args.distribution_weight < 0:
        parser.error("Invalid distribution weight")
    if args.distribution_weight and args.candidate_policy != "neutral_missing":
        parser.error("Distribution supervision requires unmasked neutral_missing candidates")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; explicitly use --device cpu")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    train = WHUOMVSDataset(args.train_root, args.train_manifest, "train", image_hw=(args.height, args.width), num_views=args.num_views)
    val = WHUOMVSDataset(args.val_root, args.val_manifest, "val", image_hw=(args.height, args.width), num_views=args.num_views)
    indices = (np.linspace(0, len(train)-1, min(args.limit_train, len(train)), dtype=int).tolist()
               if args.limit_train else list(range(len(train))))
    model_config = {key: getattr(args,key) for key in ("plane_z", "z_min", "z_max", "height_bins",
                                                      "channels", "match_stride", "temperature")}
    if args.candidate_policy != "strict":
        model_config["candidate_policy"]=args.candidate_policy
    contract = {
        "kind": KIND, "model": model_config, "train_manifest_sha256": digest(args.train_manifest),
        "val_manifest_sha256": digest(args.val_manifest),
        "train_root": str(Path(args.train_root).resolve()), "val_root": str(Path(args.val_root).resolve()),
        "train_indices": indices, "image_hw": [args.height, args.width], "num_views":args.num_views,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "height_weight": args.height_weight, "seed": args.seed,
    }
    if args.distribution_weight:
        contract["distribution_weight"]=args.distribution_weight
    if args.output.exists() and not args.resume:
        parser.error("Use a new output directory or --resume")
    checkpoint = None
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if checkpoint.get("kind") != KIND or checkpoint.get("contract") != contract:
            parser.error("Resume model/configuration/data differs from checkpoint")
        start_step = checkpoint["step"]
        if start_step >= args.steps:
            parser.error("--steps must exceed restored step")
        if args.output.exists():
            existing = args.output/"run_config.json"
            if not existing.is_file() or json.loads(existing.read_text(encoding="utf-8"))["contract"] != contract:
                parser.error("Existing output does not belong to this experiment")
            summary_path = args.output/"summary.json"
            if summary_path.is_file() and json.loads(summary_path.read_text(encoding="utf-8"))["step"] > start_step:
                parser.error("Output has results newer than the restored checkpoint; use a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    print("Caching training samples:",len(indices),"validation:",len(val),flush=True)
    train_cache = [train[i] for i in indices]
    val_cache = [val[i] for i in range(len(val))]
    model = MultiViewHeightWarp(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    sampler = np.random.default_rng(args.seed)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        sampler.bit_generator.state = checkpoint["sampler_state"]
        torch.set_rng_state(checkpoint["torch_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    metadata = {
        "kind": KIND, "contract": contract,
        "args": {k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "train_sample_ids": [sample["sample_id"] for sample in train_cache],
        "val_sample_ids": [sample["sample_id"] for sample in val_cache],
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "source_sha256": {name:digest(Path(__file__).resolve().parent/name)
                          for name in ("bev_multiview_train.py","bev/multiview.py","bev/height.py",
                                       "bev/baseline.py","bev/dataset.py","bev_train.py","bev/height_distribution.py")},
        "limitations": ["Fixed training steps, no best-validation selection.",
                        "Target camera and shared world coordinate system must be known.",
                        "In-bounds source coordinates do not establish visibility.",
                        "GT target depths supervise height loss only; never enter model.forward.",
                        "No learned RGB completion; fixed-plane comparator uses the same supplied source views.",
                        "CUDA sampling/gradients may be nondeterministic; no bitwise resume guarantee."],
    }
    (args.output/"run_config.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("Parameters:",metadata["parameters"],"device:",metadata["device"],flush=True)
    initial_train = evaluate(model, train_cache, device, args.output, "train", start_step)
    initial_val = evaluate(model, val_cache, device, args.output, "val", start_step)
    print("Initial train",initial_train,"val",initial_val,flush=True)
    if checkpoint and checkpoint.get("initial_train") is not None:
        initial_train, initial_val = checkpoint["initial_train"], checkpoint["initial_val"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    gradient_checks = []
    with (args.output/"training.jsonl").open("a",encoding="utf-8") as log:
        for step in range(start_step+1,args.steps+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            picks = sampler.integers(0,len(train_cache),size=args.batch_size)
            batch = to_device(default_collate([train_cache[int(i)] for i in picks]),device)
            result = model(batch["inputs"])
            loss, parts = height_loss(result,batch["inputs"],batch["supervision"],height_weight=args.height_weight)
            if args.distribution_weight:
                ce, ce_parts=height_distribution_loss(result,batch["inputs"],batch["supervision"],model.height_values)
                loss=loss+args.distribution_weight*ce
                parts.update(ce_parts)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            if step <= start_step+2:
                gradients = {name:sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                             for name,module in (("encoder",model.encoder),("head",model.head))}
                if not all(np.isfinite(value) for value in gradients.values()) or gradients["head"] <= 0:
                    raise RuntimeError("Missing/nonfinite output-head gradient: "+repr(gradients))
                # A zero-initialized output head intentionally blocks encoder grads at the first update.
                if step == start_step+2 and not all(value>0 for value in gradients.values()):
                    raise RuntimeError("Missing gradients after initial head update: "+repr(gradients))
                gradient_checks.append({"step":step,**gradients})
                (args.output/"gradient_check.json").write_text(json.dumps(gradient_checks,indent=2),encoding="utf-8")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradient norm")
            optimizer.step()
            row = {"step":step,"loss":float(loss),"gradient_norm":float(norm),**{k:float(v) for k,v in parts.items()}}
            log.write(json.dumps(row,allow_nan=False)+"\n")
            log.flush()
            if step == start_step+1 or step % 100 == 0:
                print("step",step,"loss",round(row["loss"],5),"RGB L1",round(row["rgb_l1"],5),
                      "height MAE",round(row["height_mae"],5),flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                train_metrics = evaluate(model,train_cache,device,args.output,"train",step)
                val_metrics = evaluate(model,val_cache,device,args.output,"val",step)
                state = {
                    "kind":KIND, "model":model.state_dict(), "optimizer":optimizer.state_dict(),
                    "contract":contract, "step":step, "sampler_state":sampler.bit_generator.state,
                    "torch_rng":torch.get_rng_state(), "numpy_rng":np.random.get_state(),
                    "python_rng":random.getstate(),
                    "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None,
                    "initial_train":initial_train, "initial_val":initial_val,
                }
                temp = args.output/"last.tmp"
                torch.save(state,temp)
                temp.replace(args.output/"last.pt")
                summary = {
                    "kind":KIND,"step":step,"initial_train":initial_train,"initial_val":initial_val,
                    "train":train_metrics,"val":val_metrics,
                    "elapsed_seconds_this_run":time.perf_counter()-t0,
                    "peak_allocated_MiB":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None,
                }
                (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
                print("Evaluation",json.dumps(summary,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
