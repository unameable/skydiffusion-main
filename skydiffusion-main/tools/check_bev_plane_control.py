"""Evaluate a single-view fixed-plane control on the exact split of a baseline run.

Example: python tools/check_bev_plane_control.py --run-config training_runs/bev_overfit4_20261021/run_config.json --output training_runs/plane_control
No learning, EXR reads, target RGB sampling, or visibility oracle.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset, load_frame
from bev.geometry import project_world


def render(inputs, plane_z):
    """Inverse-warp source RGB to target pixel centres on a fixed world-Z plane."""
    src = inputs["images"][0].transpose(1, 2, 0)
    hs, ws = src.shape[:2]
    ht, wt = inputs["target_hw"]
    Kt, Tt = inputs["target_K"].astype(float), inputs["target_c2w"].astype(float)
    y, x = np.indices((ht, wt))
    target_pixels = np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    directions = Tt[:3, :3] @ np.linalg.solve(Kt, target_pixels)
    origin = Tt[:3, 3, None]
    dz = directions[2]
    t = np.divide(plane_z - origin[2], dz, out=np.zeros_like(dz), where=np.abs(dz) > 1e-8)
    world = origin + directions * t
    uv, _, positive = project_world(world, inputs["K"][0].astype(float), inputs["c2w"][0].astype(float))
    u, v = uv
    # Only accept sample centres within the image; no border extrapolation.
    eps = 1e-7
    inside = positive & (t > 0) & (u >= -eps) & (v >= -eps) & (u <= ws-1+eps) & (v <= hs-1+eps)
    u, v = np.clip(u[inside], 0, ws-1), np.clip(v[inside], 0, hs-1)
    x0, y0 = u.astype(int), v.astype(int)
    x1, y1 = np.minimum(x0 + 1, ws - 1), np.minimum(y0 + 1, hs - 1)
    ax, ay = (u - x0)[:, None], (v - y0)[:, None]
    out = np.tile(src.mean(axis=(0, 1)), (x.size, 1))
    out[inside] = ((1 - ay) * ((1 - ax)*src[y0, x0] + ax*src[y0, x1]) +
                   ay * ((1 - ax)*src[y1, x0] + ax*src[y1, x1]))
    return out.reshape(ht, wt, 3), inside.reshape(ht, wt)


def scores(pred, target, mask):
    diff = pred.astype(float) - target
    def pair(delta):
        return (float(np.abs(delta).mean()), float(-10*np.log10(max(np.mean(delta**2), 1e-12))))
    l1, psnr = pair(diff)
    in_l1, in_psnr = pair(diff[mask]) if mask.any() else (None, None)
    return dict(full_l1=l1, full_psnr=psnr, in_bounds_fraction=float(mask.mean()),
                in_bounds_l1=in_l1, in_bounds_psnr=in_psnr)


def save_preview(path, rows):
    h, w = rows[0][1].shape[:2]
    canvas = Image.new("RGB", (4*w, (h+20)*len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (sid, src, pred, target, mask) in enumerate(rows):
        for j, (name, data) in enumerate(zip([sid+" source", "plane prediction", "target", "in-bounds"], [src, pred, target, mask])):
            draw.text((j*w+2, (h+20)*i+2), name, fill="black")
            rgb = (np.clip(data, 0, 1)*255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(rgb), (j*w, (h+20)*i+20))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plane-z", default=750., type=float)
    args = parser.parse_args()
    if not np.isfinite(args.plane_z): parser.error("Finite plane height required")
    cfg = json.loads(args.run_config.read_text(encoding="utf-8"))
    a, contract = cfg["args"], cfg["contract"]
    args.output.mkdir(parents=True, exist_ok=False)
    out = dict(run_config=str(args.run_config.resolve()), image_hw=contract["image_hw"], plane_z=args.plane_z,
               fill="Per-image source RGB channel means outside source bounds or without a forward intersection.",
               note="An in-bounds sample can still be occluded or above/below the fixed plane. "
                    "Summary averages per-image scores; empty masks omitted from in-bounds-only means.",
               reads_depth=False, uses_target_rgb_for_prediction=False)
    for split in ("train", "val"):
        manifest = Path(a[split+"_manifest"])
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if digest != contract[split+"_manifest_sha256"]:
            raise ValueError("Manifest differs from run contract: "+split)
        root = Path(contract[split+"_root"])
        dataset = WHUOMVSDataset(root, manifest, split, include_supervision=False,
                                 image_hw=contract["image_hw"], num_views=1)
        indices = contract["train_indices"] if split == "train" else list(range(len(dataset)))
        ids = [dataset.samples[i]["sample_id"] for i in indices]
        if ids != cfg[split+"_sample_ids"]:
            raise ValueError("Samples differ from run config: "+split)
        samples, rows = [], []
        for i in indices:
            record = dataset.samples[i]
            inputs = dataset[i]["inputs"]
            pred, mask = render(inputs, args.plane_z)
            # Separate evaluation-only target read; depths are never opened.
            target = load_frame(root/record["area"], record["target"], load_depth=False,
                                image_hw=contract["image_hw"])["rgb"].astype(np.float32)/255
            samples.append(dict(sample_id=record["sample_id"], source=record["sources"][0]["name"],
                                **scores(pred, target, mask)))
            if len(rows) < 4:
                rows.append((record["sample_id"], inputs["images"][0].transpose(1, 2, 0), pred, target, mask))
        summary = {}
        for key in ("full_l1", "full_psnr", "in_bounds_fraction", "in_bounds_l1", "in_bounds_psnr"):
            vals = [s[key] for s in samples if s[key] is not None]
            summary[key] = float(np.mean(vals)) if vals else None
        out[split] = dict(sample_count=len(samples), summary=summary, samples=samples)
        save_preview(args.output/(split+"_preview.png"), rows)
        print(split, len(samples), summary, flush=True)
    (args.output/"scores.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
