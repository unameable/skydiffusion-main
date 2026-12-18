"""Train-only oracle-depth diagnostics for a single-view fit (CPU, no model)."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset
from bev.geometry import projection_metrics, unproject, warp_rgb


def rgb8(chw):
    return (chw.transpose(1, 2, 0).clip(0, 1) * 255).round().astype(np.uint8)


def inspect(sample, cfg, plane_z):
    i, s = sample["inputs"], sample["supervision"]
    source, target = rgb8(i["images"][0]), rgb8(s["target_rgb"])
    h, w = target.shape[:2]
    K, T = i["target_K"].astype(float), i["target_c2w"].astype(float)
    color, zbuf = warp_rgb(source, s["source_depth"][0], i["K"][0], i["c2w"][0], K, T, (h, w))
    m = projection_metrics(color, zbuf, target, s["target_depth"], 1.0)
    sup = np.isfinite(zbuf)
    m["rgb_mae_on_all_supported"] = float(np.abs(color[sup].astype(float) - target[sup]).mean()/255) if sup.any() else None
    xyz, valid = unproject(s["target_depth"], K, T)
    if not valid.any():
        raise ValueError("No valid target depth")
    camera = T[:3, 3]
    direction = T[:3, :3] @ np.linalg.solve(K, [(w - 1)/2, (h - 1)/2, 1])
    if abs(direction[2]) < 1e-8 or (plane_z-camera[2])/direction[2] <= 0:
        raise ValueError("Target centre ray misses plane")
    plane_center = camera + direction * ((plane_z-camera[2])/direction[2])
    inside_z = (xyz[2] >= cfg["z_min"]) & (xyz[2] < cfg["z_max"])

    def inside_xy(center):
        delta = xyz[:2] - center[:2, None]
        return ((delta >= -cfg["xy_extent"]/2) & (delta < cfg["xy_extent"]/2)).all(0)

    current, proposed = inside_xy(camera), inside_xy(plane_center)
    xyz_offset = xyz[:2] - camera[:2, None]
    m.update(sample_id=sample["sample_id"], num_valid_target_depth=int(valid.sum()),
             camera_xy=camera[:2].tolist(), plane_center_minus_camera_xy=(plane_center-camera)[:2].tolist(),
             valid_surface_mean_minus_camera_xy=xyz_offset.mean(axis=1).tolist(),
             valid_surface_offset_xy_min=xyz_offset.min(axis=1).tolist(),
             valid_surface_offset_xy_max=xyz_offset.max(axis=1).tolist(),
             inside_xy_original=float(current.mean()), inside_z=float(inside_z.mean()),
             inside_xyz_original=float((current & inside_z).mean()),
             inside_xyz_recentered=float((proposed & inside_z).mean()))

    # Oracle RGB filtered through an image pyramid. This is a scale reference,
    # not a bound on achievable PSNR and not a prediction.
    original = Image.fromarray(target)
    down = original.resize((w//4,h//4), Image.Resampling.BOX)
    up = np.asarray(down.resize((w,h), Image.Resampling.BILINEAR))
    err = (up.astype(float) - target)/255
    m["target_stride4_pyramid_psnr_reference"] = float(-10*np.log10(np.mean(err**2)))
    # Grey = no target GT depth, red = outside, green = inside.
    def mask_img(inside):
        canvas = np.full((h,w,3), 105, np.uint8)
        canvas[valid] = np.where(inside[:,None], [25,180,80], [210,50,45])
        return canvas
    return m, [source, color, target, mask_img(current & inside_z),
               mask_img(proposed & inside_z), up]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plane-z", type=float, default=750.)
    args = p.parse_args()
    run = json.loads(args.run_config.read_text(encoding="utf-8"))
    contract = run["contract"]
    manifest = Path(run["args"]["train_manifest"])
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != contract["train_manifest_sha256"]:
        raise ValueError("Training manifest differs from recorded fit")
    ds = WHUOMVSDataset(contract["train_root"], manifest, "train", num_views=1,
                        image_hw=tuple(contract["image_hw"]))
    rows, stats = [], []
    for idx, known_id in zip(contract["train_indices"], run["train_sample_ids"]):
        sample = ds[idx]
        if sample["sample_id"] != known_id:
            raise ValueError("Sample ID differs from recorded fit")
        m, images = inspect(sample, contract["model"], args.plane_z)
        stats.append(m)
        rows.append(images)
    if not stats or len(stats) != len(contract["train_indices"]):
        raise ValueError("Incomplete sample list")
    h,w = contract["image_hw"]
    titles = ["source", "GT-depth warp", "target", "camera-centred volume", "recentered volume", "target stride-4 reference"]
    grid = Image.new("RGB", (len(titles)*w, len(rows)*(h+25)), "white")
    draw = ImageDraw.Draw(grid)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            y = r*(h+25)
            draw.text((c*w+2,y+3), stats[r]["sample_id"] if c == 0 else titles[c], fill="black")
            grid.paste(Image.fromarray(im), (c*w,y+25))
    args.output.mkdir(parents=True, exist_ok=False)
    grid.save(args.output/"geometry.png")
    keys = ("raster_coverage","depth_agreement_fraction","rgb_mae_on_all_supported",
            "inside_xyz_original","inside_xyz_recentered","target_stride4_pyramid_psnr_reference")
    means = {k:float(np.mean([m[k] for m in stats if m[k] is not None])) for k in keys}
    report = dict(run_config=str(args.run_config), manifest_sha256=contract["train_manifest_sha256"],
                  image_hw=contract["image_hw"], plane_z=args.plane_z, model_volume=contract["model"],
                  notes=["Train-only diagnostic; GT depth and stride-4 target reference are unavailable at inference.",
                         "Volume fractions use valid target depths as denominator. Coverage uses whole raster.",
                         "Depth agreement tolerance = 1 data unit, among supported pixels with valid target depth.",
                         "Forward warp uses one source, nearest-pixel z-buffer and no hole filling.",
                         "Stride-4 reference is ground-truth RGB downsample + bilinear upsample, not a theoretical upper bound."],
                  mean_per_sample=means, samples=stats)
    (args.output/"geometry.json").write_text(json.dumps(report,indent=2,allow_nan=False), encoding="utf-8")
    print(json.dumps(means,indent=2))


if __name__ == "__main__":
    main()
