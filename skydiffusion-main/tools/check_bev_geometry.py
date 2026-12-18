"""Build pose-only samples and validate GT-depth projections on one area."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import AREA_SPLITS, read_records, read_camera, load_frame
from bev.geometry import project_world, warp_rgb, fuse_projections, projection_metrics


def spread_targets(ids, centers, count):
    """Deterministic farthest-point spatial coverage; no image/depth ranking."""
    selected = [int(np.argmin(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))]
    distances = np.full(len(ids), np.inf)
    for _ in range(min(count, len(ids)) - 1):
        distances = np.minimum(distances, np.linalg.norm(centers - centers[selected[-1]], axis=1))
        distances[selected] = -1
        selected.append(int(np.argmax(distances)))
    return [ids[i] for i in selected]


def plane_points(K, T, hw, plane_height):
    h, w = hw
    x, y = np.meshgrid(np.linspace(0, w - 1, 13), np.linspace(0, h - 1, 7))
    directions = T[:3, :3] @ np.linalg.solve(K, np.stack([x.ravel(), y.ravel(), np.ones(x.size)]))
    zdir = directions[2]
    distance = np.divide(plane_height - T[2, 3], zdir, out=np.full_like(zdir, -1), where=np.abs(zdir) > 1e-8)
    keep = distance > 0
    return T[:3, 3, None] + directions[:, keep] * distance[keep]


def choose_sources(target, source_ids, records, cameras, sizes, views, plane_height):
    K, T = cameras[target]
    points = plane_points(K, T, sizes[target], plane_height)
    if not points.shape[1]:
        return [], []
    candidates = []
    for sid in source_ids:
        sK, sT = cameras[sid]
        if np.linalg.norm(sT[:3, 3] - T[:3, 3]) < 1:
            continue
        uv, _, ok = project_world(points, sK, sT)
        h, w = sizes[sid]
        visible = ok & (uv[0] >= 0) & (uv[0] < w) & (uv[1] >= 0) & (uv[1] < h)
        if visible.any():
            candidates.append((sid, visible))
    selected, info = [], []
    union = np.zeros(points.shape[1], dtype=bool)
    while candidates and len(selected) < views:
        # Reward newly covered points, then overall overlap and direction diversity.
        def score(item):
            sid, visible = item
            diversity = records[sid]["camera_id"] not in [records[i]["camera_id"] for i in selected]
            return float((visible & ~union).mean() + .25 * visible.mean() + .02 * diversity), -sid
        sid, visible = max(candidates, key=score)
        selected.append(sid)
        info.append(float(visible.mean()))
        union |= visible
        center = cameras[sid][1][:3, 3]
        candidates = [(i, mask) for i, mask in candidates
                      if i != sid and np.linalg.norm(cameras[i][1][:3, 3] - center) >= 1]
    return selected, info


def contact(path, cells, columns=2, cell_width=480):
    cell_height = 270
    canvas = Image.new("RGB", (columns * cell_width, ((len(cells) + columns - 1) // columns) * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, pixels) in enumerate(cells):
        x, y = (i % columns) * cell_width, (i // columns) * cell_height
        draw.text((x + 6, y + 6), title, fill="black")
        im = Image.fromarray(pixels)
        im.thumbnail((cell_width, cell_height - 28))
        canvas.paste(im, (x, y + 28))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing area2 etc.; index.txt is ignored")
    parser.add_argument("--area", choices=sorted(AREA_SPLITS), default="area2")
    parser.add_argument("--allow-test", action="store_true", help="Explicitly opt into final test data; never use during tuning")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never overwritten")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--plane-height", type=float, required=True, help="Fixed world-Z plane in dataset units, NOT GT per-target height")
    parser.add_argument("--depth-tolerance", type=float, default=1.0, help="Dataset units; for diagnosis only")
    args = parser.parse_args()
    if args.area == "area3" and not args.allow_test:
        parser.error("area3 is held-out test; choose area2 or explicitly --allow-test")
    if args.samples < 1 or args.views < 1 or args.depth_tolerance <= 0:
        parser.error("Counts and tolerance must be positive")
    if args.output.exists():
        parser.error("Output exists; choose a new directory to preserve earlier results")
    area_root = args.root / args.area
    records = read_records(area_root)
    cameras, sizes = {}, {}
    inventory = {"images": len(records), "missing": []}
    for rid, record in records.items():
        relative = Path(record["name"])
        for folder, suffix in [("images", ".png"), ("cams", ".txt"), ("depths", ".exr")]:
            path = area_root / folder / relative.with_suffix(suffix)
            if not path.is_file():
                inventory["missing"].append(str(path))
        cameras[rid] = read_camera(area_root / "cams" / relative.with_suffix(".txt"))
        with Image.open(area_root / "images" / relative) as im:
            sizes[rid] = (im.height, im.width)
    if inventory["missing"]:
        raise ValueError("Missing files: " + repr(inventory["missing"][:10]))
    nadir = sorted(i for i, r in records.items() if r["camera_id"] == 3)
    sources = sorted(i for i, r in records.items() if r["camera_id"] != 3)
    targets = spread_targets(nadir, np.array([cameras[i][1][:2, 3] for i in nadir]), args.samples)
    args.output.mkdir(parents=True)
    manifest = {"schema_version": 1, "split": AREA_SPLITS[args.area],
                "camera_convention": "OpenCV c2w, x-right y-down z-forward; original unit retained",
                "selection": {"method": "pose_plane_greedy", "plane_height": args.plane_height,
                              "uses_target_rgb": False, "uses_gt_depth": False, "uses_official_pairs": False,
                              "target_sampling": "farthest_point_xy"},
                "samples": []}
    summaries, overview, failures = [], [], []
    for number, rid in enumerate(targets):
        selected, scores = choose_sources(rid, sources, records, cameras, sizes, args.views, args.plane_height)
        if len(selected) != args.views:
            failures.append({"target_id": rid, "reason": "Insufficient pose-plane-overlapping source views", "available": len(selected)})
            continue
        sample_id = "{}_{:04d}".format(args.area, rid)
        manifest["samples"].append({"sample_id": sample_id, "area": args.area,
                                    "target": records[rid], "target_hw": list(sizes[rid]),
                                    "sources": [records[i] for i in selected],
                                    "source_plane_coverage": scores})
        target = load_frame(area_root, records[rid])
        sample_dir = args.output / sample_id
        sample_dir.mkdir()
        projections, metrics = [], []
        cells = [("Nadir target id={}".format(rid), target["rgb"])]
        for sid in selected:
            frame = load_frame(area_root, records[sid])
            projection = warp_rgb(frame["rgb"], frame["depth"], frame["K"], frame["c2w"],
                                  target["K"], target["c2w"], target["rgb"].shape[:2])
            projections.append(projection)
            metrics.append(projection_metrics(*projection, target["rgb"], target["depth"], args.depth_tolerance))
            Image.fromarray(projection[0]).save(sample_dir / ("source_{}_projection.png".format(sid)))
            cells.append(("Oblique id={} camera={}".format(sid, records[sid]["camera_id"]), frame["rgb"]))
        fused, z = fuse_projections(projections)
        combined = projection_metrics(fused, z, target["rgb"], target["depth"], args.depth_tolerance)
        mask = np.isfinite(z)
        overlay = target["rgb"].copy()
        overlay[mask] = (.5 * overlay[mask] + .5 * fused[mask]).astype(np.uint8)
        valid_target = target["depth_valid"]
        agreement = mask & valid_target & (np.abs(z - target["depth"]) <= args.depth_tolerance)
        diagnostic = np.zeros_like(fused)
        diagnostic[mask] = [230, 80, 40]
        diagnostic[agreement] = [40, 200, 80]
        for name, image in [("target", target["rgb"]), ("fused", fused), ("overlay", overlay),
                            ("coverage", mask.astype(np.uint8) * 255), ("depth_agreement", diagnostic)]:
            Image.fromarray(image).save(sample_dir / (name + ".png"))
        cells += [("Fused projection (black = no samples)", fused), ("50% target overlay", overlay),
                  ("Green: depth agrees; red: mismatch", diagnostic)]
        contact(sample_dir / "preview.jpg", cells)
        data = {"sample_id": sample_id, "sources": metrics, "fused": combined,
                "coverage_gain_over_best_source": combined["raster_coverage"] - max(m["raster_coverage"] for m in metrics),
                "target_depth_p95_minus_p05": float(np.percentile(target["depth"][valid_target], 95) - np.percentile(target["depth"][valid_target], 5)) if valid_target.any() else None}
        (sample_dir / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        summaries.append(data)
        overview.append(("{} cov={:.1%} agree={:.1%}".format(sample_id, combined["raster_coverage"], combined["depth_agreement_fraction"] or 0), overlay))
        print("{}/{} {} coverage={:.1%} agreement={}".format(number + 1, len(targets), sample_id, combined["raster_coverage"], combined["depth_agreement_fraction"]), flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {"inventory": inventory, "selection": manifest["selection"], "requested": args.samples,
              "completed": len(summaries), "failures": failures, "depth_tolerance": args.depth_tolerance,
              "notes": ["GT depth geometry diagnostic, no learned model.",
                        "Coverage is nearest-splat raster support, not true visibility.",
                        "Target depth used for metrics only, never to mask source fusion.",
                        "Semantic categories require visual review; spatial selection is not semantic stratification.",
                        "All chosen samples retained including low coverage/failures; no GT quality cherry-picking."],
              "samples": summaries}
    if summaries:
        report["aggregate"] = {
            key: {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
            for key in ["raster_coverage", "depth_agreement_fraction", "depth_abs_median", "rgb_mae_on_depth_agreeing_pixels"]
            for vals in [[s["fused"][key] for s in summaries if s["fused"][key] is not None]] if vals
        }
        contact(args.output / "overview.jpg", overview, columns=4, cell_width=384)
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id"] + list(summaries[0]["fused"]) + ["coverage_gain_over_best_source"])
            writer.writeheader()
            for sample in summaries:
                writer.writerow({"sample_id": sample["sample_id"], **sample["fused"], "coverage_gain_over_best_source": sample["coverage_gain_over_best_source"]})
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report.get("aggregate", {}), indent=2))


if __name__ == "__main__":
    main()
