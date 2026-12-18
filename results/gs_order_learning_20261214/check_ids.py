"""Audit six frozen manifests using only metadata and target camera matrices."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS = HERE.parents[1] / "skydiffusion-main" / "data_splits"
WHU = Path(r"G:\datasets\WHU_OMVS")
MANIFESTS = {
    "train": SPLITS / "source_depth_spatial_20261118/train_manifest.json",
    "holdout": SPLITS / "source_depth_spatial_20261118/holdout_manifest.json",
    "area2": WHU / "geometry_validation_20_20261020/manifest.json",
    "area3": SPLITS / "area3_final_20/manifest.json",
    "new2": HERE / "new2.json",
    "new3": HERE / "new3.json",
}
Z = 750.
ROLES = ("target", "source")


def index(rows, key):
    out = {role: Counter() for role in ROLES}
    for row in rows:
        for role, frames in (("target", [row["target"]]), ("source", row["sources"])):
            for f in frames:
                value = int(f[key]) if key == "id" else Path(f[key]).as_posix().casefold()
                out[role][(row["area"], value)] += 1
    out["all"] = out["target"] + out["source"]
    return out


def shared(left, right):
    overlap = sorted(left["all"].keys() & right["all"].keys())
    return dict(count=len(overlap), by_area=dict(Counter(a for a, _ in overlap)),
                frames=overlap, role_counts={
                    f"{a}_vs_{b}": len(left[a].keys() & right[b].keys())
                    for a, b in product(ROLES, repeat=2)})


def footprint(row):
    path = WHU / "test/test" / row["area"] / "cams" / Path(row["target"]["name"]).with_suffix(".txt")
    lines = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if lines[0] != "Twc XrightYup":
        raise ValueError(path)
    T = np.array([s.split() for s in lines[1:5]], dtype=float)
    K = np.array([s.split() for s in lines[5:8]], dtype=float)
    h, w = row["target_hw"]
    pixels = np.array([[x, y, 1.] for x, y in product((0, w-1), (0, h-1))])
    rays = T[:3, :3] @ np.diag([1., -1., -1.]) @ np.linalg.solve(K, pixels.T)
    t = (Z - T[2, 3]) / rays[2]
    if not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError(path)
    xy = T[:2, 3] + (rays[:2] * t).T
    return np.array([xy.min(0), xy.max(0)])


def compare(old, new):
    rows, pairs = [], []
    for new_id, b in new.items():
        metrics = []
        for old_id, a in old.items():
            extents = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
            inter = np.maximum(extents, 0.).prod()
            union = (a[1] - a[0]).prod() + (b[1] - b[0]).prod() - inter
            metrics.append(dict(new=new_id, old=old_id, iou=float(inter / union),
                                distance=float(np.linalg.norm(a.mean(0) - b.mean(0)))))
        pairs.extend(metrics)
        overlaps = [m["old"] for m in metrics if m["iou"] > 0]
        rows.append(dict(new=new_id, overlap_count=len(overlaps), overlapping_old=overlaps,
                         max_iou=max(m["iou"] for m in metrics),
                         nearest_center_distance=min(m["distance"] for m in metrics)))
    return dict(new_targets=len(new), old_targets=len(old),
                new_with_overlap=sum(r["overlap_count"] > 0 for r in rows),
                old_with_overlap=len({p["old"] for p in pairs if p["iou"] > 0}),
                overlapping_pairs=sum(p["iou"] > 0 for p in pairs),
                max_old_overlaps_per_new=max(r["overlap_count"] for r in rows),
                max_iou=max(pairs, key=lambda p: p["iou"]),
                nearest_centers=min(pairs, key=lambda p: p["distance"]),
                details=rows)


def main():
    data, files, ids, names = {}, {}, {}, {}
    for key, path in MANIFESTS.items():
        raw = path.read_bytes()
        rows = json.loads(raw)["samples"]
        if rows != json.loads((HERE / f"{key}_ids.json").read_bytes()):
            raise ValueError(f"Cache ID manifest differs from original: {key}")
        if len({s["sample_id"] for s in rows}) != len(rows) or any(len(s["sources"]) != 3 for s in rows):
            raise ValueError(key)
        data[key] = rows
        ids[key], names[key] = index(rows, "id"), index(rows, "name")
        counts = ids[key]["all"]
        files[key] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                          matched_cache_manifest=True, samples=len(rows),
                          samples_per_area=dict(Counter(s["area"] for s in rows)),
                          total_frame_uses=sum(counts.values()), unique_frames=len(counts),
                          unique_by_area=dict(Counter(area for area, _ in counts)),
                          repeated_frames=[[a, i, n] for (a, i), n in counts.items() if n > 1])
    comparisons = {
        f"{a}_vs_{b}": dict(by_area_id=shared(ids[a], ids[b]),
                            by_area_filename=shared(names[a], names[b]))
        for a, b in combinations(data, 2)
    }
    spatial = {}
    for area in ("area2", "area3"):
        old, new = ({r["sample_id"]: footprint(r) for r in data[k]}
                    for k in (area, "new" + area[-1]))
        spatial[area] = compare(old, new)
        print(area, {k: v for k, v in spatial[area].items() if k != "details"})
    report = dict(
        scope="Manifest entries and target cameras only. No RGB or ground-truth arrays read.",
        identity="(area, image id), cross-checked by (area, normalized name). All target and source roles included.",
        manifests=files, cross_manifest=comparisons,
        no_cross_manifest_reuse=all(r["count"] == 0 for v in comparisons.values() for r in v.values()),
        spatial_method=dict(plane_z=Z, corners="pixel centers 0..W-1 and 0..H-1",
                            extent="XY axis-aligned bounds of the four forward ray intersections",
                            distance="Euclidean distance between box centers in scene units",
                            overlap="positive intersection area; approximate planar coverage only"),
        new_vs_old_target_footprints=spatial)
    print("no_cross_manifest_reuse", report["no_cross_manifest_reuse"])
    print("unique_frames", {k: v["unique_frames"] for k, v in files.items()})
    (HERE / "ids_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
