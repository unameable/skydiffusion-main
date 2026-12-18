"""Offline paired diagnostic. No optimization, no inference use of reference labels.
Run under the project Python environment. Re-running creates a new result directory.
"""

import sys, os, csv
from pathlib import Path
from datetime import datetime

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path[:0] = [str(root / "tools"), str(root)]
os.chdir(root)
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
from train_guided_voxel_gaussian import (
    camera_inputs,
    REFERENCE,
    RUNS,
    load_split,
    OutputBlendModel,
    GuidedVoxelGaussian,
    install_depth_feature_residual,
    target_rgb,
    preview,
    to_image,
)
from diagnose_guided_roof import RESIDUAL_RUN
from bev.multiview import project_heights
from bev_matching_visibility import load_matching_truth, gt_source_visibility
from bev.output_blend_model import support_weighted_predictions
from bev.local_reliability import signals_from_probabilities
import torch, numpy as np
from torch.nn import functional as F

torch.set_num_threads(3)
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"
base = REFERENCE / "support_output_blend.pt"
model = OutputBlendModel.from_state(torch.load(base, map_location="cpu")).to(device)
g = model.guided
install_depth_feature_residual(g, RESIDUAL_RUN / "dav2.pt", base)
out = RUNS / "guided_voxel_gaussian_20261203_231110_498147"
gauss = torch.load(out / "gaussian.pt", map_location="cpu")
head = GuidedVoxelGaussian(**gauss["config"])
head.load_state_dict(gauss["model"])
model.with_guided_voxel_gaussian(head).to(device).requires_grad_(False).eval()
axis = g.sweep.height_values
step = float(axis[1] - axis[0])
print(device, step, g.sweep.config)


def estimate(inp):
    p = g.source_probabilities(inp)
    orig, logits, dep, supp = g.prepare(inp, p)
    h = torch.where(
        supp, ((logits + g.strength * dep).softmax(1) * axis[None, :, None, None]).sum(1), orig
    )
    inside = project_heights(inp, h[:, None])[1].all(1)[0, 0]
    return h[0], inside, p


def evaluate(ds, i):
    item = ds.samples[i]
    sid = item["sample_id"]
    inp = camera_inputs(ds, i, device)
    heights = []
    good = []
    for pair in ([0, 1], [0, 2], [1, 2], [0, 1, 2]):
        sub = {k: (v[:, pair] if k in ("images", "K", "c2w") else v) for k, v in inp.items()}
        h, ok, p = estimate(sub)
        heights.append(h)
        good.append(ok)
    surface, signals = signals_from_probabilities(inp, g, p, return_surface=True)
    native = tuple(h.shape)
    torch.testing.assert_close(
        F.interpolate(h[None, None], ds.image_hw, mode="bilinear", align_corners=False)[0, 0],
        surface["height"][0],
    )
    curve = support_weighted_predictions(model.single, inp)["support_ABC"]
    final = model.fuse_candidate(curve, surface["rgb"], signals)["rgb"]
    rgb = [surface["guided_base"], surface["rgb"], curve, final]
    target = target_rgb(ds, item).to(device)
    err = (
        F.adaptive_avg_pool2d((torch.cat(rgb) - target).square().mean(1), native).cpu().numpy()
    )
    gt, valid, _ = load_matching_truth(ds, i, native)
    check = gt_source_visibility(ds, i, gt, valid, tolerance=2.0)
    nvis = check["visible"].sum(0)
    gt = gt.numpy()
    within = valid.numpy() & (gt >= float(axis[0])) & (gt <= float(axis[-1]))
    use = within & torch.stack(good).all(0).cpu().numpy()
    zs = torch.stack(heights).cpu().numpy()
    dif = (zs - gt) / step
    span = np.ptp(zs[:3], axis=0) / step
    consistent = span <= 0.5
    shared = (dif.min(0) > 1) | (dif.max(0) < -1)
    bad = use & consistent & shared
    # Oracle intervention at native resolution, only on joint failures.
    # Bilinear interpolation and splatting can also affect adjacent pixels.
    changed = torch.where(
        torch.as_tensor(bad, device=device), torch.as_tensor(gt, device=device), h
    )
    alt = g.render(inp, changed[None])
    newgs = head(
        inp, alt["height"], p, g.depth.depth_values, alt["rgb"], support=alt["in_bounds"]
    )["rgb"]
    alterr = (
        F.adaptive_avg_pool2d(
            (torch.cat([alt["rgb"], newgs]) - target).square().mean(1), native
        )
        .cpu()
        .numpy()
    )
    allerr = np.concatenate([err, alterr], axis=0)
    if sid in {"area2_2679", "area3_2058", "area3_2686", "area3_2085"}:
        panels = {
            k: to_image(im.detach().cpu())
            for k, im in zip(
                ["target", "Gaussian", "oracle_h_Gaussian", "curve", "current_blend"],
                [target, surface["rgb"], newgs, curve, final],
            )
        }
        preview(output / (sid + ".png"), [(sid, panels)], list(panels), ds.image_hw)
    stats = {}
    groups = {
        "all": nvis >= 0,
        "1plus": nvis >= 1,
        "2plus": nvis >= 2,
        **{str(j): nvis == j for j in range(4)},
        "0_all_outside": (nvis == 0) & ~check["in_bounds"].any(0),
        "0_any_occluded": (nvis == 0) & check["occluded"].any(0),
        "0_other": (nvis == 0) & check["in_bounds"].any(0) & ~check["occluded"].any(0),
    }
    for name, ok in groups.items():
        m = bad & ok
        stats[name] = np.array(
            [
                int((use & ok).sum()),
                int((use & consistent & ok).sum()),
                int(m.sum()),
                *allerr[:, m].sum(1, dtype=np.float64).tolist(),
            ]
        )
    return sid, stats


def summarize(split, sid, group, values):
    arr = np.stack(values)
    s = arr.sum(0)
    row = dict(
        area=split,
        sample_id=sid,
        supported_views=group,
        eligible=int(s[0]),
        agree=int(s[1]),
        shared_error=int(s[2]),
        error_share_among_agree=round(s[2] / s[1], 6) if s[1] else "",
        samples_with_errors=int((arr[:, 2] > 0).sum()),
        samples_with_lower_GS_RMSE=int((arr[:, 8] < arr[:, 4]).sum()),
    )
    for name, total in zip(["warp", "GS", "curve", "blend", "oracle_warp", "oracle_GS"], s[3:]):
        row["RMSE_" + name] = round(np.sqrt(total / s[2]) * 255, 5) if s[2] else ""
    return row


def write_csv(name, rows):
    with (output / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    output = folder / datetime.now().strftime("check_%Y%m%d_%H%M%S")
    output.mkdir()
    print(output)
    details = []
    summary = []
    pooled = []
    for split in ("area2", "area3"):
        ds, _ = load_split(split)
        data = []
        for i in range(len(ds.samples)):
            sid, stats = evaluate(ds, i)
            data.append(stats)
            details.extend(summarize(split, sid, k, [v]) for k, v in stats.items())
            print(sid, stats["all"][:3].astype(int).tolist())
        pooled.extend(data)
        summary.extend(summarize(split, "total", k, [s[k] for s in data]) for k in stats)
    summary.extend(summarize("combined", "total", k, [s[k] for s in pooled]) for k in stats)
    write_csv("per_image.csv", details)
    write_csv("summary.csv", summary)
    print("Done")
