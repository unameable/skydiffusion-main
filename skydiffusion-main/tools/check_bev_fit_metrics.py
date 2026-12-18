"""Evaluate source-depth error and target edge alignment, on CPU and per image.

Read a bev_train checkpoint and its adjacent run_config.json. Use its actual
train subset / area2 validation manifest; no test data is accessed.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.baseline import SingleViewBEV, pixel_rays, scaled_intrinsics
from bev.dataset import WHUOMVSDataset


def luminance_gradient(image):
    """Concatenate signed horizontal and vertical differences of RGB luminance."""
    weights = image.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)
    y = (image * weights).sum(dim=1)
    return torch.cat([(y[:, :, 1:] - y[:, :, :-1]).flatten(),
                      (y[:, 1:, :] - y[:, :-1, :]).flatten()])


def depth_metrics(depth, inputs, labels, plane_z, constant_depth):
    oh, ow = depth.shape[-2:]
    gt = labels["source_depth"][:, 0]
    mask = labels["source_depth_valid"][:, 0]
    ih, iw = gt.shape[-2:]
    yy = ((torch.arange(oh) + .5) * ih / oh).long().clamp_max(ih - 1)
    xx = ((torch.arange(ow) + .5) * iw / ow).long().clamp_max(iw - 1)
    gt = gt[:, yy[:, None], xx[None]]
    mask = mask[:, yy[:, None], xx[None]]
    if not mask.any():
        raise ValueError("No valid source depths")
    K = scaled_intrinsics(inputs["K"][:, 0], (ih, iw), (oh, ow))
    T = inputs["c2w"][:, 0]
    ray_z = (T[:, :3, :3] @ pixel_rays(K, oh, ow))[:, 2].reshape(-1, oh, ow)
    plane_depth = (plane_z - T[:, 2, 3, None, None]) / ray_z
    plane_mask = mask & torch.isfinite(plane_depth) & (plane_depth > 0)
    if not plane_mask.any():
        raise ValueError("No valid forward intersections with diagnostic plane")
    return {
        "depth_mae": float((depth - gt).abs()[mask].mean()),
        "plane_depth_mae": float((plane_depth - gt).abs()[plane_mask].mean()),
        "plane_evaluable_fraction": float(plane_mask.sum() / mask.sum()),
        "constant_depth_mae": float((constant_depth - gt).abs()[mask].mean()),
    }


@torch.no_grad()
def score(model, item, plane_z, constant_depth):
    batch = default_collate([item])
    inputs, labels = batch["inputs"], batch["supervision"]
    out = model(inputs)
    gp, gt = map(luminance_gradient, (out["rgb"], labels["target_rgb"]))
    if gt.norm() == 0:
        raise ValueError("Constant target; gradient alignment undefined")
    native = out["expected_depth"]
    row = {"sample_id": item["sample_id"], **depth_metrics(native, inputs, labels, plane_z, constant_depth),
           "gradient_cosine": float(F.cosine_similarity(gp, gt, dim=0)),
           "gradient_norm_ratio": float(gp.norm() / gt.norm())}
    # Shared stride-4 grid for like-for-like depth comparisons with stride 2.
    h, w = labels["source_depth"].shape[-2:]
    if h % 4 or w % 4:
        raise ValueError("Common stride-4 depth comparison requires H,W divisible by 4")
    small = F.interpolate(native[:, None], size=(h//4, w//4),
                          mode="bilinear", align_corners=False)[:, 0]
    row["common_stride4_depth_mae"] = depth_metrics(small, inputs, labels, plane_z, constant_depth)["depth_mae"]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--expect-step", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--plane-z", default=750., type=float)
    p.add_argument("--constant-depth", default=270., type=float)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose another JSON filename")

    torch.set_num_threads(2)
    ck = torch.load(args.checkpoint, map_location="cpu")
    if ck["step"] != args.expect_step:
        p.error("Requested step {}, found {}".format(args.expect_step, ck["step"]))
    config = json.loads((args.checkpoint.parent / "run_config.json").read_text())
    contract = ck["contract"]
    if config["contract"] != contract:
        p.error("run_config.json and checkpoint contracts differ")
    result = {
        "checkpoint": str(args.checkpoint.resolve()), "step": ck["step"],
        "stride": contract["model"].get("feature_stride", 4),
        "image_hw": contract["image_hw"], "plane_z": args.plane_z, "constant_depth": args.constant_depth,
        "methods": [
            "CPU, no gradients. Source depth expectation from predicted depth probabilities.",
            "Native depth MAE over all valid GT samples at feature-grid pixel centres; distances in raw units.",
            "Additional common_stride4_depth_mae resamples predicted depths bilinearly onto the shared stride-4 grid.",
            "Plane baseline uses calibrated source rays intersecting the fixed horizontal plane; no target or depth used to predict.",
            "Concatenate signed horizontal/vertical forward differences of luminance (0.2126R + 0.7152G + 0.0722B).",
            "gradient_cosine compares prediction and target at corresponding full-image edge locations; norm ratio is predicted/target.",
            "Summaries are arithmetic means of per-image values, not pooled pixel scores.",
        ],
        "splits": {},
    }
    model = SingleViewBEV(**contract["model"]).eval()
    model.load_state_dict(ck["model"])
    for split in ("train", "val"):
        manifest = Path(config["args"][split + "_manifest"])
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if digest != contract[split + "_manifest_sha256"]:
            p.error("Manifest hash differs from checkpoint: " + str(manifest))
        ds = WHUOMVSDataset(contract[split + "_root"], manifest, split,
                            image_hw=tuple(contract["image_hw"]), num_views=1)
        indices = contract["train_indices"] if split == "train" else range(len(ds))
        rows = [score(model, ds[i], args.plane_z, args.constant_depth) for i in indices]
        if [r["sample_id"] for r in rows] != config[split + "_sample_ids"]:
            p.error("Evaluated sample IDs differ from run configuration")
        means = {k: sum(row[k] for row in rows) / len(rows) for k in rows[0] if k != "sample_id"}
        result["splits"][split] = {"n": len(rows), "manifest_sha256": digest, "means": means, "samples": rows}
        print(split, len(rows), means, flush=True)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
