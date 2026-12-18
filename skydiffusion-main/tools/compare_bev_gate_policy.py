"""CPU single-variable comparison of strict versus neutral_missing candidate gates."""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data._utils.collate import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset
from bev.height import target_world_height
from bev.multiview import multiview_render
from compare_bev_multiview import open_checkpoint, first_view
from compare_bev_height import digest, scores, mean_metrics, to_image, preview
from check_bev_factors import paired_difference


def checked_contract(loaded):
    normalized = {}
    for name, (_, contract, run, _) in loaded.items():
        current = copy.deepcopy(contract)
        policy = current["model"].pop("candidate_policy", "strict")
        expected_policy = "strict" if name == "strict" else "neutral_missing"
        if policy != expected_policy:
            raise ValueError("Unexpected candidate policy for " + name + ": " + policy)
        distribution_weight = current.pop("distribution_weight", 0.)
        if distribution_weight != (.1 if name == "neutral_missing_CE01" else 0.):
            raise ValueError("Unexpected distribution supervision weight for " + name)
        if contract["num_views"] != 3:
            raise ValueError("Both methods must use three sources")
        if run["args"].get("resume") is not None:
            raise ValueError("This comparison expects both runs trained from initialization")
        if run["args"]["steps"] != 2000:
            raise ValueError("Expected exactly 2000 training steps")
        for split in ("train", "val"):
            if digest(run["args"][split + "_manifest"]) != contract[split + "_manifest_sha256"]:
                raise ValueError("Manifest changed for " + name)
        if len(contract["train_indices"]) != 64 or len(set(contract["train_indices"])) != 64:
            raise ValueError("Expected the same 64 distinct training samples")
        normalized[name] = current
    # Check every contract field; only the explicitly normalized policy may differ.
    if any(value != normalized["strict"] for value in normalized.values()):
        raise ValueError("Contracts differ beyond candidate_policy and optional distribution_weight")
    return normalized["strict"]


def height_image(value, valid, z_min, z_max):
    v = value[0].cpu().numpy()
    valid = valid[0].cpu().numpy()
    ratio = np.clip((v - z_min) / (z_max - z_min), 0, 1)
    anchors = np.array([[0, 42, 90], [80, 178, 153], [242, 165, 65], [174, 23, 54]], float)
    colors = np.stack([np.interp(ratio, [0, 1/3, 2/3, 1], anchors[:, c]) for c in range(3)], -1)
    colors[~valid] = [105, 105, 105]
    return Image.fromarray(colors.round().astype(np.uint8))


def height_preview(path, rows, image_hw, z_min, z_max, names):
    h, w = image_hw
    columns = ["GT height (diagnostic)"] + [name + " height" for name in names]
    base_h = len(rows) * (h + 35)
    canvas = Image.new("RGB", (len(columns) * w, base_h + 45), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (sample_id, images) in enumerate(rows):
        y = i * (h + 35)
        for j, title in enumerate(columns):
            draw.text((j*w+3, y+3), title, fill="black")
            if j == 0:
                draw.text((j*w+3, y+17), sample_id, fill="black")
            canvas.paste(images[title], (j*w, y+35))
    strip = torch.linspace(z_min, z_max, len(columns)*w-10)[None, None].expand(1, 12, -1)
    scale = height_image(strip, torch.ones_like(strip, dtype=torch.bool), z_min, z_max)
    canvas.paste(scale, (5, base_h+5))
    draw.text((5, base_h+23), str(z_min) + " raw height units", fill="black")
    draw.text((len(columns)*w-80, base_h+23), str(z_max), fill="black")
    canvas.save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict-checkpoint", type=Path, required=True)
    p.add_argument("--neutral-checkpoint", type=Path, required=True)
    p.add_argument("--distribution-checkpoint", type=Path,
                   help="Optional neutral_missing model trained with soft-bin CE weight 0.1 only.")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; select a new directory")
    torch.set_num_threads(2)
    loaded = {
        "strict": open_checkpoint(args.strict_checkpoint, "sweep", 2000),
        "neutral_missing": open_checkpoint(args.neutral_checkpoint, "sweep", 2000),
    }
    if args.distribution_checkpoint:
        loaded["neutral_missing_CE01"] = open_checkpoint(args.distribution_checkpoint, "sweep", 2000)
    shared = checked_contract(loaded)
    cfg = shared["model"]
    if cfg["plane_z"] != 750.:
        raise ValueError("Expected fixed plane 750 for shared-mask evaluation")
    report = {
        "schema_version": 1,
        "checkpoints": {name: item[3] for name, item in loaded.items()},
        "protocol_equal_after_removing_only_candidate_policy": True,
        "shared_contract": shared,
        "code_hashes": {str(path.relative_to(Path(__file__).resolve().parents[1])): digest(path)
                        for path in [Path(__file__).resolve(),
                                     Path(__file__).resolve().parents[1]/"bev/multiview.py",
                                     Path(__file__).resolve().parent/"compare_bev_height.py"]},
        "notes": [
            "Single-variable experiment: every checkpoint contract field is equal except model.candidate_policy, with missing field normalized to strict.",
            "Both runs start from initialization, seed42, exactly2000 updates; three sources, identical target-height MAE supervision. No CE addition is part of this comparison.",
            "CPU evaluation, identical train64/area2-val20 manifest hashes, training indices, source order and sample IDs; no area3.",
            "fixed_first_source_plane is the exact same first-source Z750 in-bounds mask for both outputs; full includes all target pixels.",
            "Support fractions indicate in-bounds sampling, not visibility or correct height. Unsupported pixels receive the renderer's deterministic source-mean fill.",
            "Neutral missing does not remove absent-overlap hypotheses; their matching cost is the mean observed cost for that ray. Gaussian height prior and learned residual remain.",
            "Height MAE uses valid GT target Z-depth converted to world height; GT is used only for metrics and diagnostic visualizations.",
            "RGB metrics and height error are computed per image then averaged equally. Paired deltas are neutral_missing minus strict.",
            "Previews show first four samples in fixed order; all height maps share one color scale and invalid GT is grey.",
            "This is one seed and small validation set; paired changes describe this run rather than statistical generalization guarantees.",
        ],
        "splits": {},
    }
    if args.distribution_checkpoint:
        report.pop("protocol_equal_after_removing_only_candidate_policy")
        report["protocol_equal_after_removing_candidate_policy_and_distribution_weight"] = True
        report["notes"][0] = "Gate pair differs only in candidate_policy; optional CE row differs from neutral_missing only in distribution_weight=0.1. Every other contract field is identical."
        report["notes"][1] = "All runs start from initialization, seed42, exactly2000 updates, three sources and target-height MAE supervision. Optional CE row alone adds two-neighbour-bin height-distribution cross-entropy at weight0.1."
    previews = {}
    for split in ("train", "val"):
        run = loaded["strict"][2]
        ds = WHUOMVSDataset(shared[split+"_root"], run["args"][split+"_manifest"], split,
                            image_hw=tuple(shared["image_hw"]), num_views=3)
        indices = shared["train_indices"] if split == "train" else list(range(len(ds)))
        if len(indices) != {"train": 64, "val": 20}[split]:
            raise ValueError("Unexpected sample count")
        method_rows = {name: [] for name in loaded}
        checked_ids, rgb_rows, height_rows, fractions = [], [], [], []
        for idx in indices:
            sample = ds[idx]
            batch = default_collate([sample])
            inputs, labels = batch["inputs"], batch["supervision"]
            target = labels["target_rgb"]
            gt = target_world_height(inputs, labels["target_depth"])
            valid = labels["target_depth_valid"] & torch.isfinite(gt)
            plane = torch.full_like(gt, 750.)
            fixed = multiview_render(first_view(inputs), plane)["in_bounds"]
            masks = {"full": torch.ones_like(fixed), "fixed_first_source_plane": fixed}
            fractions.append(float(fixed.float().mean()))
            checked_ids.append(sample["sample_id"])
            rgb_images = {"source 1": to_image(inputs["images"][:, 0]), "target": to_image(target)}
            height_images = {"GT height (diagnostic)": height_image(gt, valid, cfg["z_min"], cfg["z_max"])}
            for name, (model, _, _, _) in loaded.items():
                result = model(inputs)
                row = {"sample_id": sample["sample_id"],
                       "scores": {key: scores(result["rgb"], target, mask) for key, mask in masks.items()},
                       "height_mae": float((result["height"]-gt).abs()[valid].mean()) if valid.any() else None,
                       "height_mae_fixed_mask": float((result["height"]-gt).abs()[valid & fixed].mean()) if (valid & fixed).any() else None,
                       "in_bounds_fraction": float(result["in_bounds"].float().mean()),
                       "mean_source_support_count": float(result["support_count"].float().mean()),
                       "normalized_entropy": float(result["entropy"].mean()) / math.log(cfg["height_bins"]),
                       "valid_gt_height_fraction": float(valid.float().mean()),
                       "mean_predicted_height": float(result["height"].mean()),
                       "fixed_mask_fraction": float(fixed.float().mean())}
                method_rows[name].append(row)
                if len(rgb_rows) < 4:
                    rgb_images[name+" RGB"] = to_image(result["rgb"])
                    height_images[name+" height"] = height_image(result["height"],
                                                                torch.ones_like(valid), cfg["z_min"], cfg["z_max"])
            if len(rgb_rows) < 4:
                rgb_rows.append((sample["sample_id"], rgb_images))
                height_rows.append((sample["sample_id"], height_images))
            print(split, sample["sample_id"], flush=True)
        for name, (_, _, run, _) in loaded.items():
            if checked_ids != run[split+"_sample_ids"]:
                raise ValueError("Sample IDs differ from recorded " + name)
        methods = {}
        extra = ("height_mae_fixed_mask", "mean_source_support_count", "normalized_entropy",
                 "valid_gt_height_fraction", "mean_predicted_height", "fixed_mask_fraction")
        for name, rows in method_rows.items():
            means = mean_metrics(rows)
            for key in extra:
                values = [row[key] for row in rows if row[key] is not None]
                means[key] = sum(values)/len(values) if values else None
            methods[name] = {"means": means, "samples": rows}
        paired = paired_difference(method_rows["strict"], method_rows["neutral_missing"],
                                   ("full", "fixed_first_source_plane"))
        paired["additional_means"] = {}
        paired_keys = ("height_mae", "height_mae_fixed_mask", "in_bounds_fraction",
                       "mean_source_support_count", "normalized_entropy")
        for i, row in enumerate(paired["samples"]):
            for key in paired_keys:
                a, b = method_rows["strict"][i][key], method_rows["neutral_missing"][i][key]
                row[key] = b-a if a is not None and b is not None else None
        for key in paired_keys:
            values = [row[key] for row in paired["samples"] if row[key] is not None]
            paired["additional_means"][key] = sum(values)/len(values) if values else None
        paired["full_psnr_improved_samples"] = sum(row["scores"]["full"]["psnr"] > 0 for row in paired["samples"])
        paired["height_mae_improved_samples"] = sum(row["height_mae"] < 0 for row in paired["samples"] if row["height_mae"] is not None)
        report["splits"][split] = {
            "n": len(checked_ids), "sample_ids": checked_ids,
            "mean_fixed_mask_fraction": sum(fractions)/len(fractions),
            "methods": methods, "paired_neutral_minus_strict": paired}
        if args.distribution_checkpoint:
            reference_rows = method_rows["neutral_missing"]
            distribution_rows = method_rows["neutral_missing_CE01"]
            ce_pair = paired_difference(reference_rows, distribution_rows,
                                        ("full", "fixed_first_source_plane"))
            ce_pair["additional_means"] = {}
            for i, row in enumerate(ce_pair["samples"]):
                for key in paired_keys:
                    a, b = reference_rows[i][key], distribution_rows[i][key]
                    row[key] = b-a if a is not None and b is not None else None
            for key in paired_keys:
                values = [row[key] for row in ce_pair["samples"] if row[key] is not None]
                ce_pair["additional_means"][key] = sum(values)/len(values) if values else None
            ce_pair["full_psnr_improved_samples"] = sum(row["scores"]["full"]["psnr"] > 0 for row in ce_pair["samples"])
            ce_pair["height_mae_improved_samples"] = sum(row["height_mae"] < 0 for row in ce_pair["samples"] if row["height_mae"] is not None)
            report["splits"][split]["paired_distribution_minus_neutral"] = ce_pair
        previews[split] = (rgb_rows, height_rows)
        print("SUMMARY", split, json.dumps({name: item["means"] for name, item in methods.items()}, allow_nan=False), flush=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"comparison.json").write_text(payload+"\n", encoding="utf-8")
    for split, (rgb_rows, height_rows) in previews.items():
        preview(args.output/(split+"_rgb.png"), rgb_rows,
                ["source 1"] + [name + " RGB" for name in loaded] + ["target"], shared["image_hw"])
        height_preview(args.output/(split+"_height.png"), height_rows, shared["image_hw"],
                       cfg["z_min"], cfg["z_max"], loaded)
    print("Saved to", args.output)


if __name__ == "__main__":
    main()
