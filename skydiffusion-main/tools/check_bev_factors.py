"""Factorial CPU diagnostic: freeze height once, change only RGB source count.

Uses train64 / area2-val20 checkpoints and data. Does not train or alter models.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
from torch.utils.data._utils.collate import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset
from bev.height import target_world_height
from bev.multiview import multiview_render
from compare_bev_multiview import open_checkpoint, first_view
from compare_bev_height import digest, scores, mean_metrics, to_image, preview


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def paired_difference(first, second, regions):
    """Per-image second minus first, keeping the sample pairing explicit."""
    if [x["sample_id"] for x in first] != [x["sample_id"] for x in second]:
        raise ValueError("Unpaired rows")
    by_sample, means = [], {}
    for a, b in zip(first, second):
        row = {"sample_id": a["sample_id"], "scores": {}}
        for region in regions:
            row["scores"][region] = {
                key: b["scores"][region][key] - a["scores"][region][key]
                if a["scores"][region][key] is not None and b["scores"][region][key] is not None else None
                for key in ("rgb_l1", "psnr", "gradient_cosine")}
        by_sample.append(row)
    for region in regions:
        means[region] = {}
        for key in ("rgb_l1", "psnr", "gradient_cosine"):
            values = [row["scores"][region][key] for row in by_sample if row["scores"][region][key] is not None]
            means[region][key] = sum(values) / len(values) if values else None
            means[region][key + "_n"] = len(values)
    return {"means": means, "samples": by_sample}


def assert_protocol(loaded):
    reference = loaded["H1"][1]
    keys = ("model", "train_root", "val_root", "image_hw", "train_indices",
            "train_manifest_sha256", "val_manifest_sha256",
            "batch_size", "learning_rate", "height_weight", "seed")
    for name, (_, contract, run, _) in loaded.items():
        if any(contract[key] != reference[key] for key in keys):
            raise ValueError("Checkpoint protocol mismatch for " + name)
        views = contract.get("num_views", run["args"].get("num_views"))
        if views != {"H1": 1, "H3": 3}[name]:
            raise ValueError("Incorrect recorded source count for " + name)
        for split in ("train", "val"):
            if digest(run["args"][split + "_manifest"]) != contract[split + "_manifest_sha256"]:
                raise ValueError("Manifest hash mismatch for " + name + " " + split)
        if len(contract["train_indices"]) != 64 or len(set(contract["train_indices"])) != 64:
            raise ValueError("Expected the exact 64-entry training subset")
    return reference


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--single-checkpoint", type=Path, required=True)
    p.add_argument("--three-checkpoint", type=Path, required=True)
    p.add_argument("--expect-step", type=int, default=2000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a new directory")
    torch.set_num_threads(2)
    loaded = {
        "H1": open_checkpoint(args.single_checkpoint, "sweep", args.expect_step),
        "H3": open_checkpoint(args.three_checkpoint, "sweep", args.expect_step),
    }
    reference = assert_protocol(loaded)
    cfg = reference["model"]
    if cfg["plane_z"] != 750.:
        raise ValueError("This recorded diagnostic requires fixed plane 750")
    height_names = ["plane750", "H1", "H3", "GTdiag"]
    method_names = [name + "/RGB" + str(views) for name in height_names for views in (1, 3)]
    regions = ("full", "fixed_first_source_plane", "same_height_first_source")
    report = {
        "schema_version": 1,
        "checkpoints": {name: value[3] for name, value in loaded.items()},
        "code_hashes": {
            str(path.relative_to(Path(__file__).resolve().parents[1])): digest(path)
            for path in [Path(__file__).resolve(),
                         Path(__file__).resolve().parents[1] / "bev/multiview.py",
                         Path(__file__).resolve().parents[1] / "bev/height.py",
                         Path(__file__).resolve().parent / "compare_bev_height.py",
                         Path(__file__).resolve().parent / "compare_bev_multiview.py"]
        },
        "height_sources": {
            "plane750": "Fixed world height 750, no learned prediction.",
            "H1": "Height predicted once by mv1 step2000 with first-source inputs.",
            "H3": "Height predicted once by mv3 step2000 with all three-source inputs.",
            "GTdiag": "Target Z-depth converted to world height; evaluation-only oracle diagnostic."
        },
        "notes": [
            "Each source height tensor is detached/cloned ONCE then reused unchanged for both renders. Its exact byte hash is recorded for both rows.",
            "RGB1 uses the first manifest source; RGB3 uses the identical first source plus the other two, averaging all in-bounds source samples.",
            "No model is rerun when changing RGB source count; this isolates rendering evidence at a frozen height.",
            "full includes every target pixel. Unsupported pixels use the same renderer's mean of available source images as deterministic fill.",
            "fixed_first_source_plane is the identical source-1 Z=750 in-bounds mask for all eight rows, independent of GT and predictions.",
            "same_height_first_source is a shared mask for the two renders of ONE height. It isolates color averaging inside first-view coverage, but must not be compared across different heights.",
            "All masks are in-bounds geometry, not occlusion/visibility. RGB3 averaging can introduce occlusion or exposure artifacts even within the first view.",
            "GTdiag is not a method or rigorous upper bound. Invalid GT height pixels are excluded from support and use source-mean fill, never favorable fallback colors.",
            "Height MAE uses the identical valid target-height pixels for every row, in raw data units.",
            "Image metrics computed per image then averaged equally. Paired deltas are RGB3 minus RGB1 or H3 minus H1; lower L1/MAE is better, higher PSNR/cosine is better.",
            "The checkpoints differ in training input count despite identical remaining settings; the height effect is an empirical checkpoint contrast, not proof of a causal mechanism.",
            "Training64 and validation20 share no area3 test access. Previews use first four manifest entries in identical order.",
        ],
        "splits": {},
    }
    saved_previews = {}
    for split in ("train", "val"):
        run = loaded["H1"][2]
        ds = WHUOMVSDataset(reference[split + "_root"], run["args"][split + "_manifest"],
                            split, image_hw=tuple(reference["image_hw"]), num_views=3)
        indices = reference["train_indices"] if split == "train" else list(range(len(ds)))
        if len(indices) != {"train": 64, "val": 20}[split]:
            raise ValueError("Unexpected dataset size")
        rows = {name: [] for name in method_names}
        checked_ids, previews, fixed_fractions = [], [], []
        for idx in indices:
            sample = ds[idx]
            batch = default_collate([sample])
            inputs3, labels = batch["inputs"], batch["supervision"]
            inputs1 = first_view(inputs3)
            target = labels["target_rgb"]
            true_height = target_world_height(inputs3, labels["target_depth"])
            valid_gt = labels["target_depth_valid"] & torch.isfinite(true_height)
            plane = torch.full_like(true_height, 750.)
            # These are the only two learned predictions in this sample's evaluation.
            heights = {
                "plane750": plane.detach().clone(),
                "H1": loaded["H1"][0](inputs1)["height"].detach().clone(),
                "H3": loaded["H3"][0](inputs3)["height"].detach().clone(),
                "GTdiag": torch.where(valid_gt, true_height, plane).detach().clone(),
            }
            fixed_mask = multiview_render(inputs1, plane)["in_bounds"]
            fixed_fractions.append(float(fixed_mask.float().mean()))
            checked_ids.append(sample["sample_id"])
            images = {"source 1": to_image(inputs1["images"][:, 0]), "target": to_image(target)}
            for name, height in heights.items():
                if not torch.isfinite(height).all():
                    raise ValueError("Nonfinite height from " + name)
                frozen_hash = tensor_digest(height)
                rendered = {}
                for views, model_inputs in ((1, inputs1), (3, inputs3)):
                    result = multiview_render(model_inputs, height)
                    if name == "GTdiag":
                        result["in_bounds"] &= valid_gt
                        result["support_count"] *= valid_gt
                        fill = model_inputs["images"].mean(dim=(1, 3, 4))[:, :, None, None]
                        result["rgb"] = torch.where(result["in_bounds"][:, None], result["rgb"], fill)
                    rendered[views] = result
                    if tensor_digest(height) != frozen_hash:
                        raise RuntimeError("Renderer mutated the frozen height tensor")
                if (rendered[1]["in_bounds"] & ~rendered[3]["in_bounds"]).any():
                    raise RuntimeError("Three-source render lost first-source geometric support")
                one_mask = rendered[1]["in_bounds"]
                masks = {"full": torch.ones_like(fixed_mask),
                         "fixed_first_source_plane": fixed_mask,
                         "same_height_first_source": one_mask}
                mae = float((height - true_height).abs()[valid_gt].mean()) if valid_gt.any() else None
                for views in (1, 3):
                    method = name + "/RGB" + str(views)
                    result = rendered[views]
                    row = {
                        "sample_id": sample["sample_id"], "height_source": name, "rgb_views": views,
                        "height_sha256": frozen_hash, "height_mae": mae,
                        "valid_gt_height_fraction": float(valid_gt.float().mean()),
                        "in_bounds_fraction": float(result["in_bounds"].float().mean()),
                        "mean_source_support_count": float(result["support_count"].float().mean()),
                        "extra_support_over_first": float((result["in_bounds"] & ~one_mask).float().mean()),
                        "mask_fractions": {key: float(mask.float().mean()) for key, mask in masks.items()},
                        "scores": {key: scores(result["rgb"], target, mask) for key, mask in masks.items()},
                    }
                    rows[method].append(row)
                    if len(previews) < 4:
                        images[method] = to_image(result["rgb"])
            if len(previews) < 4:
                previews.append((sample["sample_id"], images))
            print(split, sample["sample_id"], flush=True)
        for name, (_, _, run, _) in loaded.items():
            if run[split + "_sample_ids"] != checked_ids:
                raise ValueError("Evaluated sample IDs differ from " + name + " run")
        methods = {}
        for name, sample_rows in rows.items():
            means = mean_metrics(sample_rows)
            for key in ("valid_gt_height_fraction", "mean_source_support_count", "extra_support_over_first"):
                means[key] = sum(row[key] for row in sample_rows) / len(sample_rows)
            means["mask_fractions"] = {
                key: sum(row["mask_fractions"][key] for row in sample_rows) / len(sample_rows)
                for key in regions}
            methods[name] = {"means": means, "samples": sample_rows}
        render_effect = {name: paired_difference(rows[name + "/RGB1"], rows[name + "/RGB3"], regions)
                         for name in height_names}
        height_effect = {
            "RGB" + str(views): paired_difference(rows["H1/RGB" + str(views)], rows["H3/RGB" + str(views)],
                                                 ("full", "fixed_first_source_plane"))
            for views in (1, 3)
        }
        report["splits"][split] = {
            "n": len(checked_ids), "sample_ids": checked_ids,
            "mean_fixed_first_source_plane_fraction": sum(fixed_fractions) / len(fixed_fractions),
            "methods": methods, "paired_render_RGB3_minus_RGB1": render_effect,
            "paired_height_H3_minus_H1": height_effect,
        }
        saved_previews[split] = previews
        # Summary is visible immediately; output files are written only after all protocol checks succeed.
        print("SUMMARY", split, json.dumps({key: value["means"] for key, value in methods.items()}, allow_nan=False), flush=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "factorial.json").write_text(payload + "\n", encoding="utf-8")
    for split, rows in saved_previews.items():
        preview(args.output / (split + "_factorial.png"), rows,
                ["source 1"] + method_names + ["target"], reference["image_hw"])
    print("Saved to", args.output)


if __name__ == "__main__":
    main()
