"""Compare learned one/three-view plane sweep and fixed controls on CPU."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset
from bev.height import inverse_warp, target_world_height
from bev.baseline import SingleViewBEV
from bev.multiview import MultiViewHeightWarp, multiview_render, candidate_statistics
from compare_bev_height import digest, scores, to_image, preview, mean_metrics


def open_checkpoint(path, kind, expected_step):
    state = torch.load(path, map_location="cpu")
    if state["step"] != expected_step:
        raise ValueError("Checkpoint step differs: {} is {}, expected {}".format(path, state["step"], expected_step))
    run = json.loads((path.parent / "run_config.json").read_text(encoding="utf-8"))
    if state["contract"] != run["contract"]:
        raise ValueError("run_config and checkpoint contracts differ: " + str(path))
    cls = SingleViewBEV if kind == "bev" else MultiViewHeightWarp
    model = cls(**state["contract"]["model"]).eval()
    model.load_state_dict(state["model"])
    return model, state["contract"], run, {
        "path": str(path.resolve()), "sha256": digest(path), "step": state["step"],
        "contract": state["contract"],
    }


def first_view(inputs):
    return {k: value[:, :1] if k in ("images", "K", "c2w") else value
            for k, value in inputs.items()}


def geometric_map(model, inputs):
    """Argmax of the same unlearned prior+matching probabilities, no tuning."""
    stats = candidate_statistics(inputs, model.height_values, model.config["match_stride"])
    _, probs, entropy = model.select(stats, learned=False)
    low = model.height_values[probs.argmax(1)]
    any_support = (stats["count"] > 0).any(1)
    low = torch.where(any_support, low, torch.full_like(low, model.config["plane_z"]))
    h, w = map(int, inputs["target_hw"][0].tolist())
    height = F.interpolate(low[:, None], (h, w), mode="bilinear", align_corners=False)[:, 0]
    result = multiview_render(inputs, height)
    return {**result, "height": height, "entropy": entropy,
            "multi_support_fraction": stats["comparable"].any(1).float().mean()}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bev-checkpoint", type=Path, required=True)
    p.add_argument("--single-checkpoint", type=Path, required=True)
    p.add_argument("--three-checkpoint", type=Path, required=True)
    p.add_argument("--expect-step", type=int, default=2000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--include-source-ablation", action="store_true",
                   help="Evaluate trained 3-view weights with only the first source; inference distribution changes.")
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; select a new directory")
    torch.set_num_threads(2)
    loaded = {
        "BEV 1-view": open_checkpoint(args.bev_checkpoint, "bev", args.expect_step),
        "sweep 1-view learned": open_checkpoint(args.single_checkpoint, "sweep", args.expect_step),
        "sweep 3-view learned": open_checkpoint(args.three_checkpoint, "sweep", args.expect_step),
    }
    ref = loaded["BEV 1-view"][1]
    shared = ("train_root", "val_root", "image_hw", "train_indices",
              "train_manifest_sha256", "val_manifest_sha256")
    for name, (_, contract, run, _) in loaded.items():
        if any(contract[key] != ref[key] for key in shared):
            raise ValueError("Data protocol differs for " + name)
        for split in ("train", "val"):
            if digest(run["args"][split + "_manifest"]) != ref[split + "_manifest_sha256"]:
                raise ValueError("Manifest changed for " + name)
    single_cfg = loaded["sweep 1-view learned"][1]["model"]
    three_cfg = loaded["sweep 3-view learned"][1]["model"]
    if single_cfg != three_cfg:
        raise ValueError("One/three-view model configurations differ")
    for key in ("batch_size", "learning_rate", "height_weight", "seed"):
        if loaded["sweep 1-view learned"][1][key] != loaded["sweep 3-view learned"][1][key]:
            raise ValueError("One/three-view training settings differ: " + key)
    # View count must be recorded, not inferred from the run directory name.
    for name, expected_views in (("sweep 1-view learned", 1), ("sweep 3-view learned", 3)):
        contract, run = loaded[name][1:3]
        views = contract.get("num_views", run["args"].get("num_views", run["args"].get("views")))
        if views != expected_views:
            raise ValueError("Unexpected recorded source-view count for " + name + ": " + str(views))
    plane_z = three_cfg.get("plane_z", 750.)
    method_names = ["plane 3-view", "BEV 1-view", "sweep 1-view learned",
                    "sweep 3-view geometric", "sweep 3-view MAP diag",
                    "sweep 3-view learned", "GT height 3-view oracle"]
    if args.include_source_ablation:
        method_names.append("3-view weights 1 source")
    report = {
        "checkpoints": {name: state[3] for name, state in loaded.items()},
        "plane_z": plane_z,
        "notes": [
            "CPU evaluation on identical data hashes, training subset, sample order and image resolution; no area3.",
            "Geometric 3-view control uses Gaussian height prior plus matching cost and softmax expectation, no learned residual.",
            "MAP diag takes argmax of the SAME unlearned probabilities then bilinearly upsamples heights; all-unsupported low-grid locations fall back to plane Z. It is a diagnostic, not a separately tuned method.",
            "Fixed-plane 3-view control averages in-bounds RGB at fixed world Z; unsupported pixels use deterministic source-mean fill.",
            "full: every target pixel, including unsupported/occluded pixels; fixed_first_source_plane: identical source-1 plane mask for all methods.",
            "valid_target_height is a shared GT-label diagnostic mask. GT height 3-view oracle uses GT target height to warp and average sources; not a method or rigorous upper bound.",
            "Support masks indicate image bounds, not visibility; source RGB averaging can retain occlusion or exposure artifacts.",
            "Candidate truncation: if ANY height has >=2-view support, single-view-supported heights are excluded, even if true; with no two-view evidence, heights unsupported by every source are excluded. Increased in-bounds coverage is not proof of better geometry.",
            "Per-image PSNR/L1/gradient cosine and height MAE are averaged equally; null means undefined/no labels.",
            "All height diagnostics use target depths only in evaluation. Old BEV uses source-depth training supervision; sweep uses target height supervision.",
            "Both sweep training models have the same parameterization/settings apart from source count; 3-view geometric control is untrained.",
            "Optional 3-view weights with one source is an inference evidence ablation, not a separately trained fair baseline.",
            "Previews are first four entries, identical ordering for all methods; no sample selection by output quality.",
        ],
        "splits": {},
    }
    image_rows = {}
    for split in ("train", "val"):
        run = loaded["BEV 1-view"][2]
        ds = WHUOMVSDataset(ref[split + "_root"], run["args"][split + "_manifest"], split,
                            image_hw=tuple(ref["image_hw"]), num_views=3)
        indices = ref["train_indices"] if split == "train" else range(len(ds))
        methods, previews, checked_ids, fixed_coverage = {name: [] for name in method_names}, [], [], []
        for idx in indices:
            item = ds[idx]
            batch = default_collate([item])
            inputs, labels = batch["inputs"], batch["supervision"]
            one_input = first_view(inputs)
            target = labels["target_rgb"]
            checked_ids.append(item["sample_id"])
            gt_height = target_world_height(inputs, labels["target_depth"])
            gt_valid = labels["target_depth_valid"] & torch.isfinite(gt_height)
            height = torch.full_like(gt_height, plane_z)
            fixed_mask = inverse_warp(one_input, height)["in_bounds"]
            masks = {"full": torch.ones_like(fixed_mask), "fixed_first_source_plane": fixed_mask,
                     "valid_target_height": gt_valid}
            fixed_coverage.append(float(fixed_mask.float().mean()))
            plane = multiview_render(inputs, height)
            plane["height"] = height
            oracle = multiview_render(inputs, torch.where(gt_valid, gt_height, height))
            oracle["in_bounds"] &= gt_valid
            fill = inputs["images"].mean(dim=(1, 3, 4))[:, :, None, None]
            oracle["rgb"] = torch.where(oracle["in_bounds"][:, None], oracle["rgb"], fill)
            oracle["height"] = gt_height
            results = {
                "plane 3-view": plane,
                "BEV 1-view": loaded["BEV 1-view"][0](one_input),
                "sweep 1-view learned": loaded["sweep 1-view learned"][0](one_input),
                "sweep 3-view geometric": loaded["sweep 3-view learned"][0](inputs, learned=False),
                "sweep 3-view MAP diag": geometric_map(loaded["sweep 3-view learned"][0], inputs),
                "sweep 3-view learned": loaded["sweep 3-view learned"][0](inputs),
                "GT height 3-view oracle": oracle,
            }
            if args.include_source_ablation:
                results["3-view weights 1 source"] = loaded["sweep 3-view learned"][0](one_input)
            for name, result in results.items():
                row = {"sample_id": item["sample_id"], "scores": {
                    key: scores(result["rgb"], target, mask) for key, mask in masks.items()}}
                if "height" in result:
                    row["height_mae"] = float((result["height"] - gt_height).abs()[gt_valid].mean()) if gt_valid.any() else None
                if "in_bounds" in result:
                    row["in_bounds_fraction"] = float(result["in_bounds"].float().mean())
                if "multi_support_fraction" in result:
                    row["multi_support_fraction"] = float(result["multi_support_fraction"])
                if "entropy" in result:
                    row["mean_entropy"] = float(result["entropy"].mean())
                    row["normalized_entropy"] = row["mean_entropy"] / math.log(three_cfg["height_bins"])
                methods[name].append(row)
            if len(previews) < 4:
                images = {"source 1": to_image(one_input["images"][:, 0]), "target": to_image(target)}
                images.update({name: to_image(result["rgb"]) for name, result in results.items()})
                previews.append((item["sample_id"], images))
            print(split, item["sample_id"], flush=True)
        for name, (_, _, run, _) in loaded.items():
            if run[split + "_sample_ids"] != checked_ids:
                raise ValueError("Samples differ from recorded " + name)
        summaries = {}
        for name, rows in methods.items():
            means = mean_metrics(rows)
            for key in ("multi_support_fraction", "mean_entropy", "normalized_entropy"):
                vals = [row[key] for row in rows if key in row]
                if vals:
                    means[key] = sum(vals) / len(vals)
            summaries[name] = {"means": means, "samples": rows}
        report["splits"][split] = {
            "n": len(checked_ids), "sample_ids": checked_ids,
            "mean_fixed_mask_fraction": sum(fixed_coverage) / len(fixed_coverage), "methods": summaries}
        image_rows[split] = previews
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparison.json").write_text(payload + "\n", encoding="utf-8")
    for split, rows in image_rows.items():
        preview(args.output / (split + "_comparison.png"), rows,
                ["source 1"] + method_names + ["target"], ref["image_hw"])
    print("Saved to", args.output)


if __name__ == "__main__":
    main()
