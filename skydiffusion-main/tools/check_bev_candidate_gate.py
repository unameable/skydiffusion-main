"""CPU audit of the height-candidate gate at the native matching grid.

Ground-truth target depth is sampled nearest at matching pixel centres directly
from its original image. It is then converted to world Z with the correspondingly
resized calibration. Neither depth averaging nor full-resolution output errors
are used as a substitute for the matching-grid diagnostic.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data._utils.collate import default_collate
from bev.dataset import WHUOMVSDataset, load_frame
from bev.geometry import unproject, resize_intrinsics
from bev.multiview import MultiViewHeightWarp, candidate_statistics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interval(eligible, values, fallback):
    lower = torch.where(eligible, values, torch.full_like(values,float("inf"))).amin(0)
    upper = torch.where(eligible, values, torch.full_like(values,-float("inf"))).amax(0)
    has = eligible.any(0)
    return (torch.where(has,lower,lower.new_full(lower.shape,fallback)),
            torch.where(has,upper,upper.new_full(upper.shape,fallback)), has)


def distance_to_interval(truth, lower, upper):
    return torch.maximum(lower-truth,truth-upper).clamp_min(0)


def describe(arrays):
    valid = arrays["valid"]
    masks = {"all_valid_gt":valid, "within_range_gt":valid & arrays["within_range"]}
    out = {}
    flag_names = [
        "out_of_range","nearest_bin_blocked","blocked_count0_with_other_multiview",
        "blocked_count1_with_other_multiview","blocked_without_any_multiview",
        "nearest_blocked_but_inside_eligible_hull","unreachable_in_gate_hull",
        "gate_added_unreachable_vs_any_source","no_eligible_fallback","has_any_multiview",
    ]
    value_names = ["gate_hull_distance","any_source_hull_distance","gate_extra_hull_distance",
                   "actual_predicted_height_abs_error","blocked_probability_mass"]
    for label, mask in masks.items():
        n = int(mask.sum())
        stats = {"pixels":n}
        for key in flag_names:
            count = int((arrays[key] & mask).sum())
            stats[key] = {"pixels":count,"fraction":count/n if n else None}
        for key in value_names:
            value = arrays[key][mask]
            stats[key] = {"mean":float(value.mean()) if n else None,
                          "p90":float(np.percentile(value,90)) if n else None,
                          "max":float(value.max()) if n else None}
        unreachable = mask & arrays["unreachable_in_gate_hull"]
        stats["hull_distance_mean_among_unreachable"] = (
            float(arrays["gate_hull_distance"][unreachable].mean()) if unreachable.any() else None)
        out[label] = stats
    return out


@torch.no_grad()
def inspect(model, inputs, gt, gt_valid):
    stats = candidate_statistics(inputs,model.height_values,model.config["match_stride"])
    count = stats["count"][0]
    comparable = count >= 2
    matches = comparable.any(0)
    any_source = count > 0
    eligible = torch.where(matches[None],comparable,any_source)
    values = model.height_values[:,None,None].expand_as(count)
    lower,upper,has = interval(eligible,values,model.config["plane_z"])
    base_lower,base_upper,base_has = interval(any_source,values,model.config["plane_z"])
    truth = torch.from_numpy(gt).to(values.dtype)
    valid = torch.from_numpy(gt_valid)
    within = (truth >= model.config["z_min"]) & (truth <= model.config["z_max"])
    # Nearest candidate is a diagnostic category, not a lower bound on error.
    nearest = ((truth-model.height_values[0])/(model.height_values[1]-model.height_values[0])).round()
    nearest = nearest.long().clamp(0,len(model.height_values)-1)
    blocked = ~torch.gather(eligible,0,nearest[None])[0]
    nearest_count = torch.gather(count,0,nearest[None])[0]
    dist = distance_to_interval(truth,lower,upper)
    base_dist = distance_to_interval(truth,base_lower,base_upper)
    height,probs,_ = model.select(stats,learned=True)
    tolerance = 1e-4
    output = {
        "valid":valid,"within_range":within,"out_of_range":~within,
        "nearest_bin_blocked":blocked,
        "blocked_count0_with_other_multiview":blocked & matches & (nearest_count == 0),
        "blocked_count1_with_other_multiview":blocked & matches & (nearest_count == 1),
        "blocked_without_any_multiview":blocked & ~matches,
        "nearest_blocked_but_inside_eligible_hull":blocked & (dist <= tolerance),
        "unreachable_in_gate_hull":dist > tolerance,
        "gate_added_unreachable_vs_any_source":(dist > tolerance) & (base_dist <= tolerance),
        "no_eligible_fallback":~has,"has_any_multiview":matches,
        "gate_hull_distance":dist,"any_source_hull_distance":base_dist,
        "gate_extra_hull_distance":(dist-base_dist).clamp_min(0),
        "actual_predicted_height_abs_error":(height[0]-truth).abs(),
        # When no candidate survives, select() ignores probabilities and returns
        # the configured plane. The uniform masked softmax there is not leakage.
        "blocked_probability_mass":torch.where(has,(probs[0]*(~eligible)).sum(0),torch.zeros_like(truth)),
    }
    arrays = {key:value.cpu().numpy() for key,value in output.items()}
    return arrays


def mask_picture(flag, valid):
    result = np.full((*valid.shape,3),125,np.uint8)
    result[valid] = np.where(flag[valid,None], [220,45,45], [35,180,80])
    return result


def preview(path, rows):
    h,w = rows[0][1].shape[:2]
    scale = 2
    titles = ["target","nearest bin blocked","unreachable hull","block but reachable","extra error / 25"]
    canvas = Image.new("RGB",(5*w*scale,len(rows)*(h*scale+24)),"white")
    draw = ImageDraw.Draw(canvas)
    for r,(sample_id,target,arrays) in enumerate(rows):
        v = arrays["valid"]
        heat = np.clip(arrays["gate_extra_hull_distance"]/25,0,1)
        rgbheat = np.stack([heat,np.zeros_like(heat),1-heat],-1)
        rgbheat[~v] = .5
        images = [target,mask_picture(arrays["nearest_bin_blocked"],v),
                  mask_picture(arrays["unreachable_in_gate_hull"],v),
                  mask_picture(arrays["nearest_blocked_but_inside_eligible_hull"],v),
                  (rgbheat*255).round().astype(np.uint8)]
        for c,img in enumerate(images):
            y = r*(h*scale+24)
            draw.text((c*w*scale+2,y+4),sample_id if c == 0 else titles[c],fill="black")
            resized = Image.fromarray(img).resize((w*scale,h*scale),Image.Resampling.NEAREST)
            canvas.paste(resized,(c*w*scale,y+24))
    canvas.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",type=Path,default=[
        Path("training_runs/bev_mv3_20261105"),Path("training_runs/bev_mv1_20261105")])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--overwrite-reports",action="store_true",
                   help="Replace only this audit's named JSON/PNG outputs in an existing directory.")
    args = p.parse_args()
    if args.output.exists() and not args.overwrite_reports:
        p.error("Use a new output directory")
    args.output.mkdir(parents=True,exist_ok=args.overwrite_reports)
    torch.set_num_threads(args.threads)
    report = {
        "notes":[
            "Pure CPU diagnostic, no model or source data modifications.",
            "The native matching grid is audited, before bilinear height upsampling.",
            "GT depth is nearest-sampled directly from original target depth to matching-grid pixel centres; adjusted K unprojects that grid.",
            "The lowest attainable matching-grid absolute error is distance to convex hull [minimum eligible height, maximum eligible height], with plane fallback if no candidate survives.",
            "A blocked nearest bin does not necessarily make continuous GT height unreachable: convex mixtures can lie between nonadjacent bins.",
            "Predicted full-resolution heights mix neighboring matching-grid estimates; this local low-grid bound is not a bound for full-resolution validation MAE.",
            "Gate uses in-frame source support, not occlusion visibility; valid target depth is not evidence that a source sees the same surface.",
            "Nearest clamped bin statistics for out-of-range labels are separate; within_range_gt is the interpretable candidate-gating denominator.",
            "Finite -10000 masks approximate hard exclusion; blocked probability mass is measured to check that approximation, set to zero at no-eligible plane fallback pixels because softmax output there is ignored.",
            "Fractions aggregate pixels, not per-image percentages. Error units match dataset world coordinates."
        ],"runs":{}
    }
    for run_path in args.runs:
        metadata = json.loads((run_path/"run_config.json").read_text(encoding="utf-8"))
        state = torch.load(run_path/"last.pt",map_location="cpu")
        if state.get("kind") != "multiview_height" or state["step"] != 2000:
            raise ValueError("Require formal multiview-height step-2000 checkpoint")
        contract = state["contract"]
        if contract != metadata["contract"]:
            raise ValueError("Checkpoint/metadata contract mismatch")
        model = MultiViewHeightWarp(**contract["model"]).eval()
        model.load_state_dict(state["model"])
        run_report = {"checkpoint":str(run_path/"last.pt"),"checkpoint_sha256":digest(run_path/"last.pt"),
                      "step":state["step"],"contract":contract,
                      "current_model_source_sha256":digest(Path(__file__).resolve().parents[1]/"bev/multiview.py"),
                      "recorded_model_source_sha256":metadata.get("source_sha256",{}).get("bev/multiview.py"),
                      "splits":{}}
        for split in ["val","train"]:
            root = contract[split+"_root"]
            manifest = metadata["args"][split+"_manifest"]
            if digest(manifest) != contract[split+"_manifest_sha256"]:
                raise ValueError("Manifest SHA differs from checkpoint")
            ds = WHUOMVSDataset(root,manifest,split,include_supervision=False,
                               image_hw=tuple(contract["image_hw"]),num_views=contract["num_views"])
            indices = contract["train_indices"] if split == "train" else list(range(len(ds)))
            all_arrays, samples, rows = [],[],[]
            mh,mw = [dim//model.config["match_stride"] for dim in contract["image_hw"]]
            for number,index in enumerate(indices):
                sample = ds[index]
                record = ds.samples[index]
                target = load_frame(Path(root)/record["area"],record["target"],True,(mh,mw))
                xyz,valid = unproject(target["depth"],target["K"],target["c2w"])
                truth = np.zeros((mh,mw),np.float32)
                truth[valid] = xyz[2]
                expected_K = resize_intrinsics(sample["inputs"]["target_K"],contract["image_hw"],(mh,mw))
                if not np.allclose(expected_K,target["K"],rtol=1e-5,atol=1e-4):
                    raise ValueError("Matching-grid calibration does not agree")
                inputs = default_collate([sample])["inputs"]
                arrays = inspect(model,inputs,truth,valid)
                samples.append({"sample_id":sample["sample_id"],**describe(arrays)})
                all_arrays.append(arrays)
                if number < 4:
                    rows.append((sample["sample_id"],target["rgb"],arrays))
            aggregate = {k:np.concatenate([a[k].ravel() for a in all_arrays]) for k in all_arrays[0]}
            split_report = {"sample_count":len(indices),"matching_hw":[mh,mw],
                            "aggregate":describe(aggregate),"samples":samples}
            run_report["splits"][split] = split_report
            name = run_path.name+"_"+split
            preview(args.output/(name+".png"),rows)
            (args.output/(name+".json")).write_text(json.dumps(split_report,indent=2,allow_nan=False),encoding="utf-8")
            print(name,json.dumps(split_report["aggregate"],allow_nan=False),flush=True)
        report["runs"][run_path.name] = run_report
        (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()
