"""Train-only analysis of failures under a previously frozen confidence policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.bev_confidence_metrics import apply_threshold,risk_summary


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(data,selected,population):
    selected = selected & population
    common = selected & data["valid"] & np.isfinite(data["matching_error"]) & np.isfinite(data["learned_error"])
    n = int(common.sum())
    matching = risk_summary(data["matching_error"],common)
    learned = risk_summary(data["learned_error"],common)
    return {
        "population_pixels":int(population.sum()),"selected_score_pixels":int(selected.sum()),
        "selected_common_valid_pixels":n,
        "matching":matching,"learned_same_mask":learned,
        "mae_gain_learned_minus_matching":learned["mae"]-matching["mae"] if n else None,
        "mean_selected_excess_over10":float(np.maximum(np.abs(data["matching_error"][common])-10,0).mean()) if n else None,
    }


def write(path,payload):
    path.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")


def visibility_audit(report,data,slices,selected,policy,manifest,output):
    import torch
    from PIL import Image,ImageDraw
    from bev.dataset import WHUOMVSDataset
    from tools.bev_matching_visibility import load_matching_truth,gt_source_visibility
    torch.set_num_threads(4)
    contract = policy["contract"]
    if digest(manifest) != contract["train_manifest_sha256"]:
        raise ValueError("Training manifest does not match frozen policy")
    ds = WHUOMVSDataset(contract["train_root"],manifest,"train",include_supervision=False,
                        image_hw=tuple(contract["image_hw"]),num_views=contract["num_views"])
    hw = tuple(x//contract["model"]["match_stride"] for x in contract["image_hw"])
    indexed = {entry["id"]:(entry,index) for entry,index in zip(slices,contract["train_indices"])}
    output_rows,records = [],[]
    for ranked in report["ranked_examples"][:4]:
        entry,index = indexed[ranked["id"]]
        if ds.samples[index]["sample_id"] != entry["id"] or ds.samples[index]["area"] != entry["area"]:
            raise ValueError("Train example order/ID mismatch")
        gt,valid,rgb = load_matching_truth(ds,index,hw)
        vis = gt_source_visibility(ds,index,gt,valid,tolerance=1.)
        sl = slice(entry["start"],entry["end"])
        mask = selected[sl].reshape(hw) & valid.numpy()
        err = np.abs(data["matching_error"][sl]).reshape(hw)
        bad = mask & np.isfinite(err) & (err>10.)
        counts = {key:vis[key].sum(0) for key in ("in_bounds","depth_known","visible","occluded","front_mismatch")}
        groups = {}
        for name,m in {"selected":mask,"selected_bad10":bad,"selected_good_le10":mask & np.isfinite(err) & (err<=10.)}.items():
            n = int(m.sum())
            flags = {
                "fewer_than_two_original_in_bounds":counts["in_bounds"]<2,
                "fewer_than_two_known_source_depths":counts["depth_known"]<2,
                "fewer_than_two_depth_agreeing_sources":counts["visible"]<2,
                "at_least_one_occluded_source":counts["occluded"]>0,
                "at_least_one_front_mismatch":counts["front_mismatch"]>0,
                "in_bounds_with_unknown_source_depth":(vis["in_bounds"] & ~vis["depth_known"]).any(0),
            }
            groups[name] = {"pixels":n,**{key:{"pixels":int((flag&m).sum()),
                "fraction":float((flag&m).sum()/n) if n else None} for key,flag in flags.items()},
                "mean_depth_agreeing_sources":float(counts["visible"][m].mean()) if n else None}
        records.append({"id":entry["id"],"area":entry["area"],"ranking_statistic":ranked["mean_selected_excess_over10"],
                        "source_hw":vis["source_hw"].tolist(),"source_names":vis["source_names"],
                        "tolerance":1.,"groups":groups})
        def color(mask,background=(35,35,35),foreground=(225,50,45)):
            im = np.empty((*hw,3),np.uint8); im[:] = background; im[mask] = foreground
            return im
        visible_rgb = np.array([[100,15,20],[230,130,20],[70,170,85],[20,110,230]],np.uint8)[counts["visible"].clip(0,3)]
        edge = np.minimum(data["matching_height"][sl]-contract["model"]["z_min"],
                          contract["model"]["z_max"]-data["matching_height"][sl]).reshape(hw)<=report["bin_spacing"]+1e-5
        output_rows.append((entry["id"],[rgb,color(bad),visible_rgb,color(mask & (counts["occluded"]>0)),color(mask & edge)]))
    h,w = hw
    labels = ["target","selected bad10","GT agreeing count 0-3","selected any occluded","selected edge bin"]
    canvas = Image.new("RGB",(w*2*5,len(output_rows)*(h*2+24)),"white")
    draw = ImageDraw.Draw(canvas)
    for r,(name,images) in enumerate(output_rows):
        y = r*(h*2+24)
        for c,image in enumerate(images):
            draw.text((c*w*2+2,y+4),name if c==0 else labels[c],fill="black")
            canvas.paste(Image.fromarray(image).resize((w*2,h*2),Image.Resampling.NEAREST),(c*w*2,y+24))
    canvas.save(output/"top4_visibility.png")
    report["top4_offline_visibility"] = {
        "notes":["Only TRAIN target/source GT depths used; no validation results or model changes.",
                 "Depth agreement is a surrogate, not semantic visibility. Source Z tolerance=1 raw unit.",
                 "Bounds are original nearest-pixel footprints, not the model's stricter low-resolution bilinear bounds.",
                 "Unknown source depth is not counted as occluded; fractions with differing denominators are not additive.",
                 "The four examples were preselected by mean(max(abs(MAP_error)-10,0)) over selected valid pixels; this is a biased failure audit, not an all-training prevalence estimate."],
        "examples":records}
    write(output/"report.json",report)
    print("VISIBILITY",json.dumps(report["top4_offline_visibility"],allow_nan=False),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("training_runs/bev_confidence_20261106"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--with-visibility",action="store_true")
    p.add_argument("--train-manifest",type=Path,default=Path("G:/datasets/WHU_OMVS/train_baseline_64_20261021_v2/train_manifest.json"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output directory")
    # The program intentionally never opens report.json, val_cache or val_samples.
    cache_path,policy_path,samples_path = [args.input/name for name in ("train_cache.npz","policy.json","train_samples.json")]
    with np.load(cache_path,allow_pickle=False) as stored:
        data = {key:stored[key] for key in stored.files}
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    slices = json.loads(samples_path.read_text(encoding="utf-8"))
    contract = policy["contract"]
    score_name = policy["selected_score"]
    if score_name != "negative_min_cost":
        raise ValueError("This predeclared audit requires the frozen negative_min_cost policy")
    threshold = policy["thresholds"]["0.4"]["threshold"]
    selected = apply_threshold(data["score_"+score_name],data["eligible"],threshold)
    expected = policy["thresholds"]["0.4"]["kept_count"]
    if int(selected.sum()) != expected:
        raise ValueError("Frozen selection count does not match train cache")
    if len(slices) != len(contract["train_indices"]):
        raise ValueError("Sample mapping differs from policy train indices")
    total = len(selected)
    previous = 0
    for entry in slices:
        if entry["start"]!=previous or entry["end"]<=entry["start"] or entry["end"]>total:
            raise ValueError("Invalid/gapped sample cache offsets")
        if not np.all(data["area"][entry["start"]:entry["end"]]==entry["area"]) or entry["area"] not in ("area1","area4","area5","area6"):
            raise ValueError("Sample mapping is not the recorded training areas")
        previous = entry["end"]
    if previous != total:
        raise ValueError("Incomplete sample mapping")
    model = contract["model"]
    spacing = (model["z_max"]-model["z_min"])/(model["height_bins"]-1)
    nearest_edge = np.minimum(data["matching_height"]-model["z_min"],model["z_max"]-data["matching_height"])
    edge = np.isfinite(nearest_edge) & (nearest_edge<=spacing+1e-5)
    groups = {
        "all":np.ones(total,bool),"winner_support2":data["winner_support"]==2,
        "winner_support3":data["winner_support"]==3,
        "finite_candidates3to9":(data["finite_count"]>=3)&(data["finite_count"]<=9),
        "finite_candidates_ge10":data["finite_count"]>=10,
        "edge_within_one_bin":edge,
        "interior_beyond_one_bin":np.isfinite(nearest_edge)&~edge,
        "winner2_edge":(data["winner_support"]==2)&edge,
        "winner3_edge":(data["winner_support"]==3)&edge,
        "winner2_interior":(data["winner_support"]==2)&~edge,
        "winner3_interior":(data["winner_support"]==3)&~edge,
    }
    per_area = {}
    for area in ["all_train","area1","area4","area5","area6"]:
        area_mask = np.ones(total,bool) if area=="all_train" else data["area"]==area
        per_area[area] = {key:summary(data,selected,mask & area_mask) for key,mask in groups.items()}
    per_sample = []
    for entry in slices:
        m = np.zeros(total,bool);m[entry["start"]:entry["end"]] = True
        per_sample.append({"id":entry["id"],"area":entry["area"],**summary(data,selected,m)})
    ranked = sorted([x for x in per_sample if x["mean_selected_excess_over10"] is not None],
                    key=lambda x:(-x["mean_selected_excess_over10"],x["id"]))
    report = {
        "policy_sha256":digest(policy_path),"train_cache_sha256":digest(cache_path),"train_samples_sha256":digest(samples_path),
        "selected_score":score_name,"threshold":threshold,"requested_train_keep":.4,
        "selected_score_pixels":int(selected.sum()),"bin_spacing":spacing,
        "edge_definition":"Chosen matching height <= z_min+one bin, or >= z_max-one bin (inclusive; tolerance 1e-5).",
        "ranking_definition":"Descending per-image mean(max(abs(MAP_error)-10,0)) among frozen selected common-valid pixels; sample ID tie-break.",
        "notes":["All numbers are TRAIN ONLY; policy/threshold remain frozen.",
                 "MAP and learned metrics use the same selected valid finite-error pixels.",
                 "Support count means in-frame evidence at the MAP candidate, not GT visibility.",
                 "No new score, threshold, fusion, or network setting is selected by this analysis."],
        "per_area":per_area,"samples":per_sample,"ranked_examples":ranked}
    args.output.mkdir(parents=True)
    write(args.output/"report.json",report)
    print("CACHE_STRATA",json.dumps(per_area["all_train"],allow_nan=False),flush=True)
    print("TOP4",json.dumps(ranked[:4],allow_nan=False),flush=True)
    if args.with_visibility:
        visibility_audit(report,data,slices,selected,policy,args.train_manifest,args.output)


if __name__ == "__main__":
    main()
