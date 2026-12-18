"""CPU-only source camera-Z depth accuracy probe on a training manifest.

Extracts the existing encoder + depth head; source RGB is its only input.
Labels are sampled once from native EXR at feature-grid pixel centres.
No target images/depths, validation split, training, or guard inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np
import PIL
from PIL import Image
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bev.baseline import SingleViewBEV
from bev.dataset import WHUOMVSDataset, load_frame


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_depth_at_centers(depth,valid,new_hw):
    """Nearest sampling from the supplied grid, with explicit invalid labels."""
    depth=np.asarray(depth)
    valid=np.asarray(valid,dtype=bool)
    if depth.ndim!=2 or valid.shape!=depth.shape or min(depth.shape)<1:
        raise ValueError("Require nonempty matching depth/valid H,W arrays")
    h,w=map(int,new_hw)
    if min(h,w)<1:
        raise ValueError("Output dimensions must be positive")
    ih,iw=depth.shape
    yy=np.minimum(((np.arange(h)+.5)*ih/h).astype(np.int64),ih-1)
    xx=np.minimum(((np.arange(w)+.5)*iw/w).astype(np.int64),iw-1)
    sampled=depth[yy[:,None],xx[None,:]]
    mask=valid[yy[:,None],xx[None,:]] & np.isfinite(sampled) & (sampled>0)
    return np.where(mask,sampled,0),mask


def error_metrics(errors):
    """Absolute accuracy summaries plus signed prediction-minus-GT bias."""
    errors=np.asarray(errors,dtype=np.float64).reshape(-1)
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite prediction error must not be silently dropped")
    if not errors.size:
        return dict(n=0,mae=None,median=None,p90=None,bias=None,
                    within_1_fraction=None,within_2_fraction=None,within_4_fraction=None)
    absolute=np.abs(errors)
    return dict(n=int(errors.size),mae=float(absolute.mean()),median=float(np.median(absolute)),
                p90=float(np.percentile(absolute,90)),bias=float(errors.mean()),
                within_1_fraction=float((absolute<=1.).mean()),
                within_2_fraction=float((absolute<=2.).mean()),
                within_4_fraction=float((absolute<=4.).mean()))


def aggregate(rows,arrays,indices):
    selected=[rows[i] for i in indices]
    valid=sum(r["valid_gt_pixels"] for r in selected)
    pixels=sum(r["feature_pixels"] for r in selected)
    in_range=sum(r["in_range_gt_pixels"] for r in selected)
    result=dict(source_frames=len(selected),feature_pixels=pixels,valid_gt_pixels=valid,
                valid_gt_fraction=valid/pixels if pixels else None,
                in_range_gt_pixels=in_range,in_range_gt_fraction=in_range/valid if valid else None)
    for method in ("expected","argmax","legacy_two_stage_minus_direct_gt"):
        values=[arrays[i][method] for i in indices]
        result[method]=error_metrics(np.concatenate(values) if values else np.array([]))
    return result


def grouped(rows,arrays,key):
    groups={}
    for i,row in enumerate(rows):
        groups.setdefault(str(key(row)),[]).append(i)
    return {group:aggregate(rows,arrays,indices) for group,indices in sorted(groups.items())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=1)
    args=parser.parse_args()
    if args.output.exists():parser.error("Use a new output directory")
    if args.threads<1:parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    checkpoint=torch.load(args.checkpoint,map_location="cpu")
    contract=checkpoint["contract"]
    if checkpoint.get("kind") not in (None,"single_view_bev"):
        parser.error("This probe requires a SingleViewBEV checkpoint")
    manifest_sha=digest(args.manifest)
    if manifest_sha!=contract["train_manifest_sha256"]:
        parser.error("Training manifest hash differs from the checkpoint")
    root=(args.root or Path(contract["train_root"])).resolve()
    # Validation checks metadata only; never call dataset[i] (that would read target labels).
    dataset=WHUOMVSDataset(root,args.manifest,"train",include_supervision=False)
    trained_indices=set(map(int,contract["train_indices"]))
    if not trained_indices or min(trained_indices)<0 or max(trained_indices)>=len(dataset):
        parser.error("Checkpoint train indices are invalid")
    trained_first={(s["area"],s["sources"][0]["name"]) for i,s in enumerate(dataset.samples) if i in trained_indices}
    references={}
    for i,sample in enumerate(dataset.samples):
        for source_index,record in enumerate(sample["sources"]):
            key=(sample["area"],record["name"])
            item=references.setdefault(key,dict(area=sample["area"],record=record,references=[]))
            item["references"].append(dict(sample_id=sample["sample_id"],source_index=source_index))
    model=SingleViewBEV(**contract["model"]).cpu().eval()
    model.load_state_dict(checkpoint["model"],strict=True)
    image_hw=tuple(contract["image_hw"])
    code_root=Path(__file__).resolve().parents[1]
    code_files=("tools/check_bev_source_depth_head.py","bev/baseline.py","bev/dataset.py")
    provenance=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=digest(args.checkpoint),
                    checkpoint_step=checkpoint["step"],manifest=str(args.manifest.resolve()),
                    manifest_sha256=manifest_sha,root=str(root),device="cpu",threads=args.threads,
                    python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                    pillow=PIL.__version__,source_sha256={p:digest(code_root/p) for p in code_files},
                    input_hw=list(image_hw),feature_stride=model.config["feature_stride"],
                    depth_centers=model.depth_centers.tolist(),model_config=model.config,
                    trained_depth_weight=contract["depth_weight"],
                    network_inputs=["source_rgb"],source_frames=len(references),
                    source_references=sum(len(v["references"]) for v in references.values()),
                    first_source_frame_count=len(trained_first),reads_validation_data=False,
                    reads_target_rgb=False,reads_target_depth=False)
    args.output.mkdir(parents=True)
    (args.output/"provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    rows,arrays=[],[]
    started=time.perf_counter()
    with torch.no_grad():
        for k,((area,name),item) in enumerate(references.items()):
            frame=load_frame(root/area,item["record"],load_depth=True,image_hw=None)
            native_hw=frame["depth"].shape
            h,w=image_hw
            rgb=np.asarray(Image.fromarray(frame["rgb"]).resize((w,h),Image.Resampling.BILINEAR))
            tensor=torch.from_numpy(rgb.transpose(2,0,1).copy()).float()[None]/255.
            # Intentionally bypass forward(): no calibration/target view/GT enters the network.
            logits=model.depth_head(model.encoder(tensor))
            if not torch.isfinite(logits).all():raise RuntimeError("Nonfinite logits: "+area+"/"+name)
            probability=logits.softmax(1)
            expected=(probability*model.depth_centers[None,:,None,None]).sum(1)[0].numpy()
            argmax=model.depth_centers[logits.argmax(1)][0].numpy()
            feature_hw=tuple(expected.shape)
            gt,valid=sample_depth_at_centers(frame["depth"],frame["depth_valid"],feature_hw)
            intermediate,intermediate_valid=sample_depth_at_centers(frame["depth"],frame["depth_valid"],image_hw)
            staged,staged_valid=sample_depth_at_centers(intermediate,intermediate_valid,feature_hw)
            both=valid & staged_valid
            error={"expected":expected[valid].astype(float)-gt[valid],
                   "argmax":argmax[valid].astype(float)-gt[valid],
                   "legacy_two_stage_minus_direct_gt":staged[both].astype(float)-gt[both]}
            in_range=valid & (gt>=model.depth_centers[0].item()) & (gt<=model.depth_centers[-1].item())
            row=dict(area=area,name=name,camera_id=item["record"]["camera_id"],references=item["references"],
                     source_group="first_source" if (area,name) in trained_first else "additional_source",
                     native_hw=list(native_hw),feature_hw=list(feature_hw),
                     feature_pixels=int(valid.size),valid_gt_pixels=int(valid.sum()),
                     in_range_gt_pixels=int(in_range.sum()),
                     gt_min=float(gt[valid].min()) if valid.any() else None,
                     gt_max=float(gt[valid].max()) if valid.any() else None,
                     legacy_label_changed_fraction=float((np.abs(error["legacy_two_stage_minus_direct_gt"])>1e-6).mean()) if both.any() else None,
                     **{method:error_metrics(value) for method,value in error.items()})
            arrays.append(error);rows.append(row)
            if (k+1)%16==0 or k+1==len(references):
                print("Source-depth probe",k+1,"/",len(references),area,name,flush=True)
    report=dict(provenance=provenance,elapsed_seconds=time.perf_counter()-started,
                metric_aggregation="Native GT sampled once to feature centres; pixel-pooled within each stratum. "
                                   "All finite positive GT pixels scored, including out-of-depth-range labels. "
                                   "MAE/median/P90 are absolute errors; bias is prediction minus GT.",
                notes=["No training, model edits, validation/test evaluation, or predicted-depth guard.",
                       "First-source frames were source inputs for the existing checkpoint; additional frames "
                       "were not. They are still from the same training areas and may spatially overlap.",
                       "GT validity is not prediction confidence. These source-depth errors do not directly "
                       "establish the precision/recall or RGB quality of a predicted-depth guard.",
                       "Legacy two-stage nearest labels are diagnostic only and do not replace direct GT.",
                       "Depth and thresholds are source camera-Z in the dataset's original units, not independently verified metres."],
                all=aggregate(rows,arrays,list(range(len(rows)))),
                by_source_group=grouped(rows,arrays,lambda r:r["source_group"]),
                by_area=grouped(rows,arrays,lambda r:r["area"]),
                by_camera=grouped(rows,arrays,lambda r:r["camera_id"]),
                by_source_group_area=grouped(rows,arrays,lambda r:r["source_group"]+"/"+r["area"]),
                by_source_group_camera=grouped(rows,arrays,lambda r:r["source_group"]+"/camera"+str(r["camera_id"])),
                samples=rows)
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"all":report["all"],"by_source_group":report["by_source_group"]},indent=2))


if __name__=="__main__":
    main()
