"""Offline source-depth agreement gate for predicted matching heights.

This is an oracle-source-depth diagnostic, not RGB-only inference. It never reads
target RGB, target EXR, or target supervision. The target camera is required.
"""
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from bev.dataset import read_camera,safe_relative
from bev.geometry import project_world,resize_intrinsics
from tools.bev_matching_visibility import (
    gt_source_visibility,_array,_shape,_rays,_target_world_points,
)


def source_depth_gate(dataset,index,height,candidate_valid,tolerance):
    """Gate predicted heights by agreement with at least TWO original source EXRs.

    height and candidate_valid are matching H,W NumPy arrays or Torch tensors.
    candidate_valid must be Boolean. Finite predicted heights, valid forward rays,
    and source projection geometry further restrict it; no target label is read.

    Returned NumPy arrays:
      accepted bool[H,W]: agreement_count >= 2.
      agreement_count/comparable_count/in_bounds_count int64[H,W].
      residual float64[V,H,W]: predicted source camera Z minus source EXR Z;
          unknown/unusable residuals are NaN.
      in_bounds/depth_known/agrees/occluded/front_mismatch bool[V,H,W].
      source_hw/model_source_hw int64[V,2], source_names list[str],
          target_matching_hw int64[2], tolerance float.

    Comparable means in-frame with a finite positive source depth. Source native
    nearest-pixel footprint bounds are intersected with the resized RGB pixel
    centre bounds [-1e-4,W-1+1e-4] x [-1e-4,H-1+1e-4], matching sample_heights.
    Source K is resized from ORIGINAL EXR dimensions using the half-pixel rule.
    With dataset.image_hw=None, model bounds use each native source resolution.
    Missing/invalid depth and projection outside either frame cause abstention.

    Depth agreement is not guaranteed visibility, and EXR depth must be explicitly
    available to run this diagnostic. Source views retain dataset ordering and
    dataset.num_views truncation; this function does not select or deduplicate them.
    """
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError("tolerance must be a finite nonnegative scalar")
    height = _array(height).astype(np.float64)
    candidate_valid = _array(candidate_valid)
    if (height.ndim != 2 or min(height.shape)<1 or height.shape != candidate_valid.shape or
            candidate_valid.dtype != np.bool_):
        raise ValueError("height and Boolean candidate_valid must have matching nonempty H,W shape")
    candidate_valid = candidate_valid & np.isfinite(height)
    sample = dataset.samples[index]
    base = Path(dataset.root)/sample["area"]
    name = safe_relative(sample["target"]["name"])
    target_K,target_T = read_camera(base/"cams"/name.with_suffix(".txt"))
    target_K = resize_intrinsics(target_K,_shape(sample["target_hw"]),height.shape)
    # Tighten the older offline helper's near-horizontal tolerance to the model's.
    target_dz = (target_T[:3,:3] @ _rays(target_K,height.shape))[2].reshape(height.shape)
    candidate_valid &= np.abs(target_dz)>1e-7
    world,target_valid = _target_world_points(height,candidate_valid,target_K,target_T)
    # Despite its historical name, this helper accepts arbitrary supplied heights.
    # It reads only cameras + source EXRs; predicted heights are passed unchanged.
    native = gt_source_visibility(dataset,index,height,target_valid,tolerance=float(tolerance))
    model_hw_setting = getattr(dataset,"image_hw",None)
    if model_hw_setting is not None:
        model_hw_setting = _shape(model_hw_setting)
    model_bounds,model_source_hw = [],[]
    for source_name,native_hw in zip(native["source_names"],native["source_hw"]):
        relative = safe_relative(source_name)
        K,T = read_camera(base/"cams"/relative.with_suffix(".txt"))
        model_hw = tuple(map(int,native_hw)) if model_hw_setting is None else model_hw_setting
        K = resize_intrinsics(K,tuple(map(int,native_hw)),model_hw)
        uv,z,positive = project_world(world,K,T)
        h,w = model_hw
        eps = 1e-4
        inside = (target_valid.ravel() & positive & (z>1e-7) &
                  (uv[0]>=-eps) & (uv[0]<=w-1+eps) &
                  (uv[1]>=-eps) & (uv[1]<=h-1+eps))
        model_bounds.append(inside.reshape(height.shape))
        model_source_hw.append(model_hw)
    in_bounds = native["in_bounds"] & np.stack(model_bounds)
    known = in_bounds & native["depth_known"]
    agrees = known & native["visible"]
    agreement_count = agrees.sum(0,dtype=np.int64)
    return {
        "accepted":agreement_count>=2,
        "agreement_count":agreement_count,
        "comparable_count":known.sum(0,dtype=np.int64),
        "in_bounds_count":in_bounds.sum(0,dtype=np.int64),
        "residual":np.where(known,native["residual"],np.nan),
        "in_bounds":in_bounds,"depth_known":known,"agrees":agrees,
        "occluded":known & native["occluded"],
        "front_mismatch":known & native["front_mismatch"],
        "source_hw":native["source_hw"].copy(),
        "model_source_hw":np.asarray(model_source_hw,dtype=np.int64),
        "source_names":list(native["source_names"]),
        "target_matching_hw":np.asarray(height.shape,dtype=np.int64),
        "tolerance":float(tolerance),
    }
