"""Offline GT-depth visibility diagnostics for a target matching grid.

These functions read target/source ground truth. They are never inference inputs.
Depths mean camera Z; world heights retain the dataset's coordinate units.
"""
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import torch

from bev.dataset import load_frame, read_camera, safe_relative
from bev.geometry import project_world, resize_intrinsics


def _array(value):
    return value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value)


def _shape(hw):
    if len(hw) != 2 or any(int(d) != d or d <= 0 for d in hw):
        raise ValueError("Require positive integer (height, width)")
    return tuple(map(int,hw))


def _rays(K, hw):
    h,w = hw
    y,x = np.mgrid[:h,:w]
    return np.linalg.solve(K,np.stack([x,y,np.ones_like(x)]).reshape(3,-1))


def load_matching_truth(dataset,index,hw):
    """Return (world_height Tensor[H,W], valid BoolTensor[H,W], RGB uint8[H,W,3]).

    Returned tensors are CPU float32/bool. Original target depth is sampled at
    nearest pixel centres directly into hw, independently of dataset.image_hw.
    Ties choose the positive-index neighbour. Intrinsics use the complete
    half-pixel resize transform from the manifest's ORIGINAL target_hw.
    Invalid height entries are zero and must be ignored using valid.
    """
    hw = _shape(hw)
    sample = dataset.samples[index]
    original_hw = _shape(sample["target_hw"])
    base = Path(dataset.root)/sample["area"]
    frame = load_frame(base,sample["target"],load_depth=True,image_hw=None)
    if frame["rgb"].shape[:2] != original_hw or frame["depth"].shape != original_hw:
        raise ValueError("Original target dimensions disagree with manifest")
    h,w = hw
    yy = np.minimum(((np.arange(h)+.5)*original_hw[0]/h).astype(int),original_hw[0]-1)
    xx = np.minimum(((np.arange(w)+.5)*original_hw[1]/w).astype(int),original_hw[1]-1)
    depth = frame["depth"][yy[:,None],xx[None,:]].astype(np.float64)
    valid = np.isfinite(depth) & (depth > 0)
    # load_frame already zeroes invalid EXR samples; preserve its validity mask.
    if "depth_valid" in frame:
        valid &= frame["depth_valid"][yy[:,None],xx[None,:]]
    K = resize_intrinsics(frame["K"],original_hw,hw)
    directions = frame["c2w"][:3,:3] @ _rays(K,hw)
    height = (frame["c2w"][2,3]+directions[2].reshape(hw)*depth)
    valid &= np.isfinite(height)
    height = np.where(valid,height,0).astype(np.float32)
    rgb = np.asarray(Image.fromarray(frame["rgb"]).resize((w,h),Image.Resampling.BILINEAR))
    return torch.from_numpy(height),torch.from_numpy(valid.copy()),rgb


def _read_source_depth(path):
    """Read one native EXR without loading or resizing the source RGB."""
    import cv2
    depth = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise ValueError("Unreadable/non-scalar source EXR: "+str(path))
    return depth


def _target_world_points(gt,valid,K,c2w):
    """Invert known world heights along target rays; reject ambiguous/behind rays."""
    hw = gt.shape
    directions = c2w[:3,:3] @ _rays(K,hw)
    dz = directions[2]
    known = valid.ravel() & np.isfinite(gt.ravel()) & np.isfinite(directions).all(0) & (np.abs(dz)>1e-8)
    t = np.zeros(dz.shape,np.float64)
    t[known] = (gt.ravel()[known]-c2w[2,3])/dz[known]
    known &= np.isfinite(t) & (t > 0)
    world = c2w[:3,3,None]+directions*t
    known &= np.isfinite(world).all(0)
    return world,known.reshape(hw)


def _classify_source(world,target_valid,depth,K,c2w,tolerance):
    """Classify matching pixels against a native source camera-Z depth map."""
    hw = target_valid.shape
    h,w = depth.shape
    uv,z,positive = project_world(world,K,c2w)
    in_bounds = (target_valid.ravel() & positive &
                 (uv[0]>=-.5) & (uv[0]<w-.5) & (uv[1]>=-.5) & (uv[1]<h-.5))
    depth_known = np.zeros(in_bounds.shape,bool)
    residual = np.full(in_bounds.shape,np.nan,np.float64)
    locations = np.flatnonzero(in_bounds)
    # No indexing occurs until the finite/in-frame check succeeds.
    pixels = np.floor(uv[:,locations]+.5).astype(np.int64)
    sampled = depth[pixels[1],pixels[0]].astype(np.float64)
    finite_positive = np.isfinite(sampled) & (sampled>0)
    locations = locations[finite_positive]
    depth_known[locations] = True
    residual[locations] = z[locations]-sampled[finite_positive]
    return {key:value.reshape(hw) for key,value in {
        "in_bounds":in_bounds, "depth_known":depth_known,
        "visible":depth_known & (np.abs(residual)<=tolerance),
        "occluded":depth_known & (residual>tolerance),
        "front_mismatch":depth_known & (residual < -tolerance),
        "residual":residual,
    }.items()}


def gt_source_visibility(dataset,index,gt,valid,tolerance=1.0):
    """Compare target GT world points against each original source EXR.

    gt/valid: CPU or GPU tensors, or NumPy arrays of matching shape H,W.
    Output Boolean NumPy arrays in_bounds/depth_known/visible/occluded/
    front_mismatch have shape V,H,W. residual is float64[V,H,W], source-camera
    Z minus measured source Z, with NaN for unknown pixels. source_hw is an
    int64[V,2] array of ORIGINAL source EXR sizes; source_names follows the
    dataset's source order (and dataset.num_views when set).

    Nearest-source sampling accepts the pixel footprint [-.5,W-.5) x [-.5,H-.5).
    This is deliberately not the model's stricter bilinear centre bounds.
    visible means depth agreement within tolerance, not a guaranteed semantic
    visibility label. Quantization, depth noise, and thin boundaries can disagree.
    Invalid target rays and unknown source depths are not classified as occluded.
    """
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError("Tolerance must be finite and nonnegative")
    gt = _array(gt).astype(np.float64)
    valid = _array(valid).astype(bool)
    if gt.ndim != 2 or gt.shape != valid.shape or min(gt.shape)<1:
        raise ValueError("GT and validity must be matching nonempty H,W arrays")
    sample = dataset.samples[index]
    base = Path(dataset.root)/sample["area"]
    target_name = safe_relative(sample["target"]["name"])
    target_K,target_T = read_camera(base/"cams"/target_name.with_suffix(".txt"))
    target_K = resize_intrinsics(target_K,_shape(sample["target_hw"]),gt.shape)
    world,target_known = _target_world_points(gt,valid,target_K,target_T)
    sources = sample["sources"]
    num_views = getattr(dataset,"num_views",None)
    if num_views is not None:
        if num_views<1 or num_views>len(sources):
            raise ValueError("Invalid source-view count")
        sources = sources[:num_views]
    if not sources:
        raise ValueError("No source views")
    classified,source_hw,names = [],[],[]
    for source in sources:
        relative = safe_relative(source["name"])
        source_K,source_T = read_camera(base/"cams"/relative.with_suffix(".txt"))
        depth = _read_source_depth(base/"depths"/relative.with_suffix(".exr"))
        classified.append(_classify_source(world,target_known,depth,source_K,source_T,tolerance))
        source_hw.append(depth.shape)
        names.append(source["name"])
    result = {key:np.stack([entry[key] for entry in classified]) for key in classified[0]}
    result.update(source_hw=np.asarray(source_hw,dtype=np.int64),source_names=names,
                  target_matching_hw=np.asarray(gt.shape,dtype=np.int64),tolerance=float(tolerance))
    return result
