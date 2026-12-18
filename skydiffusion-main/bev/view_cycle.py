"""Training-time RGB view cycle on surfaces shared by the source and nadir cameras."""
import math

import torch
from torch.nn import functional as F

from .baseline import pixel_rays


@torch.no_grad()
def build_cycle_grid(inputs, supervision, depth_tolerance=2.0):
    """Map source pixels to target samples using observed camera-Z depths.

    The grid is B,V,Hs,Ws,2 in align_corners=False coordinates. A source
    pixel is supervised only if every contributing target bilinear tap has
    measured depth within depth_tolerance of the reprojected target-camera Z.
    Ground-truth depths are used only to prepare the training correspondences.
    """
    if not math.isfinite(depth_tolerance) or depth_tolerance < 0:
        raise ValueError('Depth tolerance must be finite and nonnegative')
    images = inputs['images']
    b, v, _, hs, ws = images.shape
    src_depth = supervision['source_depth']
    dst_depth = supervision['target_depth']
    src_valid = supervision['source_depth_valid']
    dst_valid = supervision['target_depth_valid']
    if (src_depth.shape != (b, v, hs, ws) or dst_depth.ndim != 3 or
            dst_depth.shape[0] != b or src_valid.shape != src_depth.shape or
            dst_valid.shape != dst_depth.shape):
        raise ValueError('Cycle depth and validity maps must match the RGB camera grids')
    ht, wt = dst_depth.shape[-2:]
    if 'target_hw' in inputs and not (inputs['target_hw'] == inputs['target_hw'].new_tensor([ht, wt])).all():
        raise ValueError('Target depth dimensions do not match target intrinsics')

    # Relative translation avoids adding each pixel to a large world coordinate.
    src_pose = inputs['c2w'].double()
    dst_pose = inputs['target_c2w'].double()
    rays = pixel_rays(inputs['K'].double().reshape(b*v, 3, 3), hs, ws).reshape(b, v, 3, -1)
    src_xyz = rays * src_depth.reshape(b, v, 1, -1)
    rotation = src_pose[:, :, :3, :3]
    translation = src_pose[:, :, :3, 3] - dst_pose[:, None, :3, 3]
    dst_xyz = torch.linalg.solve(dst_pose[:, None, :3, :3], rotation @ src_xyz + translation[..., None])
    z = dst_xyz[:, :, 2]
    homogeneous = inputs['target_K'].double()[:, None] @ dst_xyz
    denom = torch.where(z > 0, z, 1.)
    x, y = homogeneous[:, :, 0] / denom, homogeneous[:, :, 1] / denom
    # Snap numerical noise on integral pixel centres before finding the footprint.
    x = torch.where((x - x.round()).abs() < 1e-8, x.round(), x)
    y = torch.where((y - y.round()).abs() < 1e-8, y.round(), y)
    valid = (src_valid.bool() & torch.isfinite(src_depth) & (src_depth > 0)).flatten(2)
    valid &= torch.isfinite(z) & (z > 0) & (x >= 0) & (x <= wt-1) & (y >= 0) & (y <= ht-1)
    x = torch.where(valid, x, 0.)
    y = torch.where(valid, y, 0.)
    target_z = dst_depth.flatten(1)
    measured = (dst_valid.bool() & torch.isfinite(dst_depth) & (dst_depth > 0)).flatten(1)
    for iy in (y.floor().long(), y.ceil().long()):
        for ix in (x.floor().long(), x.ceil().long()):
            index = (iy * wt + ix).reshape(b, -1)
            depth_at_tap = target_z.gather(1, index).reshape_as(z)
            valid &= measured.gather(1, index).reshape_as(z) & ((depth_at_tap - z).abs() <= depth_tolerance)

    grid = torch.stack((2 * (x + .5) / wt - 1, 2 * (y + .5) / ht - 1), dim=-1)
    # Unobserved RGB is zero for visualization; the mask excludes it from supervision.
    grid = torch.where(valid[..., None], grid, 3.).to(dtype=images.dtype)
    return grid.reshape(b, v, hs, ws, 2), valid.reshape(b, v, hs, ws)


def render_source_views(target_rgb, grid):
    """Sample one predicted nadir image into each source view, with gradients to RGB."""
    b, v, hs, ws, _ = grid.shape
    if target_rgb.ndim != 4 or target_rgb.shape[:2] != (b, 3):
        raise ValueError('Expected B,3,Ht,Wt target RGB aligned with the cycle grid')
    grid = grid.to(target_rgb).reshape(b, v * hs, ws, 2)
    warped = F.grid_sample(target_rgb, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return warped.reshape(b, 3, v, hs, ws).transpose(1, 2)


def view_cycle_loss(target_rgb, source_rgb, grid, valid):
    """Masked RGB MSE, weighting supported source views and supported samples equally."""
    reconstructed = render_source_views(target_rgb, grid)
    if source_rgb.shape != reconstructed.shape or valid.shape != grid.shape[:-1]:
        raise ValueError('Source RGB and cycle mask dimensions must match the sampling grid')
    valid = valid.to(device=target_rgb.device, dtype=torch.bool)
    error = torch.where(valid[:, :, None], reconstructed - source_rgb.to(target_rgb), 0.)
    count = valid.sum(dim=(-1, -2))
    per_view = error.square().sum(dim=(2, 3, 4)) / (3 * count.clamp_min(1))
    views = (count > 0).sum(dim=1)
    per_sample = per_view.sum(dim=1) / views.clamp_min(1)
    return per_sample.sum() / (views > 0).sum().clamp_min(1)
