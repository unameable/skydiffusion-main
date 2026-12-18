"""Frozen-height RGB projection controls. EXRs are used only for offline evaluation."""
import math

import torch
from torch.nn import functional as F

from bev.height import target_world_height
from bev.multiview import multiview_render, sample_heights
from tools.bev_matching_visibility import gt_source_visibility, load_matching_truth


def _projection(inputs, height, height_valid):
    # Use the production samplers and RGB fallback. Invalid EXR heights are excluded
    # everywhere by the returned masks, including when their placeholder projects in frame.
    views, valid = sample_heights(inputs, height[:, None])
    mean = multiview_render(inputs, height)
    return {
        'height': height, 'height_valid': height_valid,
        'views': views[:, :, 0], 'view_valid': valid[:, :, 0] & height_valid[:, None],
        'mean': mean['rgb'], 'mean_valid': mean['in_bounds'] & height_valid,
    }


def _coarse_height(dataset, index, valid, stride):
    h, w = valid.shape[-2:]
    lh, lw = h // stride, w // stride
    if min(lh, lw) < 1:
        raise ValueError('The coarse target grid is empty')
    # Sample each low-resolution target ray directly from the original target EXR.
    low_height, low_valid, _ = load_matching_truth(dataset, index, (lh, lw))
    low_height = low_height[None].to(valid.device)
    low_valid = low_valid[None].to(valid.device)
    height = F.interpolate(low_height[:, None], (h, w), mode='bilinear', align_corners=False)[:, 0]
    # A valid upsampled height needs valid values at every contributing coarse neighbour.
    missing = F.interpolate((~low_valid)[:, None].float(), (h, w),
                            mode='bilinear', align_corners=False)[:, 0]
    return height, valid & (missing == 0)


def _source_depth_visibility(dataset, index, gt, tolerance):
    native = gt_source_visibility(dataset, index, gt['height'][0], gt['height_valid'][0], tolerance)
    device = gt['views'].device
    # EXR consistency uses native source pixels. RGB requires the stricter
    # support mask from the production bilinear sampler.
    known = gt['view_valid'] & torch.as_tensor(native['depth_known'], device=device)[None]
    delta = torch.as_tensor(native['residual'], device=device)[None]
    visible = known & torch.as_tensor(native['visible'], device=device)[None]
    occluded = known & torch.as_tensor(native['occluded'], device=device)[None]
    count = visible.sum(1)
    mean = (gt['views'] * visible[:, :, None]).sum(1) / count.clamp_min(1)[:, None]
    # For display only, keep the ordinary renderer wherever the depth test admits no view.
    # visible_valid excludes that fallback from all paired visibility scores.
    return {
        'known': known, 'visible': visible, 'occluded': occluded,
        'z_delta': torch.where(known, delta, float('nan')),
        'visible_mean': torch.where(count[:, None] > 0, mean, gt['mean']),
        'visible_valid': count > 0,
    }


@torch.no_grad()
def roof_projection_controls(inputs, labels, predicted_height, *, dataset, index, stride=2, tolerance=2.):
    """Compare predicted / native EXR / coarse EXR heights with production RGB sampling.

    The visibility control uses the project's primary tolerance of 2 camera-Z units
    (tools/check_bev_source_depth.py). Positive z_delta above this tolerance means a
    labelled source surface was closer than the target point. Negative outliers are
    inconsistent, not classified as occluded. EXR visibility is a diagnostic proxy.
    """
    if stride < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Expected positive stride and finite positive tolerance')
    depth = labels['target_depth']
    if depth.ndim != 3 or depth.size(0) != 1 or depth.shape != predicted_height.shape:
        raise ValueError('Expected one full-resolution predicted target world height in 1,H,W')
    raw_height = target_world_height(inputs, depth)
    target_valid = labels['target_depth_valid'] & (depth > 0) & torch.isfinite(raw_height)
    gt_height = torch.where(target_valid, raw_height, 0.)
    coarse_height, coarse_valid = _coarse_height(dataset, index, target_valid, stride)
    pred_valid = torch.isfinite(predicted_height)
    pred = _projection(inputs, torch.where(pred_valid, predicted_height, 0.), pred_valid)
    gt = _projection(inputs, gt_height, target_valid)
    gt_coarse = _projection(inputs, coarse_height, coarse_valid)
    gt.update(_source_depth_visibility(dataset, index, gt, tolerance))
    common = pred['mean_valid'] & gt['mean_valid'] & gt_coarse['mean_valid']
    return {'pred': pred, 'gt': gt, 'gt_coarse': gt_coarse, 'common': common,
            'common_visible': common & gt['visible_valid']}
