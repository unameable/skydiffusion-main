"""Prediction-only control for the depth evidence used to score target world heights."""
import torch
from torch.nn import functional as F

from bev.multiview import project_heights


def suppress_occluded_votes(inputs, heights, source_prob, source_bins, view_evidence, available):
    """Return mean evidence over all cameras and the B,V,D,H,W mask of reduced penalties.

    source_prob is the source-camera-Z posterior normalized along its K-bin axis.
    Interpolate its inclusive CDF at projected camera Z minus one source-bin spacing.
    This control operates on unscaled, individual view scores before the guided strength.
    """
    grid, in_frame, z = project_heights(inputs, heights)
    if view_evidence.shape != z.shape or available.shape != z.shape:
        raise ValueError('Expected one score and availability flag per projected camera/height')
    batch, views, candidates, h, w = z.shape
    bins = source_bins.numel()
    if bins < 2 or source_bins.shape != (bins,) or source_prob.shape[:3] != (batch, views, bins):
        raise ValueError('Expected B,V,K,Hs,Ws camera-depth probabilities and K bin centres')
    usable = available & in_frame & (z >= source_bins[0]) & (z <= source_bins[-1])
    index = (z - source_bins[0]) / (source_bins[1] - source_bins[0]) - 1.
    # Border padding is appropriate in image XY. Below the smallest depth bin,
    # there is no nearer posterior mass, so explicitly override the Z border value.
    zn = 2 * (index + .5) / bins - 1.
    xyz = torch.cat((grid.reshape(batch, views, candidates, h, w, 2),
                     torch.where(usable, zn, 0.)[..., None]), dim=-1)
    cdf = source_prob.cumsum(dim=2).flatten(0, 1)[:, None]
    sampled = F.grid_sample(cdf, xyz.flatten(0, 1), mode='bilinear',
                            padding_mode='border', align_corners=False).reshape_as(z)
    front = torch.where(usable & (index >= 0), sampled.clamp(0., 1.), 0.)
    scores = torch.where(usable, view_evidence, 0.)
    # A negative vote cannot itself satisfy the positive-support test.
    corroborated = (scores > 0).any(dim=1, keepdim=True)
    attenuated = usable & (scores < 0) & (front >= .8) & corroborated
    scores = torch.where(attenuated, scores * (1. - front), scores)
    return scores.mean(dim=1), attenuated
