"""Soft, directional occlusion evidence for source-camera plane-sweep matching.

The neighbour's first-surface depth distribution estimates whether a surface
lies in front of the query. Calibration fits a Bernoulli occlusion model;
the entropy-based mixing and conservative visibility floor are project choices.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def prepare_visibility_volume(coarse_prob):
    """Precompute camera-Z CDF and normalized certainty per source pixel.

    Input [B,V,D,Hc,Wc] contains categorical probabilities on uniform
    camera-Z bins. Outputs have D and 1 channels, respectively.
    """
    if coarse_prob.ndim != 5 or coarse_prob.shape[2] < 2:
        raise ValueError('Expected a coarse depth distribution with at least two bins')
    entropy = -(coarse_prob * coarse_prob.clamp_min(1e-12).log()).sum(2, keepdim=True)
    certainty = (1 - entropy / math.log(coarse_prob.shape[2])).clamp(0, 1)
    return coarse_prob.cumsum(2), certainty


def sample_visibility_features(cdf, certainty, depth_values, grid, z):
    """Query one neighbour in camera Z, without depth labels or target images.

    cdf [B,D,Hc,Wc], certainty [B,1,Hc,Wc], grid [B,N,H,W,2] shares
    align_corners=False image coordinates with the fine feature grid.
    Returns [...,2] containing P(depth <= z - one bin), normalized certainty,
    and a separate boolean availability tensor matching z [B,N,H,W].
    """
    if (z.ndim != 4 or grid.shape != (*z.shape, 2) or depth_values.ndim != 1
            or cdf.ndim != 4 or cdf.shape[:2] != (z.shape[0], depth_values.numel())
            or depth_values.numel() < 2 or certainty.shape != cdf[:, :1].shape):
        raise ValueError('Coarse volume, camera-depth bins and query grids must agree')
    batch, queries, h, w = z.shape
    bins = depth_values.numel()
    known = (grid.abs() <= 1).all(-1) & (z >= depth_values[0]) & (z <= depth_values[-1])
    pixel = torch.where(known[..., None], grid, torch.zeros_like(grid))
    index = (z - depth_values[0]) / (depth_values[1] - depth_values[0]) - 1
    zn = torch.where(known, 2 * (index + .5) / bins - 1, torch.zeros_like(z))
    xyz = torch.cat((pixel, zn[..., None]), dim=-1)
    mass = F.grid_sample(cdf[:, None], xyz, padding_mode='border', align_corners=False)[:, 0]
    mass = torch.where(index >= 0, mass, torch.zeros_like(mass))
    conf = F.grid_sample(certainty, pixel.reshape(batch, queries * h, w, 2),
                         padding_mode='border', align_corners=False).reshape_as(z)
    features = torch.stack((mass, conf), dim=-1)
    known = known & torch.isfinite(features).all(-1)
    return torch.where(known[..., None], features.clamp(0, 1), torch.zeros_like(features)), known


class CoarseVisibilityGate(nn.Module):
    """Calibrate occlusion logits; convert them to conservative matching weights."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(-.5))
        self.raw_mass_slope = nn.Parameter(torch.tensor(1.5))
        self.raw_confidence_slope = nn.Parameter(torch.tensor(.5))

    def occlusion_logits(self, features):
        """Binary label 1 means a nearer surface blocks the queried hypothesis."""
        nearer, confidence = features.unbind(dim=-1)
        slope = F.softplus(self.raw_mass_slope) + F.softplus(self.raw_confidence_slope) * confidence
        return self.bias + (2 * nearer - 1) * slope

    def forward(self, features, known):
        # Uniform or out-of-domain evidence leaves this observation unchanged.
        # Even a confident rejection retains a minimum reliability of 0.05.
        blocked = self.occlusion_logits(features).sigmoid()
        return torch.where(known, 1 - .95 * features[..., 1] * blocked, torch.ones_like(blocked))
