"""Score target height candidates with frozen source-camera depth distributions."""
import math

import torch
from torch.nn import functional as F

from .depth_fusion import SourceDepthFusion
from .multiview import candidate_statistics, multiview_render, project_heights


def candidate_depth_evidence(inputs, heights, probabilities, depths):
    grid, valid, z = project_heights(inputs, heights)
    b, views, n, h, w = z.shape
    bins = len(depths)
    # A 5D sample interpolates in source x/y and between adjacent camera-Z bins.
    index = (z - depths[0]) / (depths[1] - depths[0])
    zn = 2 * (index + 0.5) / bins - 1
    available = valid & (z >= depths[0]) & (z <= depths[-1])
    xyz = torch.cat((grid.reshape(b, views, n, h, w, 2),
                     torch.where(available, zn, 0.)[..., None]), dim=-1)
    mass = F.grid_sample(probabilities.reshape(b * views, 1, bins, *probabilities.shape[-2:]),
                         xyz.flatten(0, 1), padding_mode='border', align_corners=False).reshape_as(z)
    # A uniform distribution is neutral. Dividing by all cameras attenuates
    # lone observations; unavailable projections contribute exactly zero.
    evidence = torch.where(available, torch.log1p(mass * bins) - math.log(2), 0.).mean(1)
    return evidence, available.any(1)


class DepthGuidedHeight(SourceDepthFusion):
    strength = 1.

    def __init__(self, sweep, depth):
        super().__init__(sweep, depth)
        self.voxel_gaussian = None

    def source_probabilities(self, inputs):
        source = self.depth({k: inputs[k] for k in ('images', 'K', 'c2w')})
        return source['log_probabilities'].exp()

    def prepare(self, inputs, source_probabilities=None):
        sweep = self.sweep
        if source_probabilities is None:
            source_probabilities = self.source_probabilities(inputs)
        stats = candidate_statistics(inputs, sweep.height_values, sweep.config['match_stride'])
        heights = sweep.height_values[None, :, None, None].expand_as(stats['count'])
        evidence, available = candidate_depth_evidence(inputs, heights, source_probabilities,
                                                       self.depth.depth_values)
        original = sweep.select(stats)[0]
        logits = sweep.select(stats, return_logits=True, single_supported=available)[3]
        return original, logits, evidence, stats['count'].any(1)

    def render(self, inputs, low):
        size = tuple(inputs['target_hw'][0].tolist())
        height = F.interpolate(low[:, None], size, mode='bilinear', align_corners=False)[:, 0]
        return dict(**multiview_render(inputs, height), height=height)

    def corrected(self, inputs, prepared, strength, *, source_prob=None, return_unordered=False):
        original, logits, evidence, supported = prepared
        probs = (logits + strength * evidence).softmax(dim=1)
        low = (probs * self.sweep.height_values[None, :, None, None]).sum(1)
        surface = self.render(inputs, torch.where(supported, low, original))
        if self.voxel_gaussian is not None:
            if source_prob is None:
                source_prob = self.source_probabilities(inputs)
            splat = self.voxel_gaussian(inputs, surface['height'], source_prob, self.depth.depth_values,
                                        surface['rgb'], support=surface['in_bounds'],
                                        return_unordered=return_unordered)
            surface.update(guided_base=surface['rgb'], rgb=splat['rgb'], gaussian_alpha=splat['alpha'],
                           voxel_count=splat['voxel_count'])
            if return_unordered:
                surface['unordered_rgb'] = splat['unordered_rgb']
        return surface

    def forward(self, inputs):
        source_prob = self.source_probabilities(inputs)
        return self.corrected(inputs, self.prepare(inputs, source_prob), self.strength, source_prob=source_prob)
