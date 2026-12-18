"""Use source depth distributions to weight colors at the predicted target surface."""
import torch
from torch import nn
from torch.nn import functional as F

from .multiview import MultiViewHeightWarp, project_heights
from .source_depth_multiscale import MultiScaleSourceDepthNet


def fuse_surface(inputs, height, probabilities, depths):
    grid, valid, z = project_heights(inputs, height[:, None])
    valid, z = valid[:, :, 0], z[:, :, 0]
    b, v, h, w = valid.shape
    # Half-pixel normalized coordinates are shared by the RGB and depth grids.
    def sample(tensor):
        sampled = F.grid_sample(tensor.flatten(0, 1), grid, padding_mode='border',
                                align_corners=False)
        return sampled.reshape(b, v, -1, h, w)

    distribution = sample(probabilities)
    # Smooth across two depth-bin spacings to tolerate uncertain surface predictions.
    sigma = 2 * (depths[1] - depths[0])
    residual = (z.unsqueeze(2) - depths.view(1, 1, -1, 1, 1)) / sigma
    agreement = (distribution * torch.exp(-0.5 * residual.square())).sum(2)
    # Weak evidence across all views smoothly falls back towards equal blending.
    weights = torch.where(valid, 0.05 + 0.95 * agreement, 0.)
    total = weights.sum(1)
    rgb = (weights.unsqueeze(2) * sample(inputs['images'])).sum(1) / total.clamp_min(1e-8)[:, None]
    fill = inputs['images'].mean(dim=(1, 3, 4))[:, :, None, None]
    return torch.where(total[:, None] > 0, rgb, fill)


class SourceDepthFusion(nn.Module):
    def __init__(self, sweep, depth):
        super().__init__()
        self.sweep = sweep
        self.depth = depth

    def forward(self, inputs):
        base = self.sweep(inputs)
        source = self.depth({k: inputs[k] for k in ('images', 'K', 'c2w')})
        rgb = fuse_surface(inputs, base['height'], source['log_probabilities'].exp(),
                           self.depth.depth_values)
        return {**base, 'unweighted_rgb': base['rgb'], 'rgb': rgb}

    @classmethod
    def from_states(cls, sweep_state, depth_state):
        if sweep_state.get('kind') != 'multiview_height' or sweep_state['contract'].get('num_views') != 3:
            raise ValueError('Fusion requires a three-view height checkpoint')
        if depth_state.get('kind') != 'source_depth_multiscale_v1':
            raise ValueError('Expected a multiscale source depth checkpoint')
        if tuple(sweep_state['contract']['image_hw']) != tuple(depth_state['contract']['image_hw']):
            raise ValueError('Fusion checkpoints require matching RGB resolutions')
        sweep = MultiViewHeightWarp(**sweep_state['contract']['model'])
        sweep.load_state_dict(sweep_state['model'])
        depth = MultiScaleSourceDepthNet(**depth_state['model_config'])
        depth.load_state_dict(depth_state['model'])
        return cls(sweep, depth)
