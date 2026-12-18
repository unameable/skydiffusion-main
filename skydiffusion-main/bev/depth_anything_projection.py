"""Project each oblique RGB to the target using aligned monocular source-camera Z."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baseline import pixel_rays
from .geometry import warp_rgb


def align_camera_z(relative, plane_inverse, depth_min, depth_max):
    """Fit affine inverse depth to in-range intersections with the reference plane."""
    valid = ((plane_inverse >= 1 / depth_max) & (plane_inverse <= 1 / depth_min)
             & torch.isfinite(relative))
    empty = torch.zeros_like(relative)
    if valid.sum() < 3:
        return empty
    x, y = relative[valid], plane_inverse[valid]
    dx = x - x.mean()
    variance = dx.square().sum()
    covariance = (dx * (y - y.mean())).sum()
    if variance <= 1e-12 or covariance <= 0:
        return empty
    inverse = y.mean() + (covariance / variance) * (relative - x.mean())
    usable = (inverse >= 1 / depth_max) & (inverse <= 1 / depth_min)
    return torch.where(usable, inverse.reciprocal(), empty)


class DepthAnythingProjection(nn.Module):
    def __init__(self, directory, config):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
        self.net = AutoModelForDepthEstimation.from_pretrained(directory, local_files_only=True)
        self.plane_z = config['curve_plane_z']
        self.depth_min = config['depth_min']
        self.depth_max = config['depth_max']

    @torch.inference_mode()
    def forward(self, inputs):
        images = inputs['images'][:, 0]
        b, _, h, w = images.shape
        cameras, poses = inputs['K'][:, 0], inputs['c2w'][:, 0]
        directions = poses[:, :3, :3] @ pixel_rays(cameras, h, w)
        plane_inverse = directions[:, 2] / (self.plane_z - poses[:, 2, 3, None])
        colors, masks = [], []
        for i in range(b):
            rgb = images[i].permute(1, 2, 0).contiguous().cpu().numpy()
            pixels = self.processor(images=(rgb * 255).round().astype(np.uint8),
                                    return_tensors='pt').pixel_values.to(images.device)
            rel = self.net(pixel_values=pixels).predicted_depth
            rel = F.interpolate(rel[:, None], (h, w), mode='bilinear', align_corners=False)[0, 0]
            depth = align_camera_z(rel, plane_inverse[i].reshape(h, w), self.depth_min, self.depth_max)
            color, zbuffer = warp_rgb(rgb, depth.cpu().numpy(), cameras[i].cpu().numpy(),
                                      poses[i].cpu().numpy(), inputs['target_K'][i].cpu().numpy(),
                                      inputs['target_c2w'][i].cpu().numpy(), inputs['target_hw'][i].tolist())
            colors.append(torch.from_numpy(color).permute(2, 0, 1))
            masks.append(torch.from_numpy(np.isfinite(zbuffer)))
        return torch.stack(colors).to(images), torch.stack(masks).to(images.device)


def install_dav2_projection(single, directory):
    if single.num_views != 1 or 'curve_rise' not in single.config:
        raise ValueError('Expected a single-source branch with curve projection enabled')
    projector = DepthAnythingProjection(directory, single.config)
    single.surface_projector = projector.to(single.depth_centers.device).requires_grad_(False).eval()
