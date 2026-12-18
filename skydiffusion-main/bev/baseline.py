"""Shared lift/splat + target-camera RGB baseline for one or three source views.

No GT depth or target pixels enter forward(). This is a height-layered LSS-style
prototype, not a reproduction of the original LSS architecture. Calibration and
the configured world-space volume are assumed known; units match the dataset.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def scaled_intrinsics(K, old_hw, new_hw):
    sy, sx = new_hw[0] / old_hw[0], new_hw[1] / old_hw[1]
    A = K.new_tensor([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return A @ K


def pixel_rays(K, h, w):
    y, x = torch.meshgrid(torch.arange(h, device=K.device, dtype=K.dtype),
                          torch.arange(w, device=K.device, dtype=K.dtype), indexing='ij')
    pixels = torch.stack([x, y, torch.ones_like(x)]).reshape(1, 3, -1).expand(K.shape[0], -1, -1)
    return torch.linalg.solve(K, pixels)


def trilinear_splat(features, probabilities, world, lower, size, shape):
    """Weighted normalized voxel splat, differentiable in features/probabilities.

    world: B,D,N,3; features: B,C,N; probabilities: B,D,N.
    Returns B,C,Z,Y,X and B,1,Z,Y,X support mass.
    """
    b, c, n = features.shape
    nz, ny, nx = shape
    dims = world.new_tensor([nx, ny, nz])
    coordinate = (world - lower[:, None, None]) / size * dims - .5
    floor = torch.floor(coordinate).long()
    fraction = coordinate - floor.to(coordinate.dtype)
    values = (features[:, :, None, :] * probabilities[:, None]).reshape(b, c, -1)
    weights = probabilities.reshape(b, 1, -1)
    volume = features.new_zeros(b, c, nx * ny * nz)
    mass = features.new_zeros(b, 1, nx * ny * nz)
    for dz in [0, 1]:
        for dy in [0, 1]:
            for dx in [0, 1]:
                shift = floor.new_tensor([dx, dy, dz])
                index = floor + shift
                valid = (index >= 0).all(-1) & (index < dims).all(-1)
                coeff = torch.where(shift.bool(), fraction, 1 - fraction).prod(-1) * valid
                linear = (index[..., 2] * nx * ny + index[..., 1] * nx + index[..., 0]).clamp(0, nx * ny * nz - 1).reshape(b, 1, -1)
                coeff = coeff.reshape(b, 1, -1)
                volume.scatter_add_(2, linear.expand(-1, c, -1), values * coeff)
                mass.scatter_add_(2, linear, weights * coeff)
    volume = volume / mass.clamp_min(1e-4)
    return volume.reshape(b, c, nz, ny, nx), mass.reshape(b, 1, nz, ny, nx)


class SingleViewBEV(nn.Module):
    def __init__(self, depth_min=120., depth_max=420., depth_bins=48,
                 z_min=700., z_max=930., height_layers=24, xy_extent=128., grid_size=96,
                 feature_channels=16, feature_stride=4, num_views=1, curve_rise=None, curve_plane_z=750.):
        super().__init__()
        if feature_stride not in (2, 4):
            raise ValueError('feature_stride must be 2 or 4')
        if num_views not in (1, 3):
            raise ValueError('num_views must be 1 or 3')
        if not (0 < depth_min < depth_max and z_min < z_max and depth_bins > 1 and height_layers > 1 and xy_extent > 0 and grid_size > 1):
            raise ValueError('Invalid geometric bounds')
        self.config = dict(depth_min=depth_min, depth_max=depth_max, depth_bins=depth_bins,
                           z_min=z_min, z_max=z_max, height_layers=height_layers,
                           xy_extent=xy_extent, grid_size=grid_size, feature_channels=feature_channels,
                           feature_stride=feature_stride)
        self.num_views = num_views
        self.surface_projector = None
        if num_views != 1:
            self.config['num_views'] = num_views
        if curve_rise is not None:
            if not (math.isfinite(curve_rise) and curve_rise >= 0
                    and z_min <= curve_plane_z <= curve_plane_z + curve_rise <= z_max):
                raise ValueError('Curve surface must have finite nonnegative rise within the height bounds')
            self.config.update(curve_rise=curve_rise, curve_plane_z=curve_plane_z)
        self.register_buffer('depth_centers', torch.linspace(depth_min, depth_max, depth_bins))
        self.register_buffer('height_centers', z_min + (torch.arange(height_layers) + .5) * (z_max - z_min) / height_layers)
        self.encoder = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
                                     nn.AvgPool2d(2), nn.Conv2d(24, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                                     nn.AvgPool2d(2) if feature_stride == 4 else nn.Identity(),
                                     nn.Conv2d(32, 32, 3, padding=1), nn.SiLU())
        self.features = nn.Conv2d(32, feature_channels, 1)
        self.depth_head = nn.Conv2d(32, depth_bins, 1)
        c = feature_channels + 3
        self.height_score = nn.Conv3d(c + 1, 1, 1)
        self.decoder = nn.Sequential(nn.Conv2d(c + 1, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                                     nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 3, 1))

    def forward(self, inputs):
        images = inputs['images']
        b, views, _, h, w = images.shape
        if views != self.num_views:
            raise ValueError(f'Expected {self.num_views} source views, received {views}')
        if inputs['K'].shape != (b, views, 3, 3) or inputs['c2w'].shape != (b, views, 4, 4):
            raise ValueError('Source cameras must match the source images')
        source = images.flatten(0, 1)
        stride = self.config['feature_stride']
        if h % stride or w % stride:
            raise ValueError('Input dimensions must be divisible by feature_stride')
        if not torch.all(inputs['target_hw'] == inputs['target_hw'][0]):
            raise ValueError('Batch target sizes must match')
        target_h, target_w = [int(v) for v in inputs['target_hw'][0].tolist()]
        if target_h % stride or target_w % stride:
            raise ValueError('Target dimensions must be divisible by feature_stride')
        encoded = self.encoder(source)
        hf, wf = encoded.shape[-2:]
        logits = self.depth_head(encoded)
        probs = logits.softmax(1)
        appearance = F.interpolate(source, (hf, wf), mode='bilinear', align_corners=False)
        features = torch.cat([self.features(encoded), appearance], 1).flatten(2)
        K = scaled_intrinsics(inputs['K'].flatten(0, 1), (h, w), (hf, wf))
        rays = pixel_rays(K, hf, wf)
        T = inputs['c2w'].flatten(0, 1)
        xyz = rays[:, None] * self.depth_centers[None, :, None, None]
        world = torch.einsum('bij,bdjn->bdin', T[:, :3, :3], xyz) + T[:, None, :3, 3, None]
        world = world.permute(0, 1, 3, 2)
        cfg = self.config
        target_T = inputs['target_c2w']
        lower = torch.cat([target_T[:, :2, 3] - cfg['xy_extent'] / 2,
                           source.new_full((b, 1), cfg['z_min'])], 1)
        size = source.new_tensor([cfg['xy_extent'], cfg['xy_extent'], cfg['z_max'] - cfg['z_min']])
        splat_probs = probs.flatten(2)
        if views > 1:
            # Combine source pixels on the point axis; each depth and feature stays
            # paired with its own calibrated world point. Normalize only after splatting.
            n = hf * wf
            features = features.reshape(b, views, -1, n).transpose(1, 2).flatten(2)
            splat_probs = splat_probs.reshape(b, views, -1, n).transpose(1, 2).flatten(2)
            world = world.reshape(b, views, -1, n, 3).transpose(1, 2).flatten(2, 3)
        volume, mass = trilinear_splat(features, splat_probs, world, lower, size,
                                       (cfg['height_layers'], cfg['grid_size'], cfg['grid_size']))
        # Read the retained height volume along TARGET camera rays, not a resize of BEV XY.
        th, tw = target_h // stride, target_w // stride
        tK = scaled_intrinsics(inputs['target_K'], (target_h, target_w), (th, tw))
        directions = target_T[:, :3, :3] @ pixel_rays(tK, th, tw)
        direction_z = directions[:, 2]
        safe_z = torch.where(direction_z.abs() > 1e-6, direction_z, direction_z.new_full(direction_z.shape, 1e-6))
        distance = (self.height_centers[None, :, None] - target_T[:, 2, 3, None, None]) / safe_z[:, None]
        points = target_T[:, None, :3, 3, None] + distance[:, :, None] * directions[:, None]
        normalized = 2 * (points.permute(0, 1, 3, 2) - lower[:, None, None]) / size - 1
        valid_ray = (distance > 0) & (direction_z[:, None].abs() > 1e-6)
        normalized = torch.where(valid_ray[..., None], normalized, normalized.new_full(normalized.shape, 2))
        grid = normalized.reshape(b, cfg['height_layers'], th, tw, 3)
        sampled = F.grid_sample(volume, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        sampled_mass = F.grid_sample(mass, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        score = self.height_score(torch.cat([sampled, torch.log1p(sampled_mass)], 1))
        weights = (score + torch.log(sampled_mass.clamp_min(1e-8))).softmax(2)
        target_features = (weights * sampled).sum(2)
        target_mass = sampled_mass.sum(2)
        low_rgb = self.decoder(torch.cat([target_features, torch.log1p(target_mass)], 1))
        rgb = F.interpolate(low_rgb, (target_h, target_w), mode='bilinear', align_corners=False).sigmoid()
        if self.surface_projector is not None:
            projected, valid = self.surface_projector(inputs)
            rgb = torch.where(valid[:, None], (rgb + projected) * .5, rgb)
        elif 'curve_rise' in cfg:
            from .height import inverse_warp, radial_surface
            from .multiview import multiview_render
            surface = radial_surface(inputs, (target_h, target_w), cfg['curve_plane_z'], cfg['curve_rise'])
            # Preserve the original single-source sampler for the curve-trained checkpoint.
            warped = inverse_warp(inputs, surface) if views == 1 else multiview_render(inputs, surface)
            rgb = torch.where(warped['in_bounds'][:, None], (rgb + warped['rgb']) * .5, rgb)
        expected_depth = (probs * self.depth_centers[None, :, None, None]).sum(1)
        if views > 1:
            logits = logits.reshape(b, views, -1, hf, wf)
            expected_depth = expected_depth.reshape(b, views, hf, wf)
        return {'rgb': rgb, 'depth_logits': logits, 'expected_depth': expected_depth,
                'target_support': target_mass, 'voxel_mass_sum': mass.sum()}


def reconstruction_loss(result, supervision, centers, depth_weight=.1):
    target = supervision['target_rgb']
    rgb_loss = F.l1_loss(result['rgb'], target)
    depth = supervision['source_depth']
    valid = supervision['source_depth_valid']
    logits = result['depth_logits']
    if logits.ndim == 5:
        if logits.shape[:2] != depth.shape[:2] or depth.shape != valid.shape:
            raise ValueError('Depth supervision must match the batch and source views')
        logits, depth, valid = logits.flatten(0, 1), depth.flatten(0, 1), valid.flatten(0, 1)
    else:
        depth, valid = depth[:, 0], valid[:, 0]
    oh, ow = logits.shape[-2:]
    ih, iw = depth.shape[-2:]
    # Match the feature-grid pixel-centre geometry, without blending depths.
    yy = ((torch.arange(oh, device=depth.device) + .5) * ih / oh).long().clamp_max(ih - 1)
    xx = ((torch.arange(ow, device=depth.device) + .5) * iw / ow).long().clamp_max(iw - 1)
    depth, valid = depth[:, yy[:, None], xx[None]], valid[:, yy[:, None], xx[None]]
    in_range = valid & (depth >= centers[0]) & (depth <= centers[-1])
    indices = ((depth - centers[0]) / (centers[-1] - centers[0]) * (len(centers) - 1)).round().long().clamp(0, len(centers) - 1)
    loss_map = F.cross_entropy(logits, indices, reduction='none')
    depth_loss = loss_map[in_range].mean() if in_range.any() else logits.sum() * 0
    fraction = in_range.float().sum() / valid.float().sum().clamp_min(1)
    return rgb_loss + depth_weight * depth_loss, {'rgb_l1': rgb_loss, 'depth_ce': depth_loss, 'depth_in_range': fraction}
