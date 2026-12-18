"""Target-ray height correction and single-source RGB inverse warping.

Only calibration and source RGB enter forward; target depths are training labels.
In-bounds support is not an occlusion/visibility test. No RGB decoder or inpainting.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .baseline import pixel_rays


def target_directions(inputs, h, w):
    return (inputs['target_c2w'][:, :3, :3] @
            pixel_rays(inputs['target_K'], h, w)).reshape(-1, 3, h, w)


def target_world_height(inputs, target_depth):
    h, w = target_depth.shape[-2:]
    directions = target_directions(inputs, h, w)
    return inputs['target_c2w'][:, 2, 3, None, None] + directions[:, 2] * target_depth


def inverse_warp(inputs, height):
    """Intersect target rays with per-pixel world Z, project to source, bilinear sample."""
    if inputs['images'].shape[1] != 1:
        raise ValueError('Exactly one source required')
    source = inputs['images'][:, 0]
    b, _, hs, ws = source.shape
    h, w = height.shape[-2:]
    if height.shape[0] != b or not torch.all(inputs['target_hw'] == height.new_tensor([h, w])):
        raise ValueError('Height map must match batch target sizes')
    directions = target_directions(inputs, h, w)
    dz = directions[:, 2]
    safe_dz = torch.where(dz.abs() > 1e-7, dz, torch.ones_like(dz))
    distance = (height - inputs['target_c2w'][:, 2, 3, None, None]) / safe_dz
    world = inputs['target_c2w'][:, :3, 3, None, None] + directions * distance[:, None]
    source_T = inputs['c2w'][:, 0]
    # solve supports the slightly rounded calibration rotation (not perfectly orthogonal).
    camera = torch.linalg.solve(source_T[:, :3, :3],
                                (world-source_T[:, :3, 3, None, None]).flatten(2))
    projected = inputs['K'][:, 0] @ camera
    z = camera[:, 2]
    safe_z = torch.where(z.abs() > 1e-7, z, torch.ones_like(z))
    u, v = projected[:, 0]/safe_z, projected[:, 1]/safe_z
    grid = torch.stack([2*(u+.5)/ws-1, 2*(v+.5)/hs-1], -1).reshape(b, h, w, 2)
    eps = 1e-4
    valid = ((distance > 0) & (dz.abs() > 1e-7) &
             ((z > 1e-7) & (u >= -eps) & (u <= ws-1+eps) &
              (v >= -eps) & (v <= hs-1+eps)).reshape(b, h, w))
    valid = valid & torch.isfinite(grid).all(-1)
    safe_grid = torch.where(torch.isfinite(grid), grid, torch.zeros_like(grid))
    sampled = F.grid_sample(source, safe_grid, align_corners=False,
                            padding_mode='border', mode='bilinear')
    fill = source.mean(dim=(2, 3), keepdim=True)
    rgb = torch.where(valid[:, None], sampled, fill)
    return {'rgb': rgb, 'in_bounds': valid, 'grid': grid}


def radial_surface(inputs, hw, plane_z, rise):
    """World height z0 + rise*r^4 with r normalized to the corner pixel centres."""
    h, w = hw
    image = inputs['images']
    y = torch.arange(h, device=image.device, dtype=image.dtype) - (h - 1) / 2
    x = torch.arange(w, device=image.device, dtype=image.dtype) - (w - 1) / 2
    corner_r2 = max(((h - 1)**2 + (w - 1)**2) / 4, 1.)
    r2 = (y[:, None].square() + x.square()) / corner_r2
    height = plane_z + rise * r2.square()
    return height.expand(image.shape[0], h, w)


class PlaneHeightWarp(nn.Module):
    def __init__(self, plane_z=750., z_min=700., z_max=850., channels=24):
        super().__init__()
        if not (math.isfinite(plane_z) and z_min < plane_z < z_max and channels >= 4 and channels % 4 == 0):
            raise ValueError('Invalid height bounds/channels')
        self.config = dict(plane_z=plane_z,z_min=z_min,z_max=z_max,channels=channels)
        c = channels
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                                 nn.Conv2d(b,b,3,padding=1),nn.SiLU())
        # Plane RGB, support, source sampling coordinates, and target ray slopes.
        self.encoder = block(8,c)
        self.context = nn.Sequential(nn.AvgPool2d(2),block(c,2*c),nn.AvgPool2d(2),block(2*c,2*c))
        self.refine = block(3*c,c)
        self.head = nn.Conv2d(c,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer('base_logit',torch.tensor(math.log((plane_z-z_min)/(z_max-plane_z))))

    def forward(self, inputs):
        sizes = inputs['target_hw']
        if not torch.all(sizes == sizes[0]):
            raise ValueError('Batch target sizes must match')
        h,w = map(int,sizes[0].tolist())
        if min(h,w) < 4:
            raise ValueError('Target size must be at least four')
        source=inputs['images'][:,0]
        plane=source.new_full((source.shape[0],h,w),self.config['plane_z'])
        baseline=inverse_warp(inputs,plane)
        rays=pixel_rays(inputs['target_K'],h,w).reshape(-1,3,h,w)
        features=torch.cat([baseline['rgb'],baseline['in_bounds'][:,None].to(source.dtype),
                            baseline['grid'].permute(0,3,1,2).clamp(-3,3),rays[:,:2]],1)
        encoded=self.encoder(features)
        context=F.interpolate(self.context(encoded),(h,w),mode='bilinear',align_corners=False)
        residual=self.head(self.refine(torch.cat([encoded,context],1)))[:,0]
        cfg=self.config
        height=cfg['z_min']+(cfg['z_max']-cfg['z_min'])*torch.sigmoid(residual+self.base_logit)
        result=inverse_warp(inputs,height)
        return {**result,'height':height,'plane_rgb':baseline['rgb'],
                'plane_in_bounds':baseline['in_bounds']}


def height_loss(result, inputs, supervision, height_weight=.1):
    rgb_l1=F.l1_loss(result['rgb'],supervision['target_rgb'])
    depth=supervision['target_depth']
    gt=target_world_height(inputs,depth)
    valid=supervision['target_depth_valid'] & torch.isfinite(gt)
    # Do not discard out-of-range labels; their irreducible error must stay visible.
    mae=(result['height']-gt).abs()[valid].mean() if valid.any() else result['height'].sum()*0
    scaled=mae/50.
    return rgb_l1+height_weight*scaled,{'rgb_l1':rgb_l1,'height_l1_scaled':scaled,'height_mae':mae}
