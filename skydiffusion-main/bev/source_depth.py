"""Small source-camera plane-sweep network; no target geometry or GT in forward.

This is an MVS-inspired prototype, not a reproduction of MVSNet. Support means
in-bounds sampling, NOT visibility. Probability concentration is NOT calibrated
confidence. Missing matches retain a learned reference-image prior.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .baseline import pixel_rays, scaled_intrinsics
from .matching_occlusion import sample_visibility_features


def reference_cost(features, K, c2w, depths, reference, *, visibility_gate=None,
                   visibility_volume=None):
    """B,V,C,H,W features -> B,C,D,H,W squared differences and B,1,D,H,W counts.

    K belongs to the feature grid. Each non-reference view votes once; invalid
    samples never enter the cost. A supplied gate reweights feature residuals
    using the neighbour's coarse depth CDF; counts stay geometric.
    """
    b, v, c, h, w = features.shape
    d = depths.numel()
    rays = pixel_rays(K[:, reference], h, w)
    xyz = rays[:, :, None] * depths[None, None, :, None]
    pose = c2w[:, reference]
    world = pose[:, :3, :3] @ xyz.flatten(2) + pose[:, :3, 3, None]
    total = features.new_zeros(b, c, d, h, w)
    count = features.new_zeros(b, 1, d, h, w)
    if visibility_gate is not None:
        if visibility_volume is None:
            raise ValueError('A matching gate requires the coarse CDF and certainty')
        cdf, certainty = visibility_volume
        weight_sum = torch.zeros_like(count)
    ref = features[:, reference, :, None]
    for source in range(v):
        if source == reference:
            continue
        T = c2w[:, source]
        camera = torch.linalg.solve(T[:, :3, :3], world - T[:, :3, 3, None])
        q = K[:, source] @ camera
        z = camera[:, 2]
        denom = torch.where(z.abs() > 1e-7, z, torch.ones_like(z))
        x, y = q[:, 0] / denom, q[:, 1] / denom
        grid = torch.stack([2 * (x + .5) / w - 1, 2 * (y + .5) / h - 1], -1)
        valid = ((z > 1e-7) & (x >= -1e-4) & (x <= w-1+1e-4) &
                 (y >= -1e-4) & (y <= h-1+1e-4) & torch.isfinite(grid).all(-1))
        grid = torch.where(torch.isfinite(grid), grid, torch.zeros_like(grid))
        sampled = F.grid_sample(features[:, source], grid.reshape(b, d*h, w, 2),
                                padding_mode='border', align_corners=False)
        sampled = sampled.reshape(b, c, d, h, w)
        mask = valid.reshape(b, 1, d, h, w)
        weight = mask
        if visibility_gate is not None:
            evidence, known = sample_visibility_features(
                cdf[:, source], certainty[:, source], depths, grid.reshape(b, d, h, w, 2),
                z.reshape(b, d, h, w))
            weight = visibility_gate(evidence, known).unsqueeze(1) * mask
            weight_sum = weight_sum + weight
        total = total + (sampled - ref).square() * weight
        count = count + mask
    # Normalize by actual retained weight. One usable view retains its feature
    # cost; down-weighting every view cannot create a fake zero-cost match.
    cost = total / (count.clamp_min(1) if visibility_gate is None else weight_sum.clamp_min(1e-8))
    # A missing hypothesis gets the ray's observed mean, not a fake perfect match.
    observed = count > 0
    neutral = (cost * observed).sum(2, keepdim=True) / observed.sum(2, keepdim=True).clamp_min(1)
    cost = torch.where(observed, cost, neutral)
    return cost, count


class SourceDepthNet(nn.Module):
    def __init__(self, depth_min=180., depth_max=360., depth_bins=48,
                 channels=8, feature_stride=2, cost_temperature=.1):
        super().__init__()
        if not (math.isfinite(depth_min) and math.isfinite(depth_max) and
                0 < depth_min < depth_max and depth_bins >= 2 and channels >= 4 and
                channels % 4 == 0 and feature_stride in (1, 2, 4) and
                math.isfinite(cost_temperature) and cost_temperature > 0):
            raise ValueError('Invalid source depth configuration')
        self.config = dict(depth_min=depth_min, depth_max=depth_max, depth_bins=depth_bins,
                           channels=channels, feature_stride=feature_stride,
                           cost_temperature=cost_temperature)
        self.register_buffer('depth_values', torch.linspace(depth_min, depth_max, depth_bins))
        self.encoder = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1),
                                     nn.GroupNorm(4, channels), nn.SiLU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU())
        self.prior = nn.Conv2d(channels, depth_bins, 1)
        self.regularizer = nn.Sequential(nn.Conv3d(2*channels+2, channels, 3, padding=1),
                                         nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1),
                                         nn.SiLU(), nn.Conv3d(channels, 1, 1))

    def forward(self, inputs):
        images, K, poses = inputs['images'], inputs['K'], inputs['c2w']
        if images.ndim != 5 or images.shape[2] != 3 or images.shape[1] < 2:
            raise ValueError('Expected B,V,3,H,W with at least two views')
        b, v, _, ih, iw = images.shape
        stride = self.config['feature_stride']
        if min(ih, iw) < stride or ih % stride or iw % stride:
            raise ValueError('Image dimensions must be divisible by feature_stride')
        if K.shape != (b,v,3,3) or poses.shape != (b,v,4,4):
            raise ValueError('Camera shapes do not match images')
        if not all(torch.isfinite(x).all() for x in (images,K,poses)):
            raise ValueError('Nonfinite input')
        h, w = ih//stride, iw//stride
        small = F.interpolate(images.flatten(0,1), (h,w), mode='bilinear', align_corners=False)
        features = self.encoder(small).reshape(b,v,-1,h,w)
        K = scaled_intrinsics(K, (ih,iw), (h,w))
        d = self.depth_values.numel()
        coordinate = torch.linspace(-1,1,d,device=images.device,dtype=images.dtype)
        coordinate = coordinate[None,None,:,None,None].expand(b,1,d,h,w)
        logits, supports = [], []
        for ref in range(v):
            cost, count = reference_cost(features, K, poses, self.depth_values, ref)
            context = features[:,ref,:,None].expand(-1,-1,d,-1,-1)
            inputs3d = torch.cat([cost,context,count/(v-1),coordinate],1)
            correction = self.regularizer(inputs3d)[:,0]
            score = self.prior(features[:,ref]) + correction - cost.mean(1)/self.config['cost_temperature']
            logits.append(score)
            supports.append(count[:,0])
        log_probs = torch.stack(logits,1).log_softmax(2)
        probs = log_probs.exp()
        depth = (probs*self.depth_values[None,None,:,None,None]).sum(2)
        counts = torch.stack(supports,1)
        return dict(depth=depth, map_depth=self.depth_values[probs.argmax(2)],
                    log_probabilities=log_probs,
                    # These diagnostics must NOT be labelled occlusion confidence.
                    in_bounds_support=(probs*counts).sum(2),
                    has_overlap=counts.any(2),
                    concentration=probs.max(2).values)


def source_depth_loss(result, supervision, depth_values):
    """Soft-bin CE on in-range labels plus L1 on ALL valid depths, including OOR."""
    target = supervision['source_depth']
    valid = supervision['source_depth_valid'].bool() & torch.isfinite(target) & (target > 0)
    if target.shape != result['depth'].shape:
        raise ValueError('Labels must be sampled directly at the output pixel centres')
    safe = torch.where(valid, target, torch.zeros_like(target))
    in_range = valid & (safe >= depth_values[0]) & (safe <= depth_values[-1])
    pos = ((safe-depth_values[0])/(depth_values[1]-depth_values[0])).clamp(0,len(depth_values)-1)
    lower = pos.floor().long()
    upper = (lower+1).clamp_max(len(depth_values)-1)
    frac = pos-lower
    lp = result['log_probabilities']
    nll = -(1-frac)*lp.gather(2,lower[:,:,None]).squeeze(2)-frac*lp.gather(2,upper[:,:,None]).squeeze(2)
    zero = result['depth'].sum()*0
    ce = nll[in_range].mean() if in_range.any() else zero
    mae = (result['depth']-safe).abs()[valid].mean() if valid.any() else zero
    return ce + mae/10., dict(loss_ce=ce,depth_mae=mae,
                              in_range_fraction=in_range.sum()/valid.sum().clamp_min(1))
