"""Voxel-aligned Gaussian rendering on the predicted Guided target surface.

VolSplat (Wang et al., Fig. 2, sections III-B/C) motivates pooling evidence in
occupied world voxels before predicting Gaussians. Here the anchors are target
height intersections. Their appearance comes from the calibrated source views.
A six-neighbour sparse aggregation replaces the VolSplat sparse 3D U-Net.
The projected covariance and depth-ordered compositing follow Kerbl et al.,
3D Gaussian Splatting, Eqs. (5) and (3), with a finite pixel footprint.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .baseline import pixel_rays
from .multiview import project_heights


class GuidedVoxelGaussian(nn.Module):
    """Decode one 3D Gaussian per occupied voxel using only inference inputs."""

    def __init__(self, voxel_size=1.0, hidden_channels=32, radius=3):
        super().__init__()
        if (not math.isfinite(voxel_size) or voxel_size <= 0 or
                not isinstance(radius, int) or radius < 1 or hidden_channels < 1):
            raise ValueError('Expected positive voxel size, footprint radius and hidden width')
        self.voxel_size = voxel_size
        self.radius = radius
        self.config = dict(voxel_size=voxel_size, hidden_channels=hidden_channels, radius=radius)
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(8, 8, 3, padding=1))
        # Learn a shared score per view on top of the source depth agreement.
        self.view_score = nn.Sequential(nn.Conv2d(12, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))
        # RGB, RGB variance, source features, agreement, view fraction, voxel count.
        self.voxel_encoder = nn.Sequential(nn.Linear(17, hidden_channels), nn.SiLU())
        self.gaussian_head = nn.Sequential(nn.Linear(2 * hidden_channels, hidden_channels),
                                           nn.SiLU(), nn.Linear(hidden_channels, 11))
        # Start with measured color, fixed ellipsoid, and no displacement.
        for layer in (self.view_score[-1], self.gaussian_head[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        axis = torch.arange(-radius, radius + 1)
        dy, dx = torch.meshgrid(axis, axis, indexing='ij')
        self.register_buffer('pixel_offsets', torch.stack((dx.flatten(), dy.flatten()), dim=-1),
                             persistent=False)

    def _gather_views(self, inputs, height, source_prob, depth_values):
        images = inputs['images']
        batch, views = images.shape[:2]
        grid, valid, source_z = project_heights(inputs, height[:, None])
        valid, source_z = valid[:, :, 0], source_z[:, :, 0]
        hw = height.shape[-2:]

        def sample(tensor):
            values = F.grid_sample(tensor, grid, padding_mode='border', align_corners=False)
            return values.reshape(batch, views, -1, *hw)

        flat_rgb = images.flatten(0, 1)
        appearance = sample(torch.cat((flat_rgb, self.encoder(flat_rgb)), dim=1))
        probabilities = sample(source_prob.flatten(0, 1))
        # Source distributions use camera Z, while height uses world Z.
        sigma = 2 * (depth_values[1] - depth_values[0])
        distance = (source_z[:, :, None] - depth_values.view(1, 1, -1, 1, 1)) / sigma
        agreement = (probabilities * (-0.5 * distance.square()).exp()).sum(2)
        agreement = torch.where(valid, agreement, torch.zeros_like(agreement))
        features = torch.cat((appearance, agreement[:, :, None]), dim=2)
        score = self.view_score(features.flatten(0, 1)).reshape(batch, views, *hw)
        weights = (0.05 + 0.95 * agreement) * score.clamp(-6, 6).exp() * valid
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        pooled = (weights[:, :, None] * appearance).sum(1)
        rgb = pooled[:, :3]
        variance = (weights[:, :, None] * (appearance[:, :, :3] - rgb[:, None]).square()).sum(1)
        features = torch.cat((rgb, variance, pooled[:, 3:],
                              (weights * agreement).sum(1, keepdim=True),
                              valid.float().mean(1, keepdim=True)), dim=1)
        return features, valid.any(1)

    def _predict(self, xyz, features):
        # Quantize around a fixed world origin. Pack occupied coordinates into
        # scalar keys, leaving an empty cell around the bounds for neighbours.
        coords = (xyz / self.voxel_size).floor().long()
        coords = coords - coords.amin(0) + 1
        extent = coords.amax(0) + 2
        strides = torch.stack((extent[1] * extent[2], extent[2], extent.new_ones(())))
        keys, inverse, counts = torch.unique((coords * strides).sum(1), sorted=True,
                                             return_inverse=True, return_counts=True)
        values = torch.cat((xyz, features), dim=1)
        summed = values.new_zeros(keys.numel(), values.shape[1]).index_add(0, inverse, values)
        means = summed / counts[:, None]
        centers, evidence = means[:, :3], means[:, 3:]
        code = self.voxel_encoder(torch.cat((evidence, counts[:, None].to(xyz).log()), dim=1))
        adjacent = keys[:, None] + torch.cat((strides, -strides))[None]
        indices = torch.searchsorted(keys, adjacent).clamp_max(keys.numel() - 1)
        present = keys[indices] == adjacent
        context = (code[indices] * present[:, :, None]).sum(1) / present.sum(1)[:, None].clamp_min(1)
        params = self.gaussian_head(torch.cat((code, context), dim=1))
        centers = centers + (0.5 * self.voxel_size) * params[:, :3].tanh()
        rgb = (evidence[:, :3] + 0.25 * params[:, 8:11].tanh()).clamp(0, 1)
        return centers, params, rgb

    def _rasterize(self, centers, params, rgb, rotation, origin, K, background, return_unordered):
        h, w = background.shape[-2:]
        world_to_cam = torch.linalg.inv(rotation)
        camera = (centers - origin) @ world_to_cam.T
        q = camera @ K.T
        z = camera[:, 2]
        uv = q[:, :2] / q[:, 2:].clamp_min(1e-6)
        # Pixel footprint sets a minimum world size for under-sampled surfaces.
        pixel_size = z.clamp_min(1e-6) / (K[0, 0] * K[1, 1]).abs().sqrt().clamp_min(1e-6)
        size = pixel_size.clamp_min(self.voxel_size)
        scales = size[:, None] * params[:, 3:6].tanh().exp() * size.new_tensor([.55, .55, .25])
        angle = math.pi * params[:, 6].tanh()
        cosine, sine = angle.cos(), angle.sin()
        opacity = (params[:, 7] + 1.4).sigmoid()
        # Rotate the two horizontal ellipsoid axes about world Z. Apply the
        # perspective Jacobian to all three scaled axes, yielding 2D covariance.
        projection = K @ world_to_cam
        jacobian = (projection[None, :2] - uv[:, :, None] * projection[2]) / q[:, 2:, None].clamp_min(1e-6)
        x, y, vertical = jacobian.unbind(-1)
        axes = torch.stack((cosine[:, None] * x + sine[:, None] * y,
                            -sine[:, None] * x + cosine[:, None] * y, vertical), dim=-1)
        factors = axes * scales[:, None]
        cov = factors @ factors.transpose(1, 2)
        cov = cov + 0.04 * torch.eye(2, dtype=cov.dtype, device=cov.device)
        # Limit the three-sigma extent to the actually enumerated pixel window.
        widest = torch.maximum(cov[:, 0, 0], cov[:, 1, 1]).clamp_min(1e-8)
        cov = cov * (((self.radius + .5) / 3) ** 2 / widest).clamp_max(1)[:, None, None]
        xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
        determinant = (xx * yy - xy.square()).clamp_min(1e-12)
        pixels = uv.round().long()[:, None] + self.pixel_offsets[None]
        px, py = pixels.unbind(-1)
        dx, dy = (pixels - uv[:, None]).unbind(-1)
        d2 = (yy[:, None] * dx.square() + xx[:, None] * dy.square()
              - 2 * xy[:, None] * dx * dy) / determinant[:, None]
        eligible = ((z[:, None] > 1e-6) & (px >= 0) & (px < w) & (py >= 0) & (py < h) & (d2 <= 9))
        splat, offset = eligible.nonzero(as_tuple=True)
        pixel = py[splat, offset] * w + px[splat, offset]
        # Sort first by destination pixel, then by increasing target-camera Z.
        ranks = torch.sort(z, dim=0, stable=True).indices.argsort()
        order = (pixel * centers.shape[0] + ranks[splat]).argsort()
        pixel, splat, offset = pixel[order], splat[order], offset[order]
        alpha = (opacity[splat] * (-.5 * d2[splat, offset]).exp()).clamp(0, .999)
        # For each pixel, obtain exclusive transmittance via a segmented scan.
        # Double precision here avoids cancellation in the long shared prefix.
        log_t = torch.log1p(-alpha.double())
        prefix = torch.cat((log_t.new_zeros(1), log_t.cumsum(0)))
        starts = torch.bincount(pixel, minlength=h * w).cumsum(0)
        starts = torch.cat((starts.new_zeros(1), starts[:-1]))
        weights = alpha * (prefix[:-1] - prefix[starts[pixel]]).exp().to(alpha.dtype)
        color = rgb.new_zeros(h * w, 3).index_add(0, pixel, weights[:, None] * rgb[splat])
        coverage = weights.new_zeros(h * w).index_add(0, pixel, weights).clamp(0, 1).view(1, h, w)
        residual = (1 - coverage) * background
        result = color.T.reshape(3, h, w) + residual
        unordered = None
        if return_unordered:
            # Same primitives, projected kernels, opacity and coverage. This
            # control removes only the preferential weight of nearer splats.
            mass = alpha.new_zeros(h * w).index_add(0, pixel, alpha)
            color = rgb.new_zeros(h * w, 3).index_add(0, pixel, alpha[:, None] * rgb[splat])
            mixture = color / mass[:, None].clamp_min(1e-12)
            unordered = coverage * mixture.T.reshape(3, h, w) + residual
        return result, coverage, unordered

    def forward(self, inputs, height, source_prob, depth_values, base_rgb, support=None,
                *, return_unordered=False):
        """Return RGB [B,3,H,W], accumulated alpha [B,1,H,W], and voxel count [B].

        height is world Z [B,H,W]; source_prob is normalized on its camera-Z
        axis [B,V,D,Hs,Ws]. Support may mask out additional target anchors.
        Uncovered rays use base_rgb; partially covered rays retain its residual
        transmittance. No target RGB or labelled depths are consumed.
        """
        batch, h, w = height.shape
        if base_rgb.shape != (batch, 3, h, w) or source_prob.shape[:3] != (
                batch, inputs['images'].shape[1], depth_values.numel()) or depth_values.numel() < 2:
            raise ValueError('Incompatible base RGB or source depth dimensions')
        if support is not None and support.shape not in ((batch, h, w), (batch, 1, h, w)):
            raise ValueError('Support must mask target pixels')
        K, poses = inputs['target_K'], inputs['target_c2w']
        rotation, origin = poses[:, :3, :3], poses[:, :3, 3]
        rays = rotation @ pixel_rays(K, h, w)
        dz = rays[:, 2]
        depth = (height.flatten(1) - origin[:, 2, None]) / torch.where(
            dz.abs() > 1e-7, dz, torch.ones_like(dz))
        xyz = origin[:, None] + rays.transpose(1, 2) * depth[:, :, None]
        features, visible = self._gather_views(inputs, height, source_prob, depth_values)
        anchors = visible.flatten(1) & (dz.abs() > 1e-7) & (depth > 0) & torch.isfinite(xyz).all(-1)
        if support is not None:
            anchors = anchors & (support.reshape_as(anchors) > 0)
        features = features.flatten(2).transpose(1, 2)
        images, coverage, counts, mixtures = [], [], [], []
        for i in range(batch):
            points = xyz[i, anchors[i]]
            if points.shape[0]:
                centers, params, rgb = self._predict(points, features[i, anchors[i]])
                result, alpha, mixture = self._rasterize(
                    centers, params, rgb, rotation[i], origin[i], K[i], base_rgb[i], return_unordered)
                counts.append(centers.shape[0])
            else:
                # Retain a zero gradient path when an entire training tile is empty.
                result = base_rgb[i] + self.gaussian_head[-1].bias.sum() * 0
                alpha = base_rgb.new_zeros(1, h, w)
                mixture = result
                counts.append(0)
            images.append(result)
            coverage.append(alpha)
            if return_unordered:
                mixtures.append(mixture)
        outputs = dict(rgb=torch.stack(images), alpha=torch.stack(coverage),
                       voxel_count=height.new_tensor(counts, dtype=torch.long))
        if return_unordered:
            outputs['unordered_rgb'] = torch.stack(mixtures)
        return outputs
