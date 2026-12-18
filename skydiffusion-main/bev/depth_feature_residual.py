"""Fuse frozen monocular patch features and calibrated matching scores at the source depth grid."""
import torch
from torch import nn
from torch.nn import functional as F


class DAV2Features(nn.Module):
    """Last spatial ViT features before DAV2's depth decoder, one source image at a time."""
    def __init__(self, directory):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
        model = AutoModelForDepthEstimation.from_pretrained(directory, local_files_only=True)
        self.backbone = model.backbone.requires_grad_(False).eval()
        self.out_channels = self.backbone.config.hidden_size

    @torch.no_grad()
    def forward(self, images, hw):
        if images.ndim != 5 or images.size(2) != 3:
            raise ValueError('Expected B,V,3,H,W source images')
        batch, views = images.shape[:2]
        rgb = images.flatten(0, 1).permute(0, 2, 3, 1)
        rgb = (rgb * 255).round().clamp(0, 255).byte().cpu().numpy()
        maps = []
        for image in rgb:
            pixels = self.processor(images=image, return_tensors='pt').pixel_values.to(images.device)
            feature = self.backbone(pixel_values=pixels).feature_maps[-1]
            if feature.ndim == 3:
                # Small-HF outputs a CLS token followed by patches in row-major order.
                patch = self.backbone.config.patch_size
                nh, nw = pixels.shape[-2] // patch, pixels.shape[-1] // patch
                if feature.shape[1] != 1 + nh * nw:
                    raise ValueError('Unexpected DAV2 patch grid')
                feature = feature[:, 1:].transpose(1, 2).reshape(1, self.out_channels, nh, nw)
            maps.append(F.interpolate(feature, size=hw, mode='bilinear', align_corners=False))
        return torch.cat(maps, 0).reshape(batch, views, self.out_channels, *hw)


class ResidualDepthHead(nn.Module):
    """Shared per-view score correction; both arms train every layer with the same shape."""
    def __init__(self, depth_bins, mono_channels, use_mono):
        super().__init__()
        self.depth_bins = depth_bins
        self.mono_channels = mono_channels
        self.use_mono = use_mono
        self.geometry = nn.Sequential(nn.Conv2d(3 * depth_bins, mono_channels, 1),
                                      nn.GroupNorm(1, mono_channels), nn.SiLU())
        self.reduce_context = nn.Conv2d(mono_channels, 24, 1)
        self.refine = nn.Sequential(nn.Conv2d(24 + depth_bins, 24, 3, padding=1),
                                    nn.GroupNorm(4, 24), nn.SiLU(), nn.Conv2d(24, depth_bins, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, base, mono=None):
        dtype = self.reduce_context.weight.dtype
        lp = base['log_probabilities'].to(dtype)
        batch, views, bins, height, width = lp.shape
        if bins != self.depth_bins or base['depth_values'].shape != (bins,):
            raise ValueError('Source depth bin contract changed')
        cost = base['matching_cost'].to(dtype)
        prior = base['coarse_log_prior'].to(dtype)
        geometry = torch.cat((lp, cost, prior), dim=2).flatten(0, 1)
        context = self.geometry(geometry)
        if self.use_mono:
            if mono is None or mono.shape != (batch, views, self.mono_channels, height, width):
                raise ValueError('DAV2 features must match the source view order and depth grid')
            # Identical trainable context projection in both arms. The control
            # receives only geometry; all its projection weights still receive gradients.
            context = context + mono.flatten(0, 1).to(dtype)
        compact = self.reduce_context(context)
        delta = self.refine(torch.cat((cost.flatten(0, 1), compact), dim=1)).reshape_as(lp)
        scores = lp + delta
        # Subtract the change in log normalization. When delta = 0 this reproduces
        # the frozen model bit-for-bit, even if its log_softmax sums to 1 only to roundoff.
        normalization = scores.logsumexp(2, keepdim=True) - lp.logsumexp(2, keepdim=True)
        corrected = scores - normalization
        depth = (corrected.exp() * base['depth_values'].view(1, 1, -1, 1, 1)).sum(2)
        return {'depth': depth, 'log_probabilities': corrected}
