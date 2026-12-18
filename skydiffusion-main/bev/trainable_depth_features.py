"""Opt in to full training of the V6 guided source-depth branch."""
from torch import nn

from .depth_feature_residual import DAV2Features


class TrainableDAV2Features(DAV2Features):
    """Reuse the loaded weights and the same per-image feature extraction."""

    def __init__(self, frozen):
        nn.Module.__init__(self)
        self.processor = frozen.processor
        self.backbone = frozen.backbone
        self.out_channels = frozen.out_channels

    # The only decorator on DAV2Features.forward is @torch.no_grad(). Use its
    # original implementation to share preprocessing, token order and resizing.
    forward = DAV2Features.forward.__wrapped__


def enable_trainable_depth(guided):
    """Call after installing the DAV2 residual and unfreezing the parent model.

    State-dict names remain unchanged. Recompute transformer blocks during
    backward so three source views fit in memory without reducing resolution.
    """
    depth = guided.depth
    if not isinstance(getattr(depth, 'extractor', None), DAV2Features):
        raise ValueError('Install the DAV2 residual before enabling depth training')
    depth.extractor = TrainableDAV2Features(depth.extractor)
    depth.requires_grad_(True).train()
    backbone = depth.extractor.backbone
    backbone.gradient_checkpointing_enable()
    # DINOv2 only reads this token for masked pretraining. The WHU model
    # always consumes unmasked images, so the token never has a gradient.
    backbone.embeddings.mask_token.requires_grad_(False)
    return depth
