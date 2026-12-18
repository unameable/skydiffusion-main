"""Load the trained depth residual on top of the matching frozen guided expert."""
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from .depth_feature_residual import DAV2Features, ResidualDepthHead


class RefinedSourceDepth(nn.Module):
    def __init__(self, original, head, extractor):
        super().__init__()
        self.original = original
        self.head = head
        self.extractor = extractor

    @property
    def depth_values(self):
        return self.original.depth_values

    def forward(self, inputs):
        base = self.original(inputs, return_matching=True)
        mono = None
        if self.extractor is not None:
            mono = self.extractor(inputs['images'], base['log_probabilities'].shape[-2:])
        return self.head(base, mono)


def install_depth_feature_residual(guided, checkpoint, base_path, model_dir=None):
    state = torch.load(checkpoint, map_location='cpu')
    if state.get('kind') != 'depth_feature_residual_v1' or state.get('mode') not in ('matching', 'dav2'):
        raise ValueError('Expected a trained depth feature residual checkpoint')
    if sha256(base_path.read_bytes()).hexdigest() != state['base_sha256']:
        raise ValueError('Frozen blend checkpoint differs from the one used to train the residual')
    if state['depth_bins'] != guided.depth.depth_values.numel():
        raise ValueError('Residual depth bins do not match the frozen guided model')
    use_mono = state['mode'] == 'dav2'
    extractor = None
    info = dict(mode=state['mode'], checkpoint=str(checkpoint.resolve()), base_sha256=state['base_sha256'])
    if use_mono:
        directory = Path(model_dir or state['model_dir'])
        if sha256((directory / 'model.safetensors').read_bytes()).hexdigest() != state['dav2_sha256']:
            raise ValueError('Local DAV2 weights differ from those used to train the residual')
        extractor = DAV2Features(directory)
        info.update(model_dir=str(directory.resolve()), dav2_sha256=state['dav2_sha256'])
    head = ResidualDepthHead(state['depth_bins'], state['mono_channels'], use_mono)
    head.load_state_dict(state['model'])
    device = guided.depth.depth_values.device
    guided.depth = RefinedSourceDepth(guided.depth, head, extractor).to(device).requires_grad_(False).eval()
    return info
