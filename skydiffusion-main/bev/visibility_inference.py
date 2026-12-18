"""Load a visibility calibration for the coarse network used by fine matching."""
from hashlib import sha256
import json
from pathlib import Path

import torch

from .depth_feature_inference import RefinedSourceDepth
from .matching_occlusion import CoarseVisibilityGate
from .source_depth_multiscale import MultiScaleSourceDepthNet


def _multiscale(depth):
    if isinstance(depth, RefinedSourceDepth):
        depth = depth.original
    if not isinstance(depth, MultiScaleSourceDepthNet):
        raise ValueError('Cost visibility requires a two-scale source depth network')
    return depth


def coarse_model_fingerprint(depth):
    """Identify the coarse posterior producer across different checkpoint containers."""
    network = _multiscale(depth)
    contract = dict(coarse=network.coarse.config, feature_stride=network.config['feature_stride'])
    digest = sha256(json.dumps(contract, sort_keys=True).encode())
    for name, value in sorted(network.coarse.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def install_visibility_gate(depth, checkpoint):
    """Attach a fitted gate without modifying the base checkpoint or its depth bins."""
    path = Path(checkpoint)
    state = torch.load(path, map_location='cpu')
    if state.get('kind') != 'coarse_visibility_gate_v1':
        raise ValueError('Expected a coarse visibility calibration checkpoint')
    network = _multiscale(depth)
    if state['coarse_sha256'] != coarse_model_fingerprint(network):
        raise ValueError('Coarse network weights or depth sampling differ from calibration')
    gate = CoarseVisibilityGate(**state.get('config', {}))
    gate.load_state_dict(state['model'])
    if any(not torch.isfinite(p).all() for p in gate.parameters()):
        raise ValueError('Visibility calibration contains nonfinite parameters')
    network.visibility_gate = gate.to(network.depth_values).requires_grad_(False).eval()
    return dict(checkpoint=str(path.resolve()), sha256=sha256(path.read_bytes()).hexdigest(),
                coarse_sha256=state['coarse_sha256'])
