"""Learn the local mixture of the frozen guided and previously blended RGB images."""
import math

import torch

from .local_reliability import SIGNAL_NAMES, _features_as_rows, _predict, _smooth_tiles, tile_means


FEATURE_NAMES = (*SIGNAL_NAMES, 'rgb_disagreement', 'guided_gradient', 'previous_local_gradient')


def _gradient_strength(rgb):
    """Mean absolute backward difference across the two image axes and RGB channels."""
    dx = rgb.diff(dim=3, prepend=rgb[:, :, :, :1])
    dy = rgb.diff(dim=2, prepend=rgb[:, :, :1, :])
    return 0.5 * (dx.abs() + dy.abs()).mean(dim=1, keepdim=True)


def _features(signals, guided, previous_local, tile_size):
    if (guided.ndim != 4 or guided.shape[1] != 3 or 0 in guided.shape
            or previous_local.shape != guided.shape or signals.shape != guided.shape):
        raise ValueError('Expected matching nonempty B,3,H,W signals and RGB candidates')
    disagreement = (guided - previous_local).abs().mean(dim=1, keepdim=True)
    maps = torch.cat((signals, disagreement, _gradient_strength(guided),
                      _gradient_strength(previous_local)), dim=1)
    return _smooth_tiles(tile_means(maps, tile_size), tile_size, guided.shape[-2:])


def apply_output_blend(policy, signals, guided, previous_local):
    """Return RGB and the pixel weight of previous_local. Only predictions enter here."""
    if policy['features'] != list(FEATURE_NAMES):
        raise ValueError('Unexpected output blend feature order')
    maps = _features(signals, guided, previous_local, policy['tile_size'])
    weight = _predict(policy['blend'], maps).clamp(0., 1.)
    return torch.lerp(guided, previous_local, weight), weight


@torch.inference_mode(False)
@torch.enable_grad()
def fit_output_blend(signals, guided, previous_local, target, tile_size=8, ridge=0.01):
    """Fit bounded blend weights with target-view RGB error and a ridge penalty."""
    if target.shape != guided.shape or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('Expected a matching RGB target and a positive finite ridge penalty')
    signals, guided, previous_local, target = (
        t.detach().to(device='cpu', dtype=torch.float64) for t in (signals, guided, previous_local, target)
    )
    rows = _features_as_rows(_features(signals, guided, previous_local, tile_size))
    delta = previous_local - guided
    # Expanding |guided + w * delta - target|^2 and dropping its constant
    # yields curvature * w^2 - 2 * correlation * w at each pixel.
    curvature = delta.square().mean(dim=1).flatten()
    correlation = (delta * (target - guided)).mean(dim=1).flatten()
    if not all(torch.isfinite(t).all() for t in (rows, curvature, correlation)):
        raise ValueError('Nonfinite training inputs to RGB fusion')
    total = curvature.sum()
    n_features = len(FEATURE_NAMES)

    # If the candidates coincide, returning the previous blend reproduces both.
    constant = (correlation.sum() / total).clamp(0., 1.).item() if total > 0 else 1.
    blend = dict(center=[0.] * n_features, scale=[1.] * n_features,
                 intercept=constant, coef=[0.] * n_features)
    policy = dict(tile_size=tile_size, ridge=ridge, features=list(FEATURE_NAMES),
                  constant_weight=constant, blend=blend)
    if total == 0:
        return policy

    # Pixels where both predictions agree contribute no information about the weight.
    center = (rows * curvature[:, None]).sum(0) / total
    centered = rows - center
    scale = ((centered.square() * curvature[:, None]).sum(0) / total).sqrt().clamp_min(1e-6)
    design = (centered / scale).contiguous()
    params = rows.new_zeros(n_features + 1)
    params[0] = 0.5
    params.requires_grad_()
    optimizer = torch.optim.LBFGS([params], max_iter=60, line_search_fn='strong_wolfe')

    def loss():
        weight = (params[0] + design @ params[1:]).clamp(0., 1.)
        residual = weight * (curvature * weight - 2. * correlation)
        return residual.sum() / total + ridge * params[1:].square().sum()

    def closure():
        optimizer.zero_grad()
        objective = loss()
        objective.backward()
        return objective

    optimizer.step(closure)
    with torch.no_grad():
        constant_loss = constant ** 2 - 2. * constant * correlation.sum() / total
        if loss() < constant_loss:
            policy['blend'] = dict(center=center.tolist(), scale=scale.tolist(),
                                   intercept=params[0].item(), coef=params[1:].tolist())
    return policy
