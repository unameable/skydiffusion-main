"""Estimate local RGB reliability from geometry and frozen predicted depth."""
import torch
from torch.nn import functional as F

from .height_consistency import candidate_depth_evidence


SIGNAL_NAMES = ('in_bounds_view_fraction', 'depth_agreement_at_height', 'height_probability_margin')


def extract_signals(inputs, guided_model, *, return_surface=False):
    """Return guided RGB and three B,C,H,W reliability signals, using no labels."""
    return signals_from_probabilities(inputs, guided_model, guided_model.source_probabilities(inputs),
                                      return_surface=return_surface)


def signals_from_probabilities(inputs, guided_model, source_prob, *, return_surface=False):
    """Use the same source depth field for both height selection and gate features."""
    prepared = guided_model.prepare(inputs, source_prob)
    rendered = guided_model.corrected(inputs, prepared, guided_model.strength, source_prob=source_prob,
                                      return_unordered=return_surface)
    coverage = rendered['support_count'][:, None].to(source_prob.dtype) / inputs['images'].shape[1]
    # Query the selected, interpolated surface; its depth can lie between candidates.
    agreement, _ = candidate_depth_evidence(inputs, rendered['height'][:, None],
                                            source_prob, guided_model.depth.depth_values)
    _, logits, evidence, supported = prepared
    scores = logits + guided_model.strength * evidence
    best = scores.softmax(1).topk(2, dim=1).values
    # A mask that leaves one candidate cannot establish separation from a runner-up.
    comparable = supported & ((logits != -1e4).sum(1) >= 2)
    margin = torch.where(comparable, best[:, 0] - best[:, 1], 0.)
    margin = F.interpolate(margin[:, None], rendered['height'].shape[-2:],
                           mode='bilinear', align_corners=False)
    signals = torch.cat((coverage, agreement, margin), dim=1)
    return (rendered if return_surface else rendered['rgb']), signals


def tile_means(tensor, tile_size=8):
    """Average nonoverlapping tiles, including a partial last row or column."""
    if tensor.ndim != 4 or not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError('Expected B,C,H,W and a positive integer tile size')
    return F.avg_pool2d(tensor, tile_size, stride=tile_size, ceil_mode=True, count_include_pad=False)


def _smooth_tiles(tiles, tile_size, hw):
    # Size the grid first, then crop, so a short last tile does not move the others.
    padded_hw = tuple(n * tile_size for n in tiles.shape[-2:])
    smooth = F.interpolate(tiles, padded_hw, mode='bilinear', align_corners=False)
    return smooth[:, :, :hw[0], :hw[1]]


def _features_as_rows(x):
    return x.movedim(1, -1).reshape(-1, x.shape[1])


def _ridge(x, weights, linear_term, ridge):
    """Fit an affine score minimizing sum(weights * score^2 - 2 * linear_term * score).

    Centering by the objective weights leaves the intercept unpenalized. Ridge
    acts on standardized features so the scales of the three signals do not
    determine their penalty.
    """
    total = weights.sum()
    center = (x * weights[:, None]).sum(0) / total
    centered = x - center
    scale = ((centered.square() * weights[:, None]).sum(0) / total).sqrt().clamp_min(1e-6)
    x = centered / scale
    intercept = linear_term.sum() / total
    gram = x.T @ (weights[:, None] * x) / total
    rhs = x.T @ (linear_term - intercept * weights) / total
    coef = torch.linalg.solve(gram + ridge * torch.eye(gram.shape[0], dtype=x.dtype), rhs)
    return dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(), intercept=intercept.item())


def fit_gate(signals, single, guided, target, tile_size=8, ridge=0.01):
    """Fit on training samples. Return JSON-serializable blend and advantage coefficients."""
    if (single.shape != guided.shape or single.shape != target.shape or signals.shape != single.shape
            or single.ndim != 4 or single.shape[1] != 3 or single.shape[0] < 1):
        raise ValueError('Expected matching nonempty B,3,H,W training tensors')
    if not ridge > 0:
        raise ValueError('Expected a positive ridge penalty')
    signals, single, guided, target = (t.detach().to(device='cpu', dtype=torch.float64)
                                        for t in (signals, single, guided, target))
    tiles = tile_means(signals, tile_size)
    # Positive advantage means guided has smaller mean squared RGB error in that tile.
    advantage = ((single - target).square() - (guided - target).square()).mean(1, keepdim=True)
    tile_target = tile_means(advantage, tile_size).flatten()
    advantage_fit = _ridge(_features_as_rows(tiles), torch.ones_like(tile_target), tile_target, ridge)

    # For RGB = single + w * (guided-single), expanding pixel MSE gives this
    # weighted least-squares objective. Train on the same smooth maps as inference.
    difference = guided - single
    weights = difference.square().mean(1).flatten()
    linear = (difference * (target - single)).mean(1).flatten()
    if weights.sum() > 0:
        smooth = _smooth_tiles(tiles, tile_size, single.shape[-2:])
        blend_fit = _ridge(_features_as_rows(smooth), weights, linear, ridge)
    else:
        # Identical experts give the same RGB for every weight.
        blend_fit = dict(center=[0.] * 3, scale=[1.] * 3, coef=[0.] * 3, intercept=0.5)
    constant = min(1., max(0., blend_fit['intercept']))
    return dict(tile_size=tile_size, ridge=ridge, signals=list(SIGNAL_NAMES), blend=blend_fit,
                advantage=advantage_fit, constant_guided_weight=constant)


def _predict(fit, signals):
    def vector(key):
        return signals.new_tensor(fit[key]).view(1, -1, 1, 1)

    standardized = (signals - vector('center')) / vector('scale')
    return fit['intercept'] + (standardized * vector('coef')).sum(1, keepdim=True)


def apply_gate(gate, signals, single, guided):
    """Return blended RGB, guided pixel weights, and predicted single-minus-guided tile MSE."""
    tile_size = gate['tile_size']
    tiles = tile_means(signals, tile_size)
    smooth = _smooth_tiles(tiles, tile_size, single.shape[-2:])
    weight = _predict(gate['blend'], smooth).clamp(0., 1.)
    return torch.lerp(single, guided, weight), weight, _predict(gate['advantage'], tiles)
