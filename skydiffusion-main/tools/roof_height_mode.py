"""Prediction-only alternative readout for the frozen guided height sweep."""
import torch


def guarded_height(values, probs, eligible, supported, original):
    """Use a local expectation around the dominant peak only on separated bimodal rays.

    The sweep has uniformly spaced, increasing world-Z values. A strict peak can
    occur at either endpoint. A tied dominant height (including a plateau) keeps
    the original expectation; a flat secondary plateau cannot trigger a change.
    """
    if probs.ndim != 4:
        raise ValueError('Expected B,D,H,W height probabilities')
    depth = probs.shape[1]
    if (values.shape != (depth,) or depth < 2 or eligible.shape != probs.shape
            or supported.shape != probs[:, 0].shape or original.shape != supported.shape):
        raise ValueError('Expected D height values, B,D,H,W probabilities and matching masks')
    heights = values[None, :, None, None]
    index = torch.arange(depth, device=probs.device)[None, :, None, None]
    mean = (probs * heights).sum(1)

    score = probs.masked_fill(~eligible, -float('inf'))
    top, top_idx = score.max(dim=1, keepdim=True)
    unique = (eligible & (score == top)).sum(1) == 1
    distance = (index - top_idx).abs()
    boundary = torch.full_like(score[:, :1], -float('inf'))
    left = torch.cat((boundary, score[:, :-1]), dim=1)
    right = torch.cat((score[:, 1:], boundary), dim=1)
    separate_peak = eligible & (score > left) & (score > right) & (distance >= 3)
    second, second_idx = score.masked_fill(~separate_peak, -float('inf')).max(dim=1, keepdim=True)
    between = (index > torch.minimum(top_idx, second_idx)) & (index < torch.maximum(top_idx, second_idx))
    valley = probs.masked_fill(~(between & eligible), float('inf')).amin(dim=1, keepdim=True)

    local_mass = torch.where(eligible & (distance <= 1), probs, 0.)
    local = (local_mass * heights).sum(1) / local_mass.sum(1).clamp_min(torch.finfo(probs.dtype).tiny)
    separated = (second >= 0.25 * top) & (second > 0) & (valley <= 0.5 * second)
    changed = supported & unique & separated[:, 0] & ((local - mean).abs() >= values[1] - values[0])
    baseline = torch.where(supported, mean, original)
    return torch.where(changed, local, baseline), changed
