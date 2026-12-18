"""Paired source-only inference: the frozen 3x3 matching window versus center-only cost.

Both arms share the same inputs, source-depth field, candidates, support policy,
learned encoder residual, height prior and strength. The only change is the color
matching cost fed to the sweep logits: the production arm averages the per-cell
inter-view color variance over a masked 3x3 neighborhood on the native matching
grid, the center arm uses each cell's own variance (no neighborhood pooling).

The window arm reproduces the frozen DAV2-refined guided/final predictions used
by guided_height_modes_area2 and diagnosed by guided_view_evidence_area2. The
final fusion policies are the same frozen gates in both arms; for the center
arm the three reliability signals follow the changed surface and posterior,
exactly as in the depth-evidence audit (predictive_control in
diagnose_guided_view_evidence.py): coverage and depth agreement are queried at
the center surface and the probability margin is recomputed from the center
posterior. Target labels never enter inference.
"""
import torch
from torch.nn import functional as F

from bev.height_consistency import candidate_depth_evidence
from bev.local_reliability import signals_from_probabilities
from bev.multiview import candidate_statistics
from bev.output_blend_model import support_weighted_predictions


def _center_cost(stats):
    """Raw per-cell color variance replaces the masked 3x3 pooled average."""
    raw = stats['variance'].mean(2)
    return torch.where(stats['comparable'], raw, torch.full_like(raw, float('inf')))


def _terms(sweep, stats, heights, window_logits, available):
    """Additive decomposition of the window logits: prior, cost term, learned residual."""
    prior = (-.5 * ((heights - sweep.config['plane_z']) / 25.).square()).double()
    unlearned = sweep.select(stats, learned=False, single_supported=available,
                             return_logits=True)[3]
    return torch.stack((prior, unlearned.double() - prior,
                        window_logits.double() - unlearned.double()), dim=1)


def compare_windows(model, inputs, need_terms=False):
    """Return the four RGB predictions plus native-grid fields for the fixed cohort."""
    guided = model.guided
    sweep = guided.sweep
    values = sweep.height_values
    strength = guided.strength
    source = guided.depth({k: inputs[k] for k in ('images', 'K', 'c2w')})['log_probabilities'].exp()
    stats = candidate_statistics(inputs, values, sweep.config['match_stride'])
    heights = values[None, :, None, None].expand_as(stats['count'])
    evidence, available = candidate_depth_evidence(inputs, heights, source,
                                                   guided.depth.depth_values)
    center_stats = {**stats, 'cost': _center_cost(stats)}

    window_logits = sweep.select(stats, return_logits=True, single_supported=available)[3]
    center_logits = sweep.select(center_stats, return_logits=True, single_supported=available)[3]
    window_original = sweep.select(stats)[0]
    center_original = sweep.select(center_stats)[0]
    supported = stats['count'].any(1)

    window = guided.corrected(inputs, (window_original, window_logits, evidence, supported), strength)
    center = guided.corrected(inputs, (center_original, center_logits, evidence, supported), strength)

    scaled = evidence * strength
    window_probs = (window_logits + scaled).softmax(1)
    center_probs = (center_logits + scaled).softmax(1)
    mean_window = torch.where(supported, (window_probs * values[None, :, None, None]).sum(1),
                              window_original)
    mean_center = torch.where(supported, (center_probs * values[None, :, None, None]).sum(1),
                              center_original)

    branch = support_weighted_predictions(model.single, inputs)['support_ABC']
    guided_rgb, signals = signals_from_probabilities(inputs, guided, source)
    torch.testing.assert_close(window['rgb'], guided_rgb)
    final_window = model.fuse_candidate(branch, guided_rgb, signals)['rgb']

    agreement, _ = candidate_depth_evidence(inputs, center['height'][:, None], source,
                                            guided.depth.depth_values)
    coverage = center['support_count'][:, None].to(source.dtype) / inputs['images'].shape[1]
    two = center_probs.topk(2, dim=1).values
    comparable = supported & ((center_logits != -1e4).sum(1) >= 2)
    margin = torch.where(comparable, two[:, 0] - two[:, 1], 0.)
    margin = F.interpolate(margin[:, None], center['height'].shape[-2:],
                           mode='bilinear', align_corners=False)
    center_signals = torch.cat((coverage, agreement, margin), dim=1)
    final_center = model.fuse_candidate(branch, center['rgb'], center_signals)['rgb']

    fields = dict(base_window=window_logits, base_center=center_logits,
                  posterior_center=center_probs, mean_center=mean_center,
                  supported=supported, count=stats['count'],
                  valid_window=window['in_bounds'], valid_center=center['in_bounds'])
    if need_terms:
        fields.update(terms_window=_terms(sweep, stats, heights, window_logits, available),
                      posterior_window=window_probs, mean_window=mean_window)
    rgb = {'guided_window': window['rgb'], 'guided_center': center['rgb'],
           'final_window': final_window, 'final_center': final_center}
    return rgb, fields
