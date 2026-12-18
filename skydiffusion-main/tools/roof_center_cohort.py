"""Paired, offline accounting for the fixed roof cohort from the base-score diagnostic."""
import numpy as np


PROTOCOL = (
    'All counts use supported native-grid roof cells with in-range valid target world height. '
    'Near means absolute error <= one height interval. Window is the frozen 3x3 run. '
    'fixed200 reuses its mean error > one interval, both base and depth-adjusted MAP far, '
    'nearest eligible bin within one interval, and matching term uniquely most adverse '
    'below -1e-6 with ties within 1e-6. Ranks are 1-based midranks among eligible bins. '
    'Rank and fixed-pair margins include only cells with an eligible bin near truth. '
    'The fixed pair compares nearest eligible truth bin against the original window base MAP. '
    'The GT range stratum uses the continuous heights of all nine native-grid neighbours. '
    'A range >= two intervals defines a jump; a clipped or invalid patch has unknown range. '
    'These strata and the cohort are used only for scoring after predictions.'
)


def _transition(window, center):
    return dict(near_to_near=int((window & center).sum()), near_to_far=int((window & ~center).sum()),
                far_to_near=int((~window & center).sum()), far_to_far=int((~window & ~center).sum()))


def _midrank(scores, eligible, nearest):
    truth_score = scores[nearest, np.arange(len(nearest))]
    better = ((scores > truth_score) & eligible).sum(axis=0)
    tied = ((scores == truth_score) & eligible).sum(axis=0)
    return 1. + better + (tied - 1) / 2.


def _height_ranges(gt, valid, y, x):
    valid = valid & np.isfinite(gt)
    padded = np.pad(np.where(valid, gt, np.nan), 1, constant_values=np.nan)
    neighbours = np.stack([padded[y+dy, x+dx] for dy in range(3) for dx in range(3)])
    return neighbours.max(axis=0) - neighbours.min(axis=0)


def cell_diagnostics(cache, terms_window, base_center, posterior_center, mean_center, count):
    """Return nested additive statistics plus per-cell arrays; inputs are unbatched NumPy."""
    values = cache['values']
    step = values[1] - values[0]
    gt = cache['gt_height']
    valid = cache['gt_valid']
    allow = cache['eligible']
    use = (cache['band'] & valid & cache['supported'] & allow.any(0)
           & (gt >= values[0]) & (gt <= values[-1]))
    if not np.array_equal(base_center != -1e4, allow):
        raise ValueError('Window and center need identical candidate eligibility')
    y, x = np.where(use)
    columns = np.arange(x.size)
    truth = gt[y,x]
    allowed = allow[:,y,x]
    distance = np.abs(values[:,None] - truth)
    nearest = np.where(allowed, distance, np.inf).argmin(axis=0)
    near_candidate = distance[nearest, columns] <= step
    base = {'window':cache['logits'][:,y,x], 'center':base_center[:,y,x]}
    post = {'window':cache['prob'][:,y,x], 'center':posterior_center[:,y,x]}
    native_mean = {'window':cache['expected'][y,x], 'center':mean_center[y,x]}
    base_map = {k:np.where(allowed, s, -np.inf).argmax(0) for k,s in base.items()}
    post_map = {k:np.where(allowed, s, -np.inf).argmax(0) for k,s in post.items()}
    near_base = {k:distance[top,columns] <= step for k,top in base_map.items()}
    near_post = {k:distance[top,columns] <= step for k,top in post_map.items()}
    errors = {k:np.abs(v.astype(float)-truth) for k,v in native_mean.items()}
    near_mean = {k:v <= step for k,v in errors.items()}
    evidence = cache['depth_evidence'][:,y,x]
    base_rank = {k:_midrank(s, allowed, nearest) for k,s in base.items()}
    post_rank = {k:_midrank(s + evidence, allowed, nearest) for k,s in base.items()}
    old_top = base_map['window']
    term_deltas = terms_window[:,nearest,y,x] - terms_window[:,old_top,y,x]
    margin = {k:s[nearest,columns].astype(float) - s[old_top,columns] for k,s in base.items()}
    np.testing.assert_allclose(term_deltas.sum(0), margin['window'], atol=.002, rtol=1e-5)
    minimum = term_deltas.min(0)
    tied = (np.abs(term_deltas - minimum) <= 1e-6).sum(0) > 1
    hard = ~near_mean['window']
    both_far = hard & ~near_base['window'] & ~near_post['window']
    fixed = both_far & near_candidate & ~tied & (minimum < -1e-6) & (term_deltas.argmin(0) == 1)
    comparable = (count[nearest,y,x] >= 2) & (count[old_top,y,x] >= 2)
    span = _height_ranges(gt, valid, y, x)
    groups = dict(all=np.ones_like(hard), fixed200=fixed, remaining=~fixed, hard=hard, both_far=both_far,
                  fixed200_gt_jump=fixed & (span >= 2*step), fixed200_gt_smooth=fixed & (span < 2*step),
                  fixed200_gt_unknown=fixed & ~np.isfinite(span))
    diff = margin['center'] - margin['window']
    stats = {}
    for group, mask in groups.items():
        scored = mask & near_candidate
        record = dict(cells=int(mask.sum()), near_candidate_cells=int(scored.sum()),
                      comparable_at_both=int((scored & comparable).sum()),
                      fixed_pair_margin_improves=int((scored & (diff > 1e-6)).sum()),
                      fixed_pair_margin_worsens=int((scored & (diff < -1e-6)).sum()),
                      fixed_pair_overtakes=int((scored & (margin['center'] > 1e-6)).sum()))
        for name, near in [('base_map',near_base), ('posterior_map',near_post), ('mean_height',near_mean)]:
            record[name] = _transition(near['window'][mask], near['center'][mask])
        for arm in base:
            record[arm+'_abs_error_sum'] = float(errors[arm][mask].sum())
            record[arm+'_base_rank_sum'] = float(base_rank[arm][scored].sum())
            record[arm+'_posterior_rank_sum'] = float(post_rank[arm][scored].sum())
            record[arm+'_fixed_pair_margin_sum'] = float(margin[arm][scored].sum())
        stats[group] = record
    archive = dict(values=values, xy=np.column_stack((x,y)), gt=truth, eligible=allowed, count=count[:,y,x],
                   nearest=nearest, term_deltas=term_deltas, fixed200=fixed, hard=hard, both_far=both_far,
                   gt_range_3x3=span, depth_evidence=evidence)
    for arm in base:
        archive['base_'+arm] = base[arm]
        archive['posterior_'+arm] = post[arm]
        archive['mean_'+arm] = native_mean[arm]
    return stats, archive


def verify_cohort(stats, historical_row):
    """Check the original per-image denominators, both-bin support and 200-group membership count."""
    old = historical_row['groups']
    for group, key in [('hard','hard_all'), ('both_far','hard_both_maps_far')]:
        expected = old[key]
        measured = stats[group]
        if (measured['cells'], measured['near_candidate_cells'], measured['comparable_at_both']) != (
                expected['cells'], expected['scored'], expected['comparable_at_both']):
            raise ValueError(f"{historical_row['sample_id']}: original {group} cohort differs")
    if stats['fixed200']['cells'] != old['hard_both_maps_far']['strongest_adverse']['matching_cost_term']:
        raise ValueError(f"{historical_row['sample_id']}: original matching cohort differs")
