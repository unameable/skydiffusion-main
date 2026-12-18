"""Attribute source-depth height scores on labeled target rays. Offline, additive statistics."""
import numpy as np


PROTOCOL = (
    "One observation per supported, in-range target roof-band cell. A near bin lies within "
    "one grid interval of continuous target world Z. mean_far restricts to the factual posterior "
    "mean error strictly greater than this interval. All score comparisons keep the same eligible "
    "bins and base logits. The before posterior contains the matching/prior base only. The after "
    "posterior adds each view's production log-evidence, already scaled by strength/3. The drop "
    "counterfactual zeroes the complete per-view evidence curve of each view classified occluded "
    "at continuous target truth. Visibility uses native EXRs and valid sampling at the truth. "
    "Eligibility, base matching and the three-view denominator stay fixed. mixed has at least "
    "one known visible and one known occluded view. visible_no_known_occlusion means one or "
    "more visible and none known occluded; missing or front-mismatch views may be present. "
    "other contains cells with no known visible view. A vote compares that camera's contribution "
    "at the nearest eligible truth bin against its contribution at the final far top bin. Both "
    "bins must be available in that camera and the nearest bin must be near truth. Positive favors "
    "truth; absolute differences <=1e-6 count as ties. Within-cell comparisons give one vote to "
    "each mixed cell with both classes present among usable votes. Bin ties choose the lower index. "
    "Probabilities are descriptive, and drop uses target truth only for diagnosis."
)


def _posterior(scores, allowed, heights, truth, near):
    logits = np.where(allowed, scores, -np.inf)
    top = logits.argmax(axis=0)
    weights = np.exp(logits - logits.max(axis=0))
    weights /= weights.sum(axis=0)
    return dict(top=top, near=near[top, np.arange(top.size)],
                mass=(weights * near).sum(axis=0),
                error=np.abs((weights * heights[:, None]).sum(axis=0) - truth))


def _transition(before, after, mask):
    return {
        f'{a}_to_{b}': int((mask & (before == (a == 'near')) & (after == (b == 'near'))).sum())
        for a in ('near','far') for b in ('near','far')
    }


def _scores(mask, stages, has_near, occluded):
    before, after, drop = (stages[k] for k in ('before','after','drop'))
    result = dict(cells=int(mask.sum()), occluded_view_present_cells=int((mask & occluded).sum()),
                  far_top_with_near_candidate=int((mask & ~after['near'] & has_near).sum()),
                  top_transition_before_after=_transition(before['near'], after['near'], mask),
                  top_transition_after_drop=_transition(after['near'], drop['near'], mask))
    for stage, p in stages.items():
        result[stage + '_truth_mass_sum'] = float(p['mass'][mask].sum())
        result[stage + '_abs_error_sum'] = float(p['error'][mask].sum())
        result[stage + '_top_near'] = int(p['near'][mask].sum())
    return result


def _vote_summary(delta, population, sampled):
    use = population & sampled
    differences = delta[use]
    return dict(possible_votes=int(population.sum()), votes=int(use.sum()),
                preference_sum=float(differences.sum()),
                supports=int((differences > 1e-6).sum()), conflicts=int((differences < -1e-6).sum()),
                ties=int((np.abs(differences) <= 1e-6).sum()))


def _paired_votes(delta, visible, occluded, sampled, cells):
    seen = visible & sampled
    hidden = occluded & sampled
    mask = cells & seen.any(axis=0) & hidden.any(axis=0)
    def cell_means(view_mask):
        return np.where(view_mask, delta, 0.).sum(axis=0)[mask] / view_mask.sum(axis=0)[mask]
    v, o = cell_means(seen), cell_means(hidden)
    return dict(cells=int(mask.sum()), visible_preference_sum=float(v.sum()),
                occluded_preference_sum=float(o.sum()), visible_minus_occluded_sum=float((v-o).sum()),
                visible_more=int((v-o > 1e-6).sum()), occluded_more=int((o-v > 1e-6).sum()),
                ties=int((np.abs(v-o) <= 1e-6).sum()))


def view_stats(values, base, evidence, available, eligible, gt, band_valid, visible, occluded, known):
    """Evidence[V,D,H,W] is additive, including strength/number of cameras."""
    values = np.asarray(values, dtype=np.float64)
    base = np.asarray(base)
    evidence = np.asarray(evidence)
    gt = np.asarray(gt)
    available, eligible, band_valid, visible, occluded, known = (
        np.asarray(a, dtype=bool) for a in (available, eligible, band_valid, visible, occluded, known))
    if (gt.ndim != 2 or values.ndim != 1 or values.size < 2 or base.shape != (len(values), *gt.shape)
            or evidence.shape != (3, *base.shape) or available.shape != evidence.shape
            or eligible.shape != base.shape or band_valid.shape != gt.shape
            or any(a.shape != (3, *gt.shape) for a in (visible, occluded, known))):
        raise ValueError('Expected D heights, DHW scores, V=3 per-view fields and matching masks')
    steps = np.diff(values)
    if steps[0] <= 0 or not np.allclose(steps, steps[0]):
        raise ValueError('Expected uniformly increasing heights')
    if (visible & occluded).any() or ((visible | occluded) & ~known).any():
        raise ValueError('Inconsistent native EXR visibility classes')
    use = band_valid & np.isfinite(gt) & (gt >= values[0]) & (gt <= values[-1]) & eligible.any(axis=0)
    truth = gt[use]
    allow = eligible[:, use]
    sampled = available[:, :, use]
    contribution = np.where(sampled, evidence[:, :, use], 0.).astype(np.float64)
    before = base[:, use].astype(np.float64)
    if not np.isfinite(contribution).all() or not np.isfinite(before[allow]).all():
        raise ValueError('Nonfinite available evidence or eligible base score')
    visible, occluded, known = (a[:, use] for a in (visible, occluded, known))
    distance = np.abs(values[:, None] - truth)
    near = (distance <= steps[0]) & allow
    nearest = np.where(allow, distance, np.inf).argmin(axis=0)
    after = before + contribution.sum(axis=0)
    drop = before + np.where(occluded[:, None, :], 0., contribution).sum(axis=0)
    stages = {name:_posterior(score, allow, values, truth, near)
              for name, score in [('before',before), ('after',after), ('drop',drop)]}
    top = stages['after']['top']
    cell = np.arange(top.size)
    delta = contribution[:, nearest, cell] - contribution[:, top, cell]
    sampled_pair = sampled[:, nearest, cell] & sampled[:, top, cell]
    vote_cells = ~stages['after']['near'] & near.any(axis=0)
    mixed = visible.any(axis=0) & occluded.any(axis=0)
    strata = {'all_cells':np.ones(truth.shape, bool), 'mixed':mixed,
              'visible_no_known_occlusion':visible.any(axis=0) & ~occluded.any(axis=0),
              'other':~visible.any(axis=0)}
    classes = dict(visible=visible, occluded=occluded, front_mismatch=known & ~visible & ~occluded,
                   unknown=~known)
    result = {}
    for label, cohort in [('all', strata['all_cells']), ('mean_far', stages['after']['error'] > steps[0])]:
        group = {k:_scores(cohort & m, stages, near.any(axis=0), occluded.any(axis=0)) for k,m in strata.items()}
        voters = cohort & vote_cells
        group['votes'] = {k:_vote_summary(delta, m & voters, sampled_pair) for k,m in classes.items()}
        group['by_view'] = {
            letter:{k:_vote_summary(delta[j], m[j] & voters, sampled_pair[j]) for k,m in classes.items()}
            for j,letter in enumerate('ABC')
        }
        group['paired_votes'] = _paired_votes(delta, visible, occluded, sampled_pair, voters)
        result[label] = group
    return result
