"""Score frozen height posteriors against native-grid EXR heights for offline diagnosis."""
import numpy as np


POSTERIOR_PROTOCOL = (
    "One vote per supported coarse roof-band cell with a valid in-range EXR height. "
    "mean_far contains cells with absolute posterior-mean height error strictly above one grid step. "
    "Truth mass sums eligible bins within one grid step of the continuous EXR height. "
    "The nearest eligible bin uses the lower height for a distance tie; rank is 1-based midrank "
    "among eligible bins (1 is best). Before and after use identical eligibility. "
    "Local maxima include range ends; each contiguous equal-score plateau has one apex "
    "at its lower middle bin. A completely flat distribution with multiple eligible bins has "
    "no identifiable mode. Distinct modes are ordered by descending probability, lower height "
    "breaking ties. A strong runner-up has at least one quarter of the first mode's probability. "
    "The four peak categories are mutually exclusive and describe only the two top modes. "
    "The 'other' category can include a third or lower local maximum near truth. All *_sum entries "
    "are raw sums; divide by pixels in the corresponding group to obtain per-cell means."
)


def _peaks(prob, eligible):
    """Represent each local maximum plateau once, including an isolated eligible bin."""
    indices = np.flatnonzero(eligible)
    if indices.size > 1 and np.ptp(prob[indices]) == 0:
        return []
    peaks = []
    i = 0
    while i < len(prob):
        if not eligible[i]:
            i += 1
            continue
        end = i
        while end + 1 < len(prob) and eligible[end + 1] and prob[end + 1] == prob[i]:
            end += 1
        higher_than_left = i == 0 or not eligible[i-1] or prob[i] > prob[i-1]
        higher_than_right = end + 1 == len(prob) or not eligible[end+1] or prob[i] > prob[end+1]
        if higher_than_left and higher_than_right and prob[i] > 0:
            peaks.append((i + end) // 2)
        i = end + 1
    return sorted(peaks, key=lambda j: (-prob[j], j))


def _new_group():
    return {
        'pixels': 0, 'mean_abs_error_sum': 0., 'selected_abs_error_sum': 0.,
        'map_abs_error_sum': 0., 'truth_mass_before_sum': 0., 'truth_mass_after_sum': 0.,
        'nearest_rank_before_sum': 0., 'nearest_rank_after_sum': 0.,
        'nearest_within_one_bin_pixels': 0, 'nearest_top3_after_pixels': 0,
        'any_other_near_peak_pixels': 0, 'any_near_peak_pixels': 0,
        'any_near_peak_quarter_of_map_pixels': 0, 'uninformative_flat_pixels': 0,
        'top_bin_transition': dict(near_to_near=0, near_to_far=0, far_to_near=0, far_to_far=0),
        'peak_classes': dict(first_near=0, second_near_strong=0, second_near_weak=0,
                             other_or_no_near_peak=0),
    }


def _rank(scores, eligible, index):
    pool = scores[eligible]
    return 1 + np.count_nonzero(pool > scores[index]) + .5 * (np.count_nonzero(pool == scores[index]) - 1)


def analyze_heights(values, probabilities, eligible, supported, mean_height, selected_height,
                    gt_height, gt_valid, band, logits, depth_evidence):
    """Accept D equally spaced heights, D,H,W fields and H,W masks/heights; return additive stats."""
    values = np.asarray(values, dtype=float)
    gt = np.asarray(gt_height, dtype=float)
    if values.ndim != 1 or len(values) < 2 or gt.ndim != 2:
        raise ValueError('Expected a 1D height grid and 2D EXR heights')
    steps = np.diff(values)
    if steps[0] <= 0 or not np.allclose(steps, steps[0]):
        raise ValueError('Heights must be increasing and uniformly spaced')
    mean_height, selected_height, supported, gt_valid, band = map(
        np.asarray, (mean_height, selected_height, supported, gt_valid, band))
    if any(t.shape != gt.shape for t in (mean_height, selected_height, supported, gt_valid, band)):
        raise ValueError('2D masks and heights must match the EXR grid')
    probabilities, eligible, logits, depth_evidence = map(np.asarray, (probabilities, eligible, logits, depth_evidence))
    if any(t.shape != (len(values), *gt.shape) for t in (probabilities, eligible, logits, depth_evidence)):
        raise ValueError('Posterior, eligibility and logits must all have shape D,H,W')
    eligible = eligible.astype(bool, copy=False)
    labeled = band.astype(bool) & gt_valid.astype(bool) & np.isfinite(gt)
    in_range = (gt >= values[0]) & (gt <= values[-1])
    use = labeled & in_range & supported.astype(bool) & eligible.any(axis=0)
    result = dict(band_pixels=int(np.count_nonzero(band)), valid_band_pixels=int(labeled.sum()),
                  in_range_supported_pixels=int(use.sum()), outside_height_range_pixels=int((labeled & ~in_range).sum()),
                  unsupported_in_range_pixels=int((labeled & in_range & ~use).sum()),
                  all=_new_group(), mean_far=_new_group())
    for y, x in zip(*np.nonzero(use)):
        allow = eligible[:, y, x]
        base = logits[:, y, x].astype(float)
        after = base + depth_evidence[:, y, x]
        before_prob = np.zeros(len(values))
        before_prob[allow] = np.exp(base[allow] - np.max(base[allow]))
        before_prob /= before_prob.sum()
        prob = probabilities[:, y, x]
        post_weights = np.exp(after[allow] - np.max(after[allow]))
        if (not np.allclose(prob[allow], post_weights/post_weights.sum(), rtol=1e-4, atol=2e-6)
                or not np.isclose(prob[allow].sum(), 1., atol=2e-5)):
            raise ValueError('Posterior differs from softmax(base logits + scaled evidence) on eligible heights')
        delta = np.abs(values - gt[y, x])
        near = (delta <= steps[0]) & allow
        nearest = int(np.argmin(np.where(allow, delta, np.inf)))
        peaks = _peaks(prob, allow)
        category = 'other_or_no_near_peak'
        if peaks and near[peaks[0]]:
            category = 'first_near'
        elif len(peaks) > 1 and near[peaks[1]]:
            category = 'second_near_strong' if prob[peaks[1]] >= .25 * prob[peaks[0]] else 'second_near_weak'
        # MAP uses the lower bin for exact ties, independently of plateau summaries.
        top = np.argmax(np.where(allow, prob, -np.inf))
        base_top = np.argmax(np.where(allow, base, -np.inf))
        transition = ('near' if near[base_top] else 'far') + '_to_' + ('near' if near[top] else 'far')
        rank_after = _rank(after, allow, nearest)
        mean_error = abs(float(mean_height[y, x]) - gt[y, x])
        selected_error = abs(float(selected_height[y, x]) - gt[y, x])
        if not np.isfinite(mean_error + selected_error):
            raise ValueError('Nonfinite predicted height on a scored cell')
        groups = [result['all']]
        if mean_error > steps[0]:
            groups.append(result['mean_far'])
        for group in groups:
            group['pixels'] += 1
            group['mean_abs_error_sum'] += float(mean_error)
            group['selected_abs_error_sum'] += float(selected_error)
            group['map_abs_error_sum'] += float(delta[top])
            group['truth_mass_before_sum'] += float(before_prob[near].sum())
            group['truth_mass_after_sum'] += float(prob[near].sum())
            group['nearest_rank_before_sum'] += float(_rank(base, allow, nearest))
            group['nearest_rank_after_sum'] += float(rank_after)
            group['nearest_top3_after_pixels'] += int(rank_after <= 3)
            group['nearest_within_one_bin_pixels'] += int(near[nearest])
            group['any_other_near_peak_pixels'] += int(any(near[j] for j in peaks[2:]))
            group['any_near_peak_pixels'] += int(any(near[j] for j in peaks))
            group['any_near_peak_quarter_of_map_pixels'] += int(
                any(near[j] and prob[j] >= .25 * prob[top] for j in peaks))
            group['uninformative_flat_pixels'] += int(not peaks)
            group['peak_classes'][category] += 1
            group['top_bin_transition'][transition] += 1
    return result
