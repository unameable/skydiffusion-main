"""Offline normal-displacement proxy for approximate straight roof traces on target RGB."""
from collections import Counter

import numpy as np


CONTOUR_PROTOCOL = (
    "At 192x96, place probes every 4 px along each trace, trimming 3 px from each end. "
    "The positive normal is (-dy, dx) for the directed trace. Average three parallel RGB "
    "profiles at tangent offsets -1,0,+1 px. On a 0.5 px grid take the difference between "
    "colors 1 px either side. Locate the largest RGB RMS edge response within +/-3 px "
    "of the manual target trace. Search within +/-6 px of that target edge for the "
    "strongest signed projection onto its RGB change direction. Intensities are [0,1]. "
    "Minimum response is 0.025 on target and max(0.02,0.15*target strength) on output. "
    "Reject unsupported search windows, peaks touching the search bounds, plateaus wider "
    "than 2 px and competing local peaks >=85% of the winner at least 2 px away. "
    "An accepted output's absolute normal offset is measured relative to the target RGB "
    "edge; offsets from the hand trace, failure counts and coverage are also reported. "
    "These are local image-edge measurements, not verified correspondence or 3D error."
)


def _sample(rgb, valid, xy):
    """Sample only when every bilinear contributor with nonzero weight is in support."""
    h, w = rgb.shape[:2]
    x, y = xy[..., 0], xy[..., 1]
    in_frame = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if not in_frame.all():
        return None
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    values = np.zeros((*x.shape, 3))
    for yy, xx, weight in ((y0, x0, (1-dx)*(1-dy)), (y0, x1, dx*(1-dy)),
                           (y1, x0, (1-dx)*dy), (y1, x1, dx*dy)):
        if not np.all(valid[yy, xx] | (weight < 1e-9)):
            return None
        values += rgb[yy, xx] * weight[..., None]
    return values


def _gradients(rgb, valid, center, tangent, normal, offsets):
    positions = (center + offsets[:, None, None] * normal
                 + np.array([-1., 0., 1.])[None, :, None] * tangent)
    before = _sample(rgb, valid, positions - normal)
    after = _sample(rgb, valid, positions + normal)
    if before is None or after is None:
        return None
    return (after - before).mean(axis=1)


def _peak(scores, offsets, threshold):
    """Split flat tops by their midpoint, reject separated comparable crests."""
    best = int(np.argmax(scores))
    strength = float(scores[best])
    if strength < threshold:
        return 'weak', None, strength
    tied = np.isclose(scores, strength, rtol=1e-5, atol=1e-8)
    lo = hi = best
    while lo > 0 and tied[lo-1]:
        lo -= 1
    while hi + 1 < len(scores) and tied[hi+1]:
        hi += 1
    if lo == 0 or hi == len(scores) - 1:
        return 'search_limit', None, strength
    peak_position = float((offsets[lo] + offsets[hi]) * 0.5)
    if offsets[hi] - offsets[lo] > 2:
        return 'ambiguous', None, strength
    left = np.r_[-np.inf, scores[:-1]]
    right = np.r_[scores[1:], -np.inf]
    local_peak = (scores >= left) & (scores >= right)
    competitor = (np.abs(offsets - peak_position) >= 2) & (scores >= .85 * strength)
    if (local_peak & competitor).any():
        return 'ambiguous', None, strength
    return 'ok', peak_position, strength


def _profile(target, prediction, target_valid, valid, center, tangent, normal, row):
    search = np.arange(-3., 3.5, .5)
    grad = _gradients(target, target_valid, center, tangent, normal, search)
    if grad is None:
        row['status'] = 'target_unsupported'
        return
    strength = np.sqrt((grad ** 2).mean(axis=1))
    status, location, ref_strength = _peak(strength, search, .025)
    row['target_strength'] = ref_strength
    if status != 'ok':
        row['status'] = 'target_' + status
        return
    row['target_offset_from_trace_px'] = location
    direction = grad[strength.argmax()] / ref_strength
    search = location + np.arange(-6., 6.5, .5)
    grad = _gradients(prediction, valid, center, tangent, normal, search)
    if grad is None:
        row['status'] = 'prediction_unsupported'
        return
    matched = (grad * direction).mean(axis=1)
    status, predicted, pred_strength = _peak(matched, search, max(.02, .15 * ref_strength))
    row['prediction_strength'] = pred_strength
    if status != 'ok':
        row['status'] = 'prediction_' + status
        return
    row.update(status='ok', pred_offset_from_trace_px=predicted,
               signed_offset_px=predicted-location, abs_offset_px=abs(predicted-location))


def summarize_profiles(profiles):
    """Each accepted target probe carries equal weight. No imputation for failures."""
    profiles = list(profiles)
    accepted = [p for p in profiles if p['status'] == 'ok']
    eligible = sum(p.get('target_offset_from_trace_px') is not None for p in profiles)
    offsets = [p['abs_offset_px'] for p in accepted]
    return {
        'total_profiles': len(profiles), 'target_eligible': eligible, 'accepted': len(accepted),
        'coverage_of_eligible': len(accepted)/eligible if eligible else None,
        'coverage_of_all': len(accepted)/len(profiles) if profiles else None,
        'mean_abs_offset_px': float(np.mean(offsets)) if offsets else None,
        'median_abs_offset_px': float(np.median(offsets)) if offsets else None,
        'status_counts': dict(Counter(p['status'] for p in profiles)),
    }


def measure_contours(target, prediction, lines, valid=None, target_valid=None):
    """RGB arrays H,W,3 ([0,1]), boolean masks H,W, lines of (x1,y1,x2,y2)."""
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if target.ndim != 3 or target.shape[-1] != 3 or prediction.shape != target.shape:
        raise ValueError('Expected matching H,W,3 arrays')
    hw = target.shape[:2]
    valid = np.ones(hw, bool) if valid is None else np.asarray(valid, dtype=bool)
    target_valid = np.ones(hw, bool) if target_valid is None else np.asarray(target_valid, dtype=bool)
    if valid.shape != hw or target_valid.shape != hw:
        raise ValueError('Masks must have shape H,W')
    for rgb in (target, prediction):
        if not np.isfinite(rgb).all() or rgb.min() < -1e-5 or rgb.max() > 1.00001:
            raise ValueError('Expected finite RGB values in [0,1]')
    profiles, line_summaries = [], []
    for line_id, line in enumerate(lines):
        start, end = np.asarray(line, dtype=float).reshape(2, 2)
        length = np.linalg.norm(end-start)
        if length == 0:
            raise ValueError('Roof trace has zero length')
        tangent = (end-start)/length
        normal = np.array([-tangent[1], tangent[0]])
        line_profiles = []
        for sample_id, distance in enumerate(np.arange(3., length-3.+1e-9, 4.)):
            center = start + distance * tangent
            row = {'profile_id': f'{line_id}:{sample_id}', 'center_xy': center.tolist(),
                   'target_offset_from_trace_px': None, 'pred_offset_from_trace_px': None,
                   'abs_offset_px': None}
            _profile(target, prediction, target_valid, valid, center, tangent, normal, row)
            line_profiles.append(row)
        profiles.extend(line_profiles)
        line_summaries.append({'line': list(line), 'summary': summarize_profiles(line_profiles)})
    return {'profiles': profiles, 'summary': summarize_profiles(profiles), 'lines': line_summaries}
