"""Paired descriptive statistics for roof-band color and contour displacement."""
from itertools import combinations
from statistics import mean

from tools.roof_contour_metrics import summarize_profiles


def _mean(values):
    return mean(values) if values else None


def _paired(before, after, higher_is_better):
    deltas = [b - a for a, b in zip(before, after)]
    wins = sum(delta > 0 if higher_is_better else delta < 0 for delta in deltas)
    ties = deltas.count(0)
    return dict(count=len(deltas), before=_mean(before), after=_mean(after),
                delta_after_minus_before=_mean(deltas), wins=wins,
                ties=ties, losses=len(deltas) - wins - ties)


def _paired_contours(rows, names):
    a, b = names
    before, after = [], []
    by_scene = {}
    for row in rows:
        probes = [{p['profile_id']: p for p in row['contours'][name]['profiles']}
                  for name in names]
        if probes[0].keys() != probes[1].keys():
            raise ValueError(f"{row['sample_id']}: contour locations differ for {names}")
        common = [i for i in probes[0] if all(p[i]['status'] == 'ok' for p in probes)]
        offsets = [[p[i]['abs_offset_px'] for i in common] for p in probes]
        by_scene[row['sample_id']] = _paired(*offsets, higher_is_better=False)
        before.extend(offsets[0])
        after.extend(offsets[1])
    return dict(before_method=a, after_method=b,
                pooled_probes=_paired(before, after, higher_is_better=False),
                by_scene=by_scene)


def summarize(rows):
    """Average PSNR per nonempty image, and evaluate contour pairs on shared accepted probes."""
    if not rows or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Expected nonempty rows with unique sample IDs')
    groups = {}
    contour_pairs = {}
    for group, example in rows[0]['psnr_groups'].items():
        methods = list(example['psnr'])
        values = [r['psnr_groups'][group] for r in rows]
        selected = [v for v in values if v['pixels'] > 0]
        means = {name:_mean([v['psnr'][name] for v in selected]) for name in methods}
        pairs = {}
        for a, b in combinations(methods, 2):
            key = b + '_minus_' + a
            pairs[key] = _paired([v['psnr'][a] for v in selected],
                                 [v['psnr'][b] for v in selected], higher_is_better=True)
            if key not in contour_pairs:
                contour_pairs[key] = _paired_contours(rows, (a, b))
        groups[group] = dict(images=len(selected), pixels=sum(v['pixels'] for v in selected),
                             mean_image_psnr_db=means, paired_image_psnr_db=pairs)
    coverage = {name:summarize_profiles(p for r in rows for p in r['contours'][name]['profiles'])
                for name in rows[0]['contours']}
    return dict(images=len(rows), band_pixels=sum(r['band_pixels'] for r in rows),
                psnr_groups=groups, contour_coverage=coverage, paired_contour_offsets_px=contour_pairs)
