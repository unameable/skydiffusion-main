"""Training-only counterfactual supervision. No validation/test labels in model inputs."""
import csv
from pathlib import Path
import numpy as np
from geometry import HERE, OLD, SHIFTS, ratios, select, scene, files


def truth(path):
    with np.load(path.with_name(path.stem+'_label.npz')) as lab:
        gt = lab['full'].astype(float).ravel()
        ok = lab['validfull'].ravel() & (gt >= 700.) & (gt <= 850.)
    return gt, ok


def local_mae(d, ids, gt, ok):
    """Re-sort all neighbors of one moving splat at a time, over its entire footprint."""
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicate Gaussian')
    p, g, alpha = d['pixel'], d['splat'], d['alpha'].astype(float)
    z, centers = d['z'].astype(float), d['centers'].astype(float)
    lookup = np.full(len(z), -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    mask = (lookup[g] >= 0) & ok[p]
    pixel, seed = p[mask], g[mask]
    row = lookup[seed]
    count = np.bincount(row, minlength=len(ids))
    total = np.zeros((len(ids), len(SHIFTS)))
    if not len(pixel):
        return total, count
    if np.any(np.diff(p) < 0):
        raise ValueError('Expected target incidences sorted by pixel')
    lam = ratios(d, ids[:, None], SHIFTS)
    # Invalid candidates are masked by the caller; never feed a NaN into sorting.
    lam = np.where(np.isfinite(lam) & (lam > 0), lam, 1.)
    for start in range(0, len(pixel), 8192):
        sl = slice(start, start+8192)
        ps, rs = pixel[sl], row[sl]
        left = np.searchsorted(p, ps)
        length = np.searchsorted(p, ps, side='right') - left
        k = np.arange(length.max())
        active = k < length[:, None]
        cols = np.minimum(len(p)-1, left[:, None] + k)
        group = g[cols]
        own = group == seed[sl, None]
        a = np.where(active, alpha[cols], 0.)
        batch = np.arange(len(ps))
        for j, step in enumerate(SHIFTS):
            depth = z[group]*np.where(own, lam[rs, j, None], 1.)
            order = np.lexsort((group, np.where(active, depth, np.inf)), axis=1)
            arr = np.take_along_axis(a, order, axis=1)
            wt = arr * np.cumprod(np.column_stack([np.ones(len(ps)), 1-arr[:, :-1]]), axis=1)
            sel = order[batch, wt.shape[1]-1-np.argmax(wt[:, ::-1], axis=1)]
            win = group[batch, sel]
            h = centers[win, 2] + step*(win == seed[sl])
            total[:, j] += np.bincount(rs, weights=np.abs(h-gt[ps]), minlength=len(ids))
    return total/np.maximum(count[:, None], 1), count


def prepare():
    from move_features import extract
    rows = list(csv.DictReader((HERE/'train_local_choices.csv').open(encoding='utf-8')))
    expected = {r['scene']: list(map(int, list(r.values())[1:])) for r in rows}
    out = HERE/'gain_train'
    out.mkdir(exist_ok=True)
    total = np.zeros(9, dtype=int)
    for path in files('train'):
        d = scene(path)
        ids, pixels = select(d)
        E, count = local_mae(d, ids, *truth(path))
        if len(ids):
            features, valid, x = extract(d, ids, pixels, SHIFTS, paired=True)
        else:
            features = np.empty((0, len(SHIFTS), 52), dtype=np.float32)
            x = np.empty((0, len(SHIFTS), 105), dtype=np.float32)
            valid = np.empty((0, len(SHIFTS)), dtype=bool)
        keep = (count > 0) & valid[:, 1:].any(1)
        best = np.argmin(np.where(valid, E, np.inf), axis=1)
        numbers = np.r_[len(ids), keep.sum(), np.bincount(best[keep], minlength=len(SHIFTS))]
        if not np.array_equal(numbers, expected[path.stem]):
            raise AssertionError((path.stem, numbers, expected[path.stem]))
        if not np.isfinite(features).all() or not np.isfinite(x).all() or not valid[:, 0].all():
            raise AssertionError('Nonfinite features or invalid stay')
        total += numbers
        np.savez(out/path.name, ids=ids[keep], pixels=pixels[keep],
                 x=x[keep].astype(np.float32), valid=valid[keep],
                 gain=(E[keep, :1]-E[keep]).astype(np.float32), best=best[keep])
        print(path.stem, numbers.tolist(), flush=True)
    np.testing.assert_array_equal(total, expected['total'])
    print('PASS: training choices, all scenes', total, flush=True)


if __name__ == '__main__':
    prepare()
