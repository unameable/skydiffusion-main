"""Signed ray moves in the frozen perspective camera. No target labels here."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'gs_order_learning_20261214'
sys.path.append(str(OLD))  # Keep this run's evaluate.py ahead of historical scripts.
from rays import representatives

D = 3.125
SHIFTS = D * np.array([0., -.5, .5, -1., 1., -2., 2.])
FIELDS = ('images K c2w target_K target_c2w target_hw centers params rgb scales '
          'pixel splat weights alpha z h inside bg orig curve signals').split()


def files(group):
    if group in ('train', 'holdout'):
        folder = OLD / 'cache' / group
    elif group in ('replica2', 'replica3'):
        folder = HERE.parent / 'gs_pair_rank_20261214' / 'replica' / 'cache' / group
    else:
        raise ValueError(group)
    paths = sorted(p for p in folder.glob('*.npz') if not p.stem.endswith('_label'))
    if len(paths) != dict(train=48, holdout=16, replica2=40, replica3=40)[group]:
        raise RuntimeError('Incomplete split: ' + str(folder))
    return paths


def scene(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in FIELDS}


def select(d):
    """One strongest qualifying representative per splat, direction-neutral."""
    if len(d['pixel']) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    ids, pixels, w = representatives(d)
    stable = (d['inside'] & (np.ptp(d['h'][:3], axis=0) <= D/2)).ravel()
    q = np.flatnonzero(stable & (w > .2))
    q = q[np.argsort(-w[q], kind='stable')]
    unique, idx = np.unique(ids[q], return_index=True)
    return unique, pixels[q[idx]]


def ratios(d, ids, shifts):
    origin = d['target_c2w'][:3, 3].astype(float)
    dz = d['centers'][ids, 2].astype(float) - origin[2]
    valid = np.abs(dz) > 1e-7
    lam = 1. + np.asarray(shifts) / np.where(valid, dz, 1.)
    return np.where(valid | (np.asarray(shifts) == 0), lam, np.nan)


def geometry(d, delta):
    delta = np.asarray(delta, dtype=float)
    centers = d['centers'].astype(float)
    if delta.shape != (len(centers),) or not np.isfinite(delta).all():
        raise ValueError('One finite, signed world-height delta per Gaussian required')
    ids = np.flatnonzero(delta)
    lam = np.ones(len(delta))
    lam[ids] = ratios(d, ids, delta[ids])
    h = centers[ids, 2] + delta[ids]
    if not (np.isfinite(lam).all() and np.all(lam > 0) and np.all(d['z'][ids] > 0)
            and np.all((h >= 700) & (h <= 850))):
        raise ValueError('Invalid move')
    origin = d['target_c2w'][:3, 3].astype(float)
    centers[ids] = origin + (centers[ids] - origin)*lam[ids, None]
    return centers, d['scales'] * lam[:, None], d['z'] * lam


def render(d, delta):
    """Use invariant target kernels, re-sort along camera z, composite and return dominant Z."""
    centers, scales, z = geometry(d, delta)
    hw = tuple(d['bg'].shape[-2:])
    n = int(np.prod(hw))
    p, g = d['pixel'], d['splat']
    rank = np.lexsort((g, z[g], p))
    p, g, a = p[rank], g[rank], d['alpha'][rank].astype(float)
    prefix = np.r_[0., np.cumsum(np.log1p(-a))]
    counts = np.bincount(p, minlength=n)
    start = counts.cumsum() - counts
    wt = a * np.exp(prefix[:-1] - prefix[start[p]])
    coverage = np.bincount(p, weights=wt, minlength=n).clip(0, 1)
    rgb = np.stack([np.bincount(p, weights=wt*c, minlength=n) for c in d['rgb'][g].T])
    rgb += (1.-coverage) * d['bg'].reshape(3, n)
    peak = np.zeros(n)
    np.maximum.at(peak, p, wt)
    winner = np.flatnonzero(peak[p] == wt)
    dominant = np.full(n, -1, dtype=int)
    dominant[p[winner]] = g[winner]
    h = np.full(n, np.nan)
    ok = dominant >= 0
    h[ok] = centers[dominant[ok], 2]
    return dict(rgb=rgb.reshape(3,*hw).astype(np.float32), height=h.reshape(hw),
                ids=dominant.reshape(hw), centers=centers, scales=scales, z=z)


def accept(d, ids, scores, valid, tau=0.):
    """Stable priority, no forced edits, no two accepted splats share a target ray."""
    if tau < 0 or not np.isfinite(tau) or scores.shape != valid.shape or scores.shape != (len(ids), len(SHIFTS)):
        raise ValueError('Candidate score/validity shape or threshold')
    delta = np.zeros(len(d['centers']), dtype=float)
    if not len(ids):
        return delta
    values = np.where(valid & np.isfinite(scores), scores, -np.inf)
    values[:, 0] = 0.
    best = values.argmax(1)
    rows = np.arange(len(ids))
    gain = values[rows, best]
    twin = np.where(best == 0, 0, np.where(best % 2, best+1, best-1))
    use = (gain > tau) & (values[rows, twin] < gain)
    # Sort just the incidences for splats to be considered, never form an NxN mask.
    take = np.zeros(len(delta), dtype=bool)
    take[ids[use]] = True
    mask = take[d['splat']]
    g, p = d['splat'][mask], d['pixel'][mask]
    order = np.argsort(g)
    p = p[order]
    offsets = np.r_[0, np.bincount(g, minlength=len(delta)).cumsum()]
    used = np.zeros(d['bg'].shape[-2] * d['bg'].shape[-1], dtype=bool)
    for row in np.argsort(-gain, kind='stable'):
        if not use[row]:
            continue
        i = ids[row]
        footprint = p[offsets[i]:offsets[i+1]]
        if len(footprint) and not used[footprint].any():
            delta[i] = SHIFTS[best[row]]
            used[footprint] = True
    return delta
