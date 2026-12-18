"""Image-only ray observations for independent, signed single-Gaussian trials."""
import numpy as np

from geometry import D, ratios
import rays  # The existing 96 × 192 renderer, on the path set by geometry.


def _trial_rays(table, ids, pixels, moved_z, colors, image=None, new_hits=None):
    """Gather just the neighbors of each query, giving each trial a private ray.

    Target alpha stays fixed. In a source view, replace the original splat
    by its new contribution at the candidate's projected center. Reusing the
    same real pixel for multiple trials must never combine their changes.
    """
    p, g, a, z, _ = table
    q = np.arange(len(ids))
    start = np.searchsorted(p, pixels)
    count = np.searchsorted(p, pixels, side='right') - start
    row = np.repeat(q, count)
    col = start[row] + np.arange(len(row)) - (count.cumsum() - count)[row]
    own = g[col] == ids[row]
    if image is None:
        index, alpha = g[col], a[col]
        depth = np.where(own, moved_z[row], z[col])
    else:
        hit, value = new_hits
        col = col[~own]
        row = np.r_[row[~own], hit]
        index = np.r_[g[col], ids[hit]]
        alpha = np.r_[a[col], value]
        depth = np.r_[z[col], moved_z[hit]]
        image = image.reshape(3, -1)[:, np.maximum(0, pixels)]
    order = np.lexsort((index, depth, row))
    packed = (row[order], index[order], alpha[order], depth[order], None)
    return rays.sample_ray(packed, ids, q, None, colors, image)


def _pixels(uv):
    u, v = np.rint(uv).astype(int).T
    ok = (u >= 0) & (u < rays.W) & (v >= 0) & (v < rays.H)
    return np.where(ok, u + v*rays.W, -1)


def _pack(target, obs, patches, good, *, common=False):
    """Pack 10 target, 3 × 13 source and 3 texture channels per trial."""
    if common:
        # Both sides must use the same source subset. Missing views should
        # neither dilute the mean nor set the minimum to zero.
        mask = good[..., None]
        count = mask.sum(axis=-2)
        mean = np.where(mask, obs, 0.).sum(axis=-2) / np.maximum(count, 1)
        low = np.where(mask, obs, np.inf).min(axis=-2)
        high = np.where(mask, obs, -np.inf).max(axis=-2)
        low[count[..., 0] == 0] = high[count[..., 0] == 0] = 0.
    else:
        mean, low, high = obs.mean(axis=-2), obs.min(axis=-2), obs.max(axis=-2)
    pairs = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        value = (patches[..., a, :] * patches[..., b, :]).sum(axis=-1)
        pairs.append(np.where(good[..., a] & good[..., b], value, -1.1))
    return np.concatenate([target, mean, low, high, np.stack(pairs, axis=-1)], axis=-1)


def extract(d, ids, pixels, shifts, *, paired=False):
    """Return M × K × 52 observations and M × K validity, starting at rest.

    With paired=True also return M × K × 105 scorer inputs. The raw observations
    retain the historical risk head's ordering. For the scorer, compare matching
    views and align ZNCC pairs by the original ordering before subtraction.
    No labels or train-only visibility data are accessed.
    """
    ids = np.asarray(ids, dtype=int)
    pixels = np.asarray(pixels, dtype=int)
    shifts = np.asarray(shifts, dtype=float)
    if ids.ndim != 1 or pixels.shape != ids.shape:
        raise ValueError('Expected one representative target pixel per ID')
    if shifts.ndim != 1 or not shifts.size or shifts[0] != 0. or not np.isfinite(shifts).all():
        raise ValueError('First trial must be the original, all shifts finite')
    m, k = len(ids), len(shifts)
    if not m:
        out = np.zeros((0, k, 52), np.float32), np.zeros((0, k), bool)
        return out + (np.zeros((0, k, 105), np.float32),) if paired else out
    centers = d['centers'].astype(float)
    scales = d['scales'].astype(float)
    params = d['params'].astype(float)
    colors = d['rgb'].astype(float)
    z = d['z'].astype(float)
    origin = d['target_c2w'][:3, 3].astype(float)
    if np.any((ids < 0) | (ids >= len(centers))) or np.any((pixels < 0) | (pixels >= rays.H*rays.W)):
        raise ValueError('Invalid representative ID or target pixel')
    if d['images'].shape != (3, 3, rays.H, rays.W):
        raise ValueError('Expected three 96 × 192 RGB views')
    lam = ratios(d, ids[:, None], shifts[None, :])
    heights = centers[ids, 2, None] + shifts
    valid = np.isfinite(lam) & (lam > 0) & (z[ids, None] > 0) & (heights >= 700) & (heights <= 850)
    lam = np.where(valid, lam, 1.)
    # Flatten only the nonzero trials. No query × scene-sized Gaussian masks.
    moved_id = np.repeat(ids, k-1)
    multiplier = lam[:, 1:].ravel()
    moved = origin + multiplier[:, None]*(centers[moved_id] - origin)
    sizes = scales[moved_id]*multiplier[:, None]
    table = rays.sorted_table((d['pixel'], d['splat'], d['alpha'], z))
    target = np.empty((m, k, 10))
    target[:, 0] = rays.sample_ray(table, ids, pixels, None, colors)
    if k > 1:
        trial = _trial_rays(table, moved_id, np.repeat(pixels, k-1), z[moved_id]*multiplier, colors)
        target[:, 1:] = trial.reshape(m, k-1, 10)
    obs = np.empty((m, k, 3, 13))
    patches = np.empty((m, k, 3, 9), dtype=d['images'].dtype)
    good = np.empty((m, k, 3), dtype=bool)
    for v, (K, T, img) in enumerate(zip(d['K'].astype(float), d['c2w'].astype(float), d['images'])):
        source, uv, J = rays.source_table(centers, K, T, params, scales)
        table = rays.sorted_table(source)
        obs[:, 0, v] = rays.sample_ray(table, ids, _pixels(uv[ids]), None, colors, img)
        patches[:, 0, v], ok = rays.patches(uv[ids], J[ids], img)
        good[:, 0, v] = ok & (source[3][ids] > 1e-6)
        if k == 1:
            continue
        changed, uv, J = rays.source_table(moved, K, T, params[moved_id], sizes)
        p, g, alpha, depth = changed
        q = _pixels(uv)
        center_hit = p == q[g]
        new_hits = g[center_hit], alpha[center_hit]
        trial = _trial_rays(table, moved_id, q, depth, colors, img, new_hits)
        obs[:, 1:, v] = trial.reshape(m, k-1, 13)
        patch, ok = rays.patches(uv, J, img)
        patches[:, 1:, v] = patch.reshape(m, k-1, 9)
        good[:, 1:, v] = (ok & (depth > 1e-6)).reshape(m, k-1)
    shared = good & good[:, :1]
    valid &= shared.sum(axis=-1) >= 2
    valid[:, 0] = True
    raw = _pack(target, obs, patches, good).astype(np.float32)
    raw[..., -3:].sort(axis=-1)
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite ray observations')
    if not paired:
        return raw, valid
    ref = _pack(np.broadcast_to(target[:, :1], target.shape), obs[:, :1], patches[:, :1], shared, common=True)
    alt = _pack(target, obs, patches, shared, common=True)
    order = np.argsort(ref[..., -3:], axis=-1, kind='stable')
    for arr in (ref, alt):
        arr[..., -3:] = np.take_along_axis(arr[..., -3:], order, axis=-1)
    x = np.empty((m, k, 105), np.float32)
    x[..., :52] = ref
    x[..., 52:104] = alt - ref
    x[..., 104] = shifts/D
    x[~valid] = 0.
    return raw, valid, x
