"""Training-only targets for the symmetric common-error head. No optimization.

The old per-query features and matching linked examples are reused.  For
missing examples we build linked shifts in BOTH directions, without the
old lower-only texture gate.  Neither the action nor the labels are features.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from geometry import D, HERE, OLD
from rays import features, source_table

OUT = HERE / 'risk_train'
TRAIN = OLD / 'cache' / 'train'
ROLE = HERE.parent / 'gs_pair_rank_20261214' / 'role' / 'train'
FIELDS = 'centers target_c2w target_K images K c2w h inside pixel splat alpha z rgb scales params'.split()


def train_ids():
    ids = [r['sample_id'] for r in json.loads((OLD / 'train_ids.json').read_bytes())]
    if len(set(ids)) != 48 or len(ids) != 48 or any(Path(s).name != s for s in ids):
        raise ValueError('Invalid training manifest')
    return ids


def real_labels(pred, gt, valid):
    """2 = ignore; +1 / -1 = common high / low; 0 = reliable."""
    err = np.asarray(pred, dtype=float) - gt
    ok = valid & (gt >= 700) & (gt <= 850) & np.isfinite(err).all(0)
    sign = np.full(len(gt), 2, np.int8)
    sign[ok & (err > D).all(0)] = 1
    sign[ok & (err < -D).all(0)] = -1
    sign[ok & (np.abs(err) <= D/2).all(0)] = 0
    return sign


def edges(p, g, z, ratio):
    """Directed dependencies from adjacent splats on each target ray."""
    same = p[1:] == p[:-1]
    front, back = g[:-1][same], g[1:][same]
    if np.any(z[front] > z[back]):
        raise ValueError('Unsorted source ray')
    if ratio < 1:
        hit = ratio*z[back] <= z[front] + 1e-9
        return back[hit]*len(z) + front[hit]
    hit = ratio*z[front] >= z[back] - 1e-9
    return front[hit]*len(z) + back[hit]


def double_rays(d):
    """Extra FP64 adjacency for near ties, following the previous union audit."""
    C, K, T, params = (d[k].astype(float) for k in ('centers', 'target_K', 'target_c2w', 'params'))
    z = ((C - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T)[:, 2]
    size = np.maximum(z/np.sqrt(abs(K[0, 0]*K[1, 1])), 1.)
    scales = size[:, None] * np.exp(np.tanh(params[:, 3:6])) * [.55, .55, .25]
    (p, g, _, z), _, _ = source_table(C, K, T, params, scales)
    order = np.lexsort((g, z[g], p))
    return p[order], g[order], z


def linked(d, extra, ids, ratio):
    """Close the changed set under all order constraints, keeping target kernels."""
    n = len(d['z'])
    e0 = edges(d['pixel'], d['splat'], d['z'].astype(float), ratio)
    e1 = edges(*extra, ratio)
    a, b = np.divmod(np.union1d(e0, e1), n)
    graph = csr_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    masks = np.zeros((len(ids), n), bool)
    for j, seed in enumerate(ids):
        masks[j, breadth_first_order(graph, int(seed), directed=True, return_predecessors=False)] = True
    # No adjacent pair can swap: both shifted, both unchanged, or a safe gap.
    for j in range(0, len(ids), 32):
        m = masks[j:j+32]
        if (m[:, a] & ~m[:, b]).any():
            raise RuntimeError('Linked set is not order preserving')
    return masks


def moved_features(sid, d, extra, q, ids, pix, ratio):
    """Reuse verified lower pairs only when query, scale and closure agree."""
    masks = linked(d, extra, ids, ratio)
    x = np.empty((len(q), 52), np.float32)
    cached = np.zeros(len(q), bool)
    path = ROLE / (sid+'.npz')
    if ratio > 1 and path.is_file():
        with np.load(path) as old:
            if float(old['lam']) == ratio and len(old['idx']):
                _, a, b = np.intersect1d(q, old['idx'], return_indices=True)
                same = (ids[a] == old['seed'][b]) & (pix[a] == old['pix'][b])
                same &= (np.packbits(masks[a], axis=1) == old['packed'][2, b]).all(1)
                x[a[same]] = old['fake'][2, b[same]]
                cached[a[same]] = True
    if not cached.all():
        x[~cached] = features(d, ids[~cached], pix[~cached], ratio, masks[~cached])
    return x, cached, masks.sum(1)


def build_scene(sid):
    if sid not in train_ids():
        raise ValueError('Only manifest training scenes are permitted')
    with np.load(TRAIN / (sid+'.npz')) as f:
        d = {k: f[k] for k in FIELDS}
    h = d['h'].reshape(4, -1)
    with np.load(OLD / 'features' / 'train' / (sid+'.npz')) as f:
        w = f['w']
        q = np.flatnonzero(d['inside'].ravel() & (np.ptp(h[:3], axis=0) <= D/2) & (w > .2))
        q = q[np.argsort(-w[q], kind='stable')]
        ids, first = np.unique(f['ids'][q], return_index=True)
        q = q[first]
        pix = f['pix'][q]
        x = f['x'][q].astype(np.float32)
    # Select representatives before opening labels. Classify on the native grid;
    # pair ranking uses world Z at the actual full-resolution representative.
    with np.load(TRAIN / (sid+'_label.npz')) as lab:
        sign = real_labels(h[:, q], lab['gt'].ravel()[q], lab['valid'].ravel()[q])
        gt = lab['full'].ravel()[pix].astype(float)
        valid = lab['validfull'].ravel()[pix] & (gt >= 700) & (gt <= 850)
    keep = sign != 2
    data = dict(x=x[keep], y=(sign[keep] != 0).astype(np.float32), sign=sign[keep],
                cell=q[keep], seed=ids[keep])
    height = d['centers'][ids, 2].astype(float)
    origin = float(d['target_c2w'][2, 3])
    extra = double_rays(d) if len(ids) else None
    pairs = []
    for direction in (-1, 1):
        # Linked motion uses one ratio to preserve ordering between members.
        # At reference Z=750 this is exactly +/- one grid interval.
        ratio = 1 + direction * D / (750 - origin)
        shifted = origin + ratio*(height-origin)
        gap = abs(height-gt) - abs(shifted-gt)
        exact = abs(height-gt) - abs(height+direction*D-gt)
        m = valid & (abs(gap) >= .5) & (gap*exact > 0) & (shifted >= 700) & (shifted <= 850)
        if not m.any():
            continue
        after, reused, size = moved_features(sid, d, extra, q[m], ids[m], pix[m], ratio)
        win = gap[m] > 0
        pairs.append(dict(good=np.where(win[:, None], after, x[m]),
                          bad=np.where(win[:, None], x[m], after),
                          action=(direction*win).astype(np.int8), pair_seed=ids[m], pair_pixel=pix[m],
                          dz=shifted[m]-height[m], gap=gap[m], linked_size=size, reused=reused))
    if not pairs:
        return None
    data.update({k: np.concatenate([p[k] for p in pairs]) for k in pairs[0]})
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError('Non-finite training data for '+sid)
    return data


def build():
    OUT.mkdir(exist_ok=True)
    rows = []
    counts = {}
    for sid in train_ids():
        row = build_scene(sid)
        if row is None:
            counts[sid] = [0, 0]
            continue
        counts[sid] = [len(row['x']), len(row['good'])]
        row['scene'] = np.full(len(row['x']), sid)
        row['pair_scene'] = np.full(len(row['good']), sid)
        rows.append(row)
        print(sid, *counts[sid], flush=True)
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(OUT / 'risk.npz', **data)
    report = dict(scenes=counts, reused=int(data['reused'].sum()))
    for key in ('sign', 'action'):
        report[key] = {str(i): int((data[key] == i).sum()) for i in [-1, 0, 1]}
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(report['sign'], report['action'], report['reused'])


def load_risk_train():
    path = OUT / 'risk.npz'
    if not path.is_file():
        build()
    with np.load(path, allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    if not (set(data['scene']) | set(data['pair_scene'])) <= set(train_ids()):
        raise ValueError('Unexpected sample outside the training manifest')
    return data


if __name__ == '__main__':
    build()
