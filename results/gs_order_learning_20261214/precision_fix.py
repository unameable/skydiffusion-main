"""Post-hoc robustness check only. No training masks, checkpoints or features are changed.

For every original training seed, compare the exact recorded D membership to
the closure under both the cached FP32 and re-rendered FP64 order constraints.
Re-render the union closure and the original in FP64. Reuse a render only when
the two masks are bitwise equal. No ground truth is read.
"""
import os
import sys
sys.dont_write_bytecode = True
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from audit_rgb import HERE, model, render, order_changes, rgb_changes, np, torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order


def initialize():
    global HEAD
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    HEAD = model()


def dependencies(pixel, splat, z, lam):
    """Same directed dependence and 1e-9 buffer as augment.adjacency."""
    ok = pixel[1:] == pixel[:-1]
    front, back = splat[:-1][ok], splat[1:][ok]
    assert (z[back] >= z[front]).all()
    hit = lam * z[back] <= z[front] + 1e-9
    return np.unique(back[hit] * len(z) + front[hit])


def closure(n, codes, seeds):
    back, front = divmod(codes, n)
    graph = csr_matrix((np.ones(len(codes), np.int8), (back, front)), shape=(n, n))
    ans = np.zeros((len(seeds), n), bool)
    for i, s in enumerate(seeds):
        ids = breadth_first_order(graph, int(s), directed=True, return_predecessors=False)
        ans[i, ids] = True
    return ans


def write_edges(sid):
    with np.load(HERE / 'cache/train' / (sid + '.npz')) as d:
        C, P, rgb, T, K, bg = [torch.from_numpy(d[k]).double() for k in
                                ('centers', 'params', 'rgb', 'target_c2w', 'target_K', 'bg')]
    with np.load(HERE / 'pairs' / (sid + '.npz')) as pair:
        lam = float(pair['lam'])
    base = render(HEAD, C, P, (rgb, T[:3, :3], T[:3, 3], K, bg, False))
    codes = dependencies(base['pixel'].numpy(), base['splat'].numpy(), base['z'].numpy(), lam)
    a, b = divmod(codes, len(C))
    path = HERE / 'precision_edges' / (sid + '.npz')
    if not path.exists():
        np.savez_compressed(path, a=a, b=b)
    with np.load(path) as f:
        assert np.array_equal(f['a'], a) and np.array_equal(f['b'], b)
    return len(a)


def check_scene(sid, expected):
    with np.load(HERE / 'pairs' / (sid + '.npz')) as pair:
        n, lam, seeds = int(pair['n']), float(pair['lam']), pair['seed']
        assert seeds.tolist() == expected
        original = np.unpackbits(pair['packed'][2], axis=1, count=n).astype(bool)
    with np.load(HERE / 'cache/train' / (sid + '.npz')) as d:
        C, P, rgb, T, K, bg = [torch.from_numpy(d[k]).double() for k in
                                ('centers', 'params', 'rgb', 'target_c2w', 'target_K', 'bg')]
        z32 = d['z'].astype(float)
        codes32 = dependencies(d['pixel'], d['splat'], z32, lam)
    assert np.array_equal(closure(n, codes32, seeds), original)
    O = T[:3, 3]
    args = (rgb, T[:3, :3], O, K, bg, False)
    base = render(HEAD, C, P, args)
    z64 = base['z'].numpy()
    codes64 = dependencies(base['pixel'].numpy(), base['splat'].numpy(), z64, lam)
    with np.load(HERE / 'precision_edges' / (sid + '.npz')) as f:
        assert np.array_equal(codes64, f['a'] * n + f['b'])
    combined = np.union1d(codes32, codes64)
    updated = closure(n, combined, seeds)
    assert not (original & ~updated).any()
    back, front = divmod(combined, n)
    assert not (updated[:, back] & ~updated[:, front]).any()
    focal = (K[0, 0] * K[1, 1]).abs().sqrt().clamp_min(1e-6)

    def replay(mask):
        m = torch.from_numpy(mask)
        moved, params = C.clone(), P.clone()
        moved[m] = O + lam * (C[m] - O)
        size = ((lam * base['z'][m]).clamp_min(1e-6) / focal).clamp_min(HEAD.voxel_size)
        adj = P[m, 3:6].tanh() + (lam * base['size'][m] / size).log()[:, None]
        if float(adj.abs().max()) >= 1:
            raise ValueError(f'Scale out of range for {sid}')
        params[m, 3:6] = torch.atanh(adj)
        shifted = render(HEAD, moved, params, args)
        order, footprint = order_changes(base, shifted)
        changed, max255 = rgb_changes(base['rgb'], shifted['rgb'])
        max_alpha = float((base['alpha'] - shifted['alpha']).abs().max())
        max_uv = float((base['uv'] - shifted['uv']).abs().max())
        max_cov = float((base['cov'] - shifted['cov']).abs().max())
        return dict(order_pixels=order, footprint_pixels=footprint, changed_pixels_8bit=changed,
                    rgb_max255=max255, alpha_max=max_alpha, uv_max=max_uv, cov_max=max_cov)

    results = []
    for j, s in enumerate(seeds):
        old, new = original[j], updated[j]
        added = np.flatnonzero(new & ~old)
        crossings = old[back] & ~old[front]
        if len(added):
            idx = np.flatnonzero(crossings)[0]
            a, b = int(front[idx]), int(back[idx])
            example = dict(front=a, back=b, front_z32=z32[a], back_z32=z32[b],
                           front_z64=z64[a], back_z64=z64[b])
        else:
            example = {k: '' for k in ('front', 'back', 'front_z32', 'back_z32', 'front_z64', 'back_z64')}
        fixed = replay(new)
        before = replay(old) if len(added) else fixed
        results.append(dict(sid=sid, index=j, seed=int(s), lam=lam, total_pixels=int(bg[0].numel()),
                            original_size=int(old.sum()), updated_size=int(new.sum()),
                            added=len(added), added_ids=' '.join(map(str, added)),
                            original_crossings=int(crossings.sum()), updated_crossings=0,
                            **example, **{'old_' + k: v for k, v in before.items()},
                            **{'new_' + k: v for k, v in fixed.items()}))
    return results


def main():
    start = time.perf_counter()
    grouped = defaultdict(list)
    with (HERE / 'paired_audit.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            grouped[row['sid']].append(int(row['seed']))
    assert set(grouped) == {p.stem for p in (HERE / 'pairs').glob('*.npz')}
    results = []
    print('Post-hoc union of FP32/FP64 constraints, CPU double replay, no retraining.',
          len(grouped), 'scenes', sum(map(len, grouped.values())), 'seeds', flush=True)
    (HERE / 'precision_edges').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3, initializer=initialize) as pool:
        counts = list(pool.map(write_edges, sorted(grouped)))
        print('FP64 edges written', len(counts), 'scenes', sum(counts), 'edges', flush=True)
        jobs = [pool.submit(check_scene, sid, group) for sid, group in grouped.items()]
        for task in as_completed(jobs):
            rows = task.result()
            results.extend(rows)
            print(rows[0]['sid'], 'seeds', len(rows), 'expanded', sum(r['added'] > 0 for r in rows),
                  'cumulative', len(results), 'seconds', round(time.perf_counter() - start, 1), flush=True)
    results.sort(key=lambda r: (r['sid'], r['index']))
    first = {r['sid']: r for r in results if r['index'] == 0}
    with (HERE / 'audit_rgb.csv').open(encoding='utf8', newline='') as fp:
        for row in csv.DictReader(fp):
            if row['arm'] == 'D':
                match = first[row['sid']]
                assert int(row['seed']) == match['seed']
                for k in ('order_pixels', 'changed_pixels_8bit', 'footprint_pixels'):
                    assert int(row[k]) == match['old_' + k]
    with (HERE / 'precision_fix.csv').open('w', encoding='utf8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Verified first-seed results against untouched audit_rgb.csv')
    for field in ('added', 'original_size', 'updated_size', 'total_pixels',
                  'original_crossings', 'updated_crossings'):
        v = np.asarray([r[field] for r in results])
        print(field, 'nonzero', np.count_nonzero(v), 'total', v.sum(), 'max', v.max())
    for version in ('old_', 'new_'):
        for name in ('order_pixels', 'footprint_pixels', 'changed_pixels_8bit', 'rgb_max255',
                     'alpha_max', 'uv_max', 'cov_max'):
            v = np.asarray([r[version + name] for r in results])
            print(version + name, 'nonzero', np.count_nonzero(v), 'total', v.sum(), 'max', v.max())
    for i, r in enumerate(results, start=2):
        if r['added'] or r['new_changed_pixels_8bit'] or r['new_order_pixels']:
            print('CSV', i, r['sid'], 'seed', r['seed'], 'members added', r['added'],
                  'order old/new', r['old_order_pixels'], r['new_order_pixels'],
                  'RGB8 pixels old/new', r['old_changed_pixels_8bit'], r['new_changed_pixels_8bit'],
                  'first missing predecessor/front, back', r['front'], r['back'],
                  'z32', r['front_z32'], r['back_z32'], 'z64', r['front_z64'], r['back_z64'])
    print('Elapsed seconds', round(time.perf_counter() - start, 2))


if __name__ == '__main__':
    with (HERE / 'precision_fix.log').open('w', encoding='utf8') as log:
        sys.stdout = log
        main()
        sys.stdout = sys.__stdout__
