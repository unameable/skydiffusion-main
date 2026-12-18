"""Independent CPU replay of the FIRST paired seed per training image.

No features, labels or new closures are computed here. The comparison is
float64 against float64. Cache-vs-base drift is reported in separate columns.
"""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'skydiffusion-main'
sys.path.insert(0, str(REPO))
import numpy as np
import torch
from bev.guided_voxel_gaussian import GuidedVoxelGaussian


def model():
    chk = json.loads((HERE / 'checkpoints.json').read_text(encoding='utf8'))
    for key in ('gauss', 'renderer'):
        filename, digest = chk[key]
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError('Checkpoint/source mismatch: ' + key)
    assert Path(chk['renderer'][0]).samefile(GuidedVoxelGaussian._rasterize.__code__.co_filename)
    state = torch.load(chk['gauss'][0], map_location='cpu', weights_only=False)
    head = GuidedVoxelGaussian(**state['config'])
    head.load_state_dict(state['model'])
    return head.double().eval().requires_grad_(False)


def render(head, centers, params, args):
    """Capture the actual sorted indices, footprints and sizes in the original renderer."""
    capture = {}
    def watch(frame, event, arg):
        if event == 'return' and frame.f_code is GuidedVoxelGaussian._rasterize.__code__:
            for key in ('pixel', 'splat', 'size', 'uv', 'z', 'cov', 'scales'):
                capture[key] = frame.f_locals[key]
    prior = sys.getprofile()
    sys.setprofile(watch)
    try:
        rgb, alpha, _ = head._rasterize(centers, params, *args)
    finally:
        sys.setprofile(prior)
    assert rgb.dtype == torch.float64 and torch.isfinite(rgb).all()
    capture.update(rgb=rgb, alpha=alpha)
    return capture


def order_changes(a, b):
    """Exact per-pixel sequence and membership comparison including empty rays."""
    if torch.equal(a['pixel'], b['pixel']) and torch.equal(a['splat'], b['splat']):
        return 0, 0
    hw = a['rgb'].shape[1] * a['rgb'].shape[2]
    counts = [np.bincount(d['pixel'].numpy(), minlength=hw) for d in (a, b)]
    width = max(x.max() for x in counts)
    tables = []
    for d, count in zip((a, b), counts):
        p = d['pixel'].numpy()
        ordinal = np.arange(len(p)) - (np.cumsum(count) - count)[p]
        table = np.full((hw, width), -1, dtype=np.int64)
        table[p, ordinal] = d['splat'].numpy()
        tables.append(table)
    x, y = tables
    changed = (x != y).any(1)
    footprint = (np.sort(x[changed], axis=1) != np.sort(y[changed], axis=1)).any(1)
    return int(changed.sum()), int(footprint.sum())


def rgb_changes(a, b):
    same = (a.clamp(0, 1) * 255).round() == (b.clamp(0, 1) * 255).round()
    return int((~same.all(0)).sum()), float((a - b).abs().max() * 255)


def check(head, sid, rows):
    with np.load(HERE / 'pairs' / (sid + '.npz')) as pair:
        assert pair['seed'].tolist() == [int(r['seed']) for r in rows]
        n, seed, lam = int(pair['n']), int(pair['seed'][0]), float(pair['lam'])
        masks = np.unpackbits(pair['packed'][:, 0], axis=1, count=n).astype(bool)
        cross = pair['cross'][:, 0]
    assert 0 < lam < 1 and masks[:, seed].all()
    assert masks.sum(1).tolist() == [1, int(rows[0]['size']), int(rows[0]['size'])]
    with np.load(HERE / 'cache/train' / (sid + '.npz')) as cache:
        C, P, rgb, T, K, bg = [torch.from_numpy(cache[k]).double() for k in
                                ('centers', 'params', 'rgb', 'target_c2w', 'target_K', 'bg')]
        cached = {k: torch.from_numpy(cache[k]) for k in ('pixel', 'splat', 'orig')}
    assert n == len(C)
    origin = T[:3, 3]
    args = (rgb, T[:3, :3], origin, K, bg, False)
    base = render(head, C, P, args)
    cache_order, cache_footprint = order_changes(base, cached)
    cache_changed, cache_max = rgb_changes(base['rgb'], cached['orig'].double())
    focal = (K[0, 0] * K[1, 1]).abs().sqrt().clamp_min(1e-6)
    for arm, mask, num in zip('BCD', masks, cross):
        assert int(num) == int(rows[0][arm + '_cross'])
        m = torch.from_numpy(mask)
        moved, params = C.clone(), P.clone()
        moved[m] = origin + lam * (C[m] - origin)
        # Undo the renderer's depth-dependent nominal size before atanh.
        new_size = ((lam * base['z'][m]).clamp_min(1e-6) / focal).clamp_min(head.voxel_size)
        adj = P[m, 3:6].tanh() + (lam * base['size'][m] / new_size).log()[:, None]
        if float(adj.abs().max()) >= 1:
            raise ValueError(f'Scale out of range for {sid} {arm}')
        params[m, 3:6] = torch.atanh(adj)
        new = render(head, moved, params, args)
        changed, rgb_max = rgb_changes(base['rgb'], new['rgb'])
        order, footprint = order_changes(base, new)
        yield dict(sid=sid, seed=seed, arm=arm, size=int(m.sum()), lam=lam,
                   seed_dz=float(moved[seed, 2] - C[seed, 2]), cache_cross=int(num),
                   total_pixels=bg.shape[-1] * bg.shape[-2],
                   affected_pixels=len(torch.unique(base['pixel'][m[base['splat']]])),
                   changed_pixels_8bit=changed, same_rgb8=int(changed == 0), rgb_max255=rgb_max,
                   same_order=int(order == 0), order_pixels=order, footprint_pixels=footprint,
                   alpha_max=float((base['alpha'] - new['alpha']).abs().max()),
                   cov_max=float((base['cov'] - new['cov']).abs().max()),
                   uv_max=float((base['uv'] - new['uv']).abs().max()),
                   scale_max=float((new['scales'][m] - lam * base['scales'][m]).abs().max()),
                   cache32_order_pixels=cache_order, cache32_footprint_pixels=cache_footprint,
                   cache32_changed_pixels_8bit=cache_changed, cache32_rgb_max255=cache_max)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    grouped = defaultdict(list)
    with (HERE / 'paired_audit.csv').open(encoding='utf-8-sig', newline='') as fp:
        for row in csv.DictReader(fp):
            grouped[row['sid']].append(row)
    train = {s['sample_id'] for s in json.loads((HERE / 'train_ids.json').read_text())}
    assert set(grouped) == {p.stem for p in (HERE / 'pairs').glob('*.npz')} <= train
    print('train', len(train), 'with seeds', len(grouped), 'no seed', sorted(train - set(grouped)),
          'pairs', sum(map(len, grouped.values())), 'cpu float64', sys.executable, torch.__version__)
    head = model()
    results = []
    for sid, rows in sorted(grouped.items()):
        part = list(check(head, sid, rows))
        results.extend(part)
        print(sid, 'BCD (8bit changed pixels, order changes, max RGB x255)',
              [(r['changed_pixels_8bit'], r['order_pixels'], r['rgb_max255']) for r in part],
              flush=True)
    with (HERE / 'audit_rgb.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for arm in 'BCD':
        rows = [r for r in results if r['arm'] == arm]
        print(arm, 'scenes', len(rows))
        for col in ('same_rgb8', 'same_order', 'changed_pixels_8bit', 'order_pixels',
                    'footprint_pixels', 'total_pixels', 'affected_pixels', 'rgb_max255',
                    'alpha_max', 'cov_max', 'uv_max', 'scale_max', 'cache32_order_pixels',
                    'cache32_footprint_pixels', 'cache32_changed_pixels_8bit', 'cache32_rgb_max255'):
            v = np.asarray([r[col] for r in rows])
            print(col, 'nonzero', np.count_nonzero(v), 'sum', v.sum(), 'max', v.max())


if __name__ == '__main__':
    with (HERE / 'audit_rgb.log').open('w', encoding='utf8') as log:
        sys.stdout = log
        main()
        sys.stdout = sys.__stdout__
