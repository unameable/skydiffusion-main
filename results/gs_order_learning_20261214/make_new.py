"""Freeze two WHU pose-only extensions without looking at RGB or depth content.

The first 20 poses in each area reproduce the historical manifest. The next
40 use fresh frame IDs. Land footprints can still overlap within each area.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'skydiffusion-main'
ROOT = Path(r'G:\datasets\WHU_OMVS\test\test')
OLD = {
    'area2': (ROOT.parents[1] / 'geometry_validation_20_20261020/manifest.json',
              '34e6192e8985f0d36941ef404e66d59b2c7431f411ef141196e7b7c3f66421ef'),
    'area3': (REPO / 'data_splits/area3_final_20/manifest.json',
              '7258e8d95712d7e4693ec0e3d2d3c895c0a436bfaeb50d75fe2d17a3a5d79f12'),
}
sys.path.insert(0, str(REPO / 'tools'))
import numpy as np
from check_bev_geometry import choose_sources, spread_targets
from bev.dataset import AREA_SPLITS, read_records, read_camera, WHUOMVSDataset


def info_rows(path):
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip() and not line.startswith('#'):
            yield line.split()


def pose_index(base):
    intrinsics, resolutions, cams, sizes = {}, {}, {}, {}
    for line in info_rows(base / 'info/camera_info.txt'):
        cid, w, h, _, fx, fy, cx, cy = map(float, line[:8])
        intrinsics[int(cid)] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        resolutions[int(cid)] = (int(h), int(w))
    for line in info_rows(base / 'info/image_info.txt'):
        i, cid = map(int, line[:2])
        pose = np.eye(4)
        pose[:3, :3] = np.array(line[2:11], float).reshape(3, 3) @ np.diag([1, -1, -1])
        pose[:3, 3] = np.array(line[11:14], float)
        cams[i] = intrinsics[cid], pose
        sizes[i] = resolutions[cid]
    return cams, sizes


def verify_files(base, record, cam):
    rel = Path(record['name'])
    for folder, ext in [('images', '.png'), ('cams', '.txt'), ('depths', '.exr')]:
        path = base / folder / rel.with_suffix(ext)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    for actual, indexed in zip(read_camera(base / 'cams' / rel.with_suffix('.txt')), cam):
        np.testing.assert_allclose(actual, indexed, rtol=0, atol=2e-5)


def build(area):
    base = ROOT / area
    old_path, sha = OLD[area]
    raw = old_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f'Changed historical manifest for {area}')
    old = json.loads(raw)['samples']
    records = read_records(base)
    cams, sizes = pose_index(base)
    nadir = sorted(i for i, rec in records.items() if rec['camera_id'] == 3)
    oblique = sorted(set(records) - set(nadir))
    xy = np.array([cams[i][1][:2, 3] for i in nadir])
    targets = spread_targets(nadir, xy, 60)
    if targets[:20] != [s['target']['id'] for s in old]:
        raise ValueError('Historical target order does not match')
    used = {f['id'] for s in old for f in [s['target'], *s['sources']]}
    names = {f['name'] for s in old for f in [s['target'], *s['sources']]}
    previous_count = len(used)
    samples = []
    for t in targets[20:]:
        chosen, coverage = choose_sources(t, [i for i in oblique if i not in used],
                                           records, cams, sizes, 3, 750)
        if len(chosen) != 3:
            raise ValueError(f'Insufficient views for {area} {t}')
        for i in [t, *chosen]:
            if i in used or records[i]['name'] in names:
                raise ValueError(f'Reused frame {area} {i}')
            used.add(i)
            names.add(records[i]['name'])
            verify_files(base, records[i], cams[i])
        samples.append(dict(sample_id=f'{area}_{t:04d}', area=area, target=records[t],
                            target_hw=list(sizes[t]), sources=[records[i] for i in chosen],
                            source_plane_coverage=coverage))
    if len(samples) != 40 or len(used) - previous_count != 160:
        raise ValueError(f'Unexpected frame count for {area}')
    selection = dict(method='pose_plane_greedy', plane_height=750,
                     uses_target_rgb=False, uses_gt_depth=False, uses_official_pairs=False,
                     target_sampling='farthest_point_xy', ranks_one_based=[21, 60],
                     excludes_previous_frame_ids=True, excludes_repeated_frame_ids=True,
                     historical_manifest_sha256=sha, geographic_independence_guaranteed=False)
    manifest = dict(schema_version=1, split=AREA_SPLITS[area], selection=selection,
                    camera_convention='OpenCV c2w, x-right y-down z-forward; original unit retained',
                    samples=samples)
    return (json.dumps(manifest, indent=2, allow_nan=False) + '\n').encode('utf-8')


if __name__ == '__main__':
    for area in OLD:
        content = build(area)
        path = HERE / f'new{area[-1]}.json'
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(f'Refusing to change frozen manifest {path}')
        else:
            path.write_bytes(content)
        ds = WHUOMVSDataset(ROOT, path, AREA_SPLITS[area], False, (96, 192), 3)
        print(path.name, len(ds), 'samples, 160 unique frames, 480 files checked, SHA-256',
              hashlib.sha256(content).hexdigest(), flush=True)
