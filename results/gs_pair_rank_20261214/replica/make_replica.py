"""Freeze ranks 181-220 per area using poses only, excluding all earlier frames."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parents[1]/'gs_order_learning_20261214'
sys.path[:0]=[str(PRIOR),str(HERE.parents[2]/'skydiffusion-main')]
from make_new import (OLD, ROOT, AREA_SPLITS, WHUOMVSDataset, read_records,
                      pose_index, choose_sources, spread_targets, verify_files)
from check_ids import MANIFESTS, Z, index, shared, footprint, compare

MANIFESTS = dict(MANIFESTS,extra2=PRIOR/'extra2.json',extra3=PRIOR/'extra3.json')
MANIFESTS.update(rank2=HERE.parent/'rank2.json',rank3=HERE.parent/'rank3.json')
ROLE = HERE.parent/'role'
MANIFESTS.update(role2=ROLE/'role2.json',role3=ROLE/'role3.json')
PREVIOUS_SHA = {
    'role2':'763d3dc1681145e2266608adbbf67325f94b296f462ec9afac27ba3fb5cd50bc',
    'role3':'f7319a65abf1f2f8dc87eb11549ff633dc03845dd2c94abfd8177ed2383c2988',
    'rank2':'3794a67137fd12ddd2dbeb48e18386467805fec52f2f095372407ba164d1ba04',
    'rank3':'decbfc8a8fe4994021794b2a086ae6b3ee3849c21b2beddb2de7f3e42e803336',
    'extra2':'7222e21e5c73c91be89d2ae87d9046923a04bb34648be76df31e9dc212fc956c',
    'extra3':'4b9456d963852329c6b4930eae4691c47b65e76aa1f5c56c4ba4e97adac02b70',
    'area2': OLD['area2'][1], 'area3': OLD['area3'][1],
    'new2': '9dbd354f130242cad00438f7570cf5d813393057d48f7ff9fb5f925d97033f3c',
    'new3': '4c965820f1ef30cc3c0b24cfa6bfb94cec71c32924af45e9dee9c988a3c8490b',
}


def freeze(path, data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f'Refusing to replace frozen file: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def build(area, earlier):
    base = ROOT / area
    records = read_records(base)
    cams, sizes = pose_index(base)
    nadir = sorted(i for i, f in records.items() if f['camera_id'] == 3)
    oblique = sorted(set(records) - set(nadir))
    xy = np.array([cams[i][1][:2, 3] for i in nadir])
    targets = spread_targets(nadir, xy, 220)
    if targets[:180] != [s['target']['id'] for s in earlier]:
        raise ValueError(f'First 180 target IDs do not reproduce prior sequence for {area}')
    used = {i for a, i in index(earlier, 'id')['all'] if a == area}
    names = {f for a, f in index(earlier, 'name')['all'] if a == area}
    canonical = {i: Path(r['name']).as_posix().casefold() for i, r in records.items()}
    fresh = lambda i: i not in used and canonical[i] not in names
    samples = []
    for t in targets[180:]:
        selected, coverage = choose_sources(t, [i for i in oblique if fresh(i)],
                                             records, cams, sizes, 3, Z)
        if len(selected) != 3:
            raise ValueError(f'Not enough new source views for {area} {t}')
        for i in (t, *selected):
            if not fresh(i):
                raise ValueError(f'Repeated source or target for {area} {i}')
            used.add(i)
            names.add(canonical[i])
            verify_files(base, records[i], cams[i])
        samples.append(dict(sample_id=f'{area}_{t:04d}', area=area, target=records[t],
                            target_hw=list(sizes[t]), sources=[records[i] for i in selected],
                            source_plane_coverage=coverage))
    assert len(samples) == 40
    assert len(index(samples, 'id')['all']) == len(index(samples, 'name')['all']) == 160
    selection = dict(method='pose_plane_greedy', plane_height=Z, uses_target_rgb=False,
                     uses_gt_depth=False, uses_official_pairs=False,
                     target_sampling='farthest_point_xy', ranks_one_based=[181, 220],
                     excludes_previous_frame_ids=True, excludes_repeated_frame_ids=True,
                     excludes_previous_names=True, excludes_repeated_names=True,
                     historical_manifest_sha256=PREVIOUS_SHA[area],
                     previous_extension_sha256=PREVIOUS_SHA['role' + area[-1]],
                     geographic_independence_guaranteed=False)
    return dict(schema_version=1, split=AREA_SPLITS[area], selection=selection,
                camera_convention='OpenCV c2w, x-right y-down z-forward; original unit retained',
                samples=samples)


def within(boxes):
    pairs = [compare({a: boxes[a]}, {b: boxes[b]})['max_iou']
             for a, b in combinations(boxes, 2)]
    overlap = [v for v in pairs if v['iou'] > 0]
    return dict(pairs=len(pairs), overlapping_pairs=len(overlap),
                targets_with_overlap=len({v[k] for v in overlap for k in ('old', 'new')}),
                max_iou=max(pairs, key=lambda v: v['iou']),
                nearest_centers=min(pairs, key=lambda v: v['distance']))


def main():
    data, sha, spatial = {}, {}, {}
    for key, path in MANIFESTS.items():
        raw = path.read_bytes()
        sha[key] = hashlib.sha256(raw).hexdigest()
        if key in PREVIOUS_SHA and sha[key] != PREVIOUS_SHA[key]:
            raise ValueError(f'Historical manifest hash mismatch: {key}')
        data[key] = json.loads(raw)['samples']
        if data[key] != json.loads(((ROLE if key.startswith('role') else HERE.parent if key.startswith('rank') else PRIOR) / f'{key}_ids.json').read_bytes()):
            raise ValueError(f'Historical cache metadata mismatch: {key}')
    for area in OLD:
        prev, extra_key, rank_key, role_key, key = [prefix + area[-1] for prefix in ('new','extra','rank','role','replica')]
        spec = build(area, data[area] + data[prev] + data[extra_key] + data[rank_key] + data[role_key])
        data[key] = spec['samples']
        path = HERE / f'{key}.json'
        sha[key] = freeze(path, spec)
        ds = WHUOMVSDataset(ROOT, path, AREA_SPLITS[area], False, (96, 192), 3)
        assert ds.samples == data[key]
        old, new, extra, rank, role, replica = ({s['sample_id']: footprint(s) for s in data[k]}
                           for k in (area, prev, extra_key, rank_key, role_key, key))
        spatial[area] = dict(versus_old=compare(old, replica), versus_new=compare(new, replica),
                             versus_extra=compare(extra, replica), versus_rank=compare(rank, replica),
                             versus_role=compare(role, replica),
                             versus_all_previous=compare({**old, **new, **extra, **rank, **role}, replica),
                             within_replica=within(replica))
        print(key, len(ds), 'triplets, 160 unique frames, 480 files checked, SHA-256', sha[key])
        for name, values in spatial[area].items():
            print(name, {k: v for k, v in values.items() if k != 'details'}, flush=True)
    ids = {k: index(v, 'id') for k, v in data.items()}
    names = {k: index(v, 'name') for k, v in data.items()}
    comparisons = {f'{a}_vs_{b}': dict(by_area_id=shared(ids[a], ids[b]),
                                       by_area_filename=shared(names[a], names[b]))
                   for a, b in combinations(data, 2)}
    clean = all(r['count'] == 0 for v in comparisons.values() for r in v.values())
    if not clean:
        raise ValueError('Frame reuse across manifests')
    report = dict(scope='Pose metadata only. No RGB or EXR content read. Replica validation ranks 181-220 per area.',
                  identity='Area-specific ID and casefolded normalized filename. Source and target roles checked.',
                  manifests={k: dict(sha256=sha[k], samples=len(v), unique_frames=len(ids[k]['all']),
                                     unique_names=len(names[k]['all'])) for k, v in data.items()},
                  cross_manifest=comparisons, no_cross_manifest_reuse=clean,
                  spatial_method=dict(plane_z=Z, extent='Target corner rays, horizontal-plane XY bounds.',
                                      overlap='Positive intersection of axis-aligned boxes, approximate only.',
                                      distance='Euclidean distance between bounding-box centers in scene units.',
                                      geographic_independence_guaranteed=False),
                  replica_target_footprints=spatial)
    print('Cross-manifest identity checks passed', len(comparisons), 'manifest pairs')
    print('replica_audit.json', freeze(HERE / 'replica_audit.json', report))


if __name__ == '__main__':
    main()
