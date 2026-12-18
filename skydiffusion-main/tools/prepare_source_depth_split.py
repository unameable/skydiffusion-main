"""Freeze a geometry-only spatial split inside training areas; never train a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset, read_camera, safe_relative
from bev.geometry import unproject


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def box_gap(a, b):
    """Euclidean separation between closed XY rectangles, zero if touching."""
    a, b = np.asarray(a), np.asarray(b)
    delta = np.maximum(np.maximum(a[:2]-b[2:], b[:2]-a[2:]), 0)
    return float(np.linalg.norm(delta))


def source_keys(sample):
    return {(sample['area'], s['name']) for s in sample['sources'][:3]}


def pair_gap(a, b, footprints):
    return min(box_gap(footprints[k]['xy_box'], footprints[j]['xy_box'])
               for k in source_keys(a) for j in source_keys(b))


def choose_partition(samples, footprints, holdout_count, gap):
    """Try contiguous extreme-X/Y blocks; keep the one retaining most training data.

    Only source footprint geometry and IDs enter selection, never model errors.
    All groups within the requested buffer of any holdout source go to buffer.
    """
    if not 0 < holdout_count < len(samples):
        raise ValueError('Holdout count must leave training candidates')
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError('Gap must be finite and positive')
    centers = {}
    for s in samples:
        boxes = np.array([footprints[k]['xy_box'] for k in source_keys(s)])
        centers[s['sample_id']] = (boxes[:, :2].min(0)+boxes[:, 2:].max(0))/2
    candidates = []
    for axis in (0, 1):
        for direction in (1, -1):
            ordered = sorted(samples, key=lambda s: (direction*centers[s['sample_id']][axis], s['sample_id']))
            holdout = ordered[:holdout_count]
            training, buffer = [], []
            held_keys = set().union(*(source_keys(s) for s in holdout))
            for s in ordered[holdout_count:]:
                safe = not source_keys(s) & held_keys and all(pair_gap(s, h, footprints) >= gap for h in holdout)
                (training if safe else buffer).append(s)
            candidates.append((training, holdout, buffer, dict(axis='xy'[axis], side='low' if direction==1 else 'high')))
    # Stable tie order: low X, high X, low Y, high Y. No performance tuning.
    best = max(candidates, key=lambda c: len(c[0]))
    if not best[0]:
        raise ValueError('No spatially separated training groups remain; expand data rather than weaken the gap')
    return best


def audit_partition(training, holdout, footprints, gap):
    pairs = []
    for t in training:
        for h in holdout:
            if t['area'] != h['area']:
                continue
            shared = sorted(source_keys(t) & source_keys(h))
            distance = pair_gap(t, h, footprints)
            if shared or distance < gap:
                raise ValueError('Train/holdout spatial or source-file leakage')
            pairs.append(dict(area=t['area'], train=t['sample_id'], holdout=h['sample_id'],
                              min_source_box_gap=distance, shared_source_files=shared))
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--holdout-per-area', type=int, default=4)
    p.add_argument('--gap', type=float, default=20., help='World XY units inherited from dataset, not assumed metres')
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a new output directory')
    if not np.isfinite(args.gap) or args.gap<=0:
        p.error('Gap must be finite and positive')
    dataset = WHUOMVSDataset(args.root, args.manifest, 'train', num_views=3)
    if len({s['sample_id'] for s in dataset.samples}) != len(dataset.samples):
        p.error('Duplicate sample IDs')
    areas = sorted({s['area'] for s in dataset.samples})
    if areas != ['area1','area4','area5','area6']:
        p.error('Require area1/4/5/6 only')
    footprints = {}
    for sample in dataset.samples:
        for rec in sample['sources'][:3]:
            key = (sample['area'], rec['name'])
            if key in footprints:
                continue
            relative = safe_relative(rec['name'])
            camera_path = args.root/sample['area']/'cams'/relative.with_suffix('.txt')
            depth_path = args.root/sample['area']/'depths'/relative.with_suffix('.exr')
            K, T = read_camera(camera_path)
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim != 2:
                raise ValueError('Unreadable depth: '+str(depth_path))
            world, valid = unproject(depth, K, T)
            # Refuse incomplete geometry rather than silently understate coverage.
            if not valid.all() or not np.isfinite(world).all():
                raise ValueError('Incomplete source depth footprint: '+str(depth_path))
            xy = world[:2]
            footprints[key] = dict(area=key[0], name=key[1], xy_box=[*xy.min(1).tolist(), *xy.max(1).tolist()],
                                   valid_pixels=int(valid.sum()), native_hw=list(depth.shape),
                                   camera_sha256=digest(camera_path), depth_sha256=digest(depth_path))
    training, holdout, buffer, selections = [], [], [], {}
    for area in areas:
        t,h,b,choice = choose_partition([s for s in dataset.samples if s['area']==area], footprints,
                                        args.holdout_per_area, args.gap)
        training.extend(t);holdout.extend(h);buffer.extend(b)
        selections[area] = dict(**choice, train=len(t), holdout=len(h), buffer=len(b))
    for samples in (training, holdout, buffer):
        samples.sort(key=lambda s: s['sample_id'])
    pairs = audit_partition(training, holdout, footprints, args.gap)
    partition_id = hashlib.sha256(json.dumps(dict(parent=digest(args.manifest),gap=args.gap,
        train=[s['sample_id'] for s in training],holdout=[s['sample_id'] for s in holdout],
        footprints=sorted(footprints.values(), key=lambda f:(f['area'],f['name']))),sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True)
    def manifest(role, samples, **extra):
        return dict(schema_version=1, split='train', samples=samples,
                    partition=dict(id=partition_id,role=role,gap=args.gap,parent_sha256=digest(args.manifest),**extra))
    train_path=args.output/'train_manifest.json'
    write_json(train_path, manifest('train',training))
    write_json(args.output/'holdout_manifest.json',manifest('holdout',holdout,expected_train_manifest_sha256=digest(train_path)))
    write_json(args.output/'buffer_manifest.json',manifest('buffer',buffer))
    report=dict(partition_id=partition_id,parent_manifest=str(args.manifest.resolve()),parent_sha256=digest(args.manifest),
        root=str(args.root.resolve()),source_code_sha256=digest(__file__),
        policy='4 extreme-XY candidates per area; choose maximum retained train count; no model performance used',
        geometry='Axis-aligned XY boxes of all valid native source depth points; no subsampling, no quantile clipping',
        gap=args.gap,gap_units='dataset world-coordinate units',
        labels_used_for='offline spatial partition only; no depth allowed as prediction input',
        depth_coverage_requirement='all native source pixels valid; fail otherwise',
        counts=dict(train=len(training),holdout=len(holdout),buffer=len(buffer)),areas=selections,
        minimum_cross_partition_gap=min(r['min_source_box_gap'] for r in pairs),
        shared_source_files=0,train_holdout_pairs=pairs,
        source_footprints=sorted(footprints.values(),key=lambda f:(f['area'],f['name'])),
        manifests_sha256={name:digest(args.output/name) for name in ('train_manifest.json','holdout_manifest.json','buffer_manifest.json')},
        limitations=['XY boxes are conservative envelopes of dataset-labelled visible surfaces, not proof of all scene content',
                     'Within-area holdout is for development; area3 remains final test',
                     'Start a fresh model; historical checkpoints may have seen holdout groups'])
    write_json(args.output/'split_report.json',report)
    print(json.dumps(dict(counts=report['counts'],areas=selections,minimum_gap=report['minimum_cross_partition_gap']),indent=2))


if __name__=='__main__':
    main()
