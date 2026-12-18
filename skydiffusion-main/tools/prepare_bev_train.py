"""Prepare spatially spread training samples using camera-only view selection."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import read_records, read_camera, load_frame
from bev.geometry import unproject, warp_rgb, fuse_projections, projection_metrics
from check_bev_geometry import spread_targets, choose_sources, contact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-area', type=int, default=16)
    p.add_argument('--plane-height', type=float, default=750)
    args = p.parse_args()
    if args.output.exists() or args.per_area < 1:
        p.error('Use a new output directory and a positive sample count')
    args.output.mkdir(parents=True)
    manifest = {'schema_version': 1, 'split': 'train', 'samples': [],
                'selection': {'method': 'pose_plane_greedy', 'plane_height': args.plane_height,
                              'uses_target_rgb': False, 'uses_gt_depth': False,
                              'uses_official_pairs': False, 'target_sampling': 'farthest_point_xy'}}
    report = {'areas': {}, 'failures': [], 'geometry_samples': []}
    depth_values, heights = [], []
    for area in ['area1', 'area4', 'area5', 'area6']:
        base = args.root / area
        records = read_records(base)
        cameras, sizes = {}, {}
        # Read aggregated calibration for selection, avoiding tens of thousands
        # of random HDD reads. Validate selected records against per-image files.
        camera_specs = {}
        for line in (base / 'info/camera_info.txt').read_text().splitlines():
            if not line.strip() or line.startswith('#'): continue
            s = line.split(); fx, fy, cx, cy = map(float, s[4:8])
            camera_specs[int(s[0])] = (np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]), (int(s[2]),int(s[1])))
        for line in (base / 'info/image_info.txt').read_text().splitlines():
            if not line.strip() or line.startswith('#'): continue
            s=line.split(); rid=int(s[0]); camera_id=int(s[1]); T=np.eye(4)
            T[:3,:3]=np.array(list(map(float,s[2:11]))).reshape(3,3) @ np.diag([1,-1,-1])
            T[:3,3]=list(map(float,s[11:14])); K,hw=camera_specs[camera_id]
            cameras[rid]=(K,T);sizes[rid]=hw
        print(area, 'records', len(records), flush=True)
        targets = sorted(i for i, r in records.items() if r['camera_id'] == 3)
        targets = spread_targets(targets, np.array([cameras[i][1][:2, 3] for i in targets]), args.per_area)
        source_ids = sorted(i for i, r in records.items() if r['camera_id'] != 3)
        count = 0
        for j, rid in enumerate(targets):
            sources, scores = choose_sources(rid, source_ids, records, cameras, sizes, 3, args.plane_height)
            if len(sources) != 3:
                report['failures'].append({'area': area, 'target_id': rid, 'available_sources': len(sources)})
                continue
            sample_id = '{}_{:04d}'.format(area, rid)
            for sid in [rid]+sources:
                name=Path(records[sid]['name'])
                for folder,ext in [('images','.png'),('cams','.txt'),('depths','.exr')]:
                    if not (base/folder/name.with_suffix(ext)).is_file(): raise FileNotFoundError(base/folder/name.with_suffix(ext))
                actual_K,actual_T=read_camera(base/'cams'/name.with_suffix('.txt'))
                if not np.allclose(actual_K,cameras[sid][0],atol=1e-4) or not np.allclose(actual_T,cameras[sid][1],atol=2e-4):
                    raise ValueError('Aggregated/per-image calibration mismatch: '+str(name))
                with Image.open(base/'images'/name) as im:
                    if sizes[sid]!=(im.height,im.width): raise ValueError('Image size mismatch')
            manifest['samples'].append({'sample_id': sample_id, 'area': area, 'target': records[rid],
                                        'sources': [records[i] for i in sources], 'target_hw': list(sizes[rid]),
                                        'source_plane_coverage': scores})
            # Only TRAIN depths are used to audit/configure global depth/height ranges.
            first = load_frame(base, records[sources[0]])
            world, valid = unproject(first['depth'], first['K'], first['c2w'])
            depth_values.append(first['depth'][valid][::32])
            heights.append(world[2, ::32])
            if j == 0:
                target = load_frame(base, records[rid])
                frames = [first] + [load_frame(base, records[i]) for i in sources[1:]]
                projections = [warp_rgb(f['rgb'], f['depth'], f['K'], f['c2w'], target['K'], target['c2w'], sizes[rid]) for f in frames]
                rgb, z = fuse_projections(projections)
                report['geometry_samples'].append({'sample_id': sample_id, **projection_metrics(rgb, z, target['rgb'], target['depth'], 1.)})
                contact(args.output / (sample_id + '.jpg'), [('Target ' + sample_id, target['rgb'])] +
                        [('Source ' + str(sid), f['rgb']) for sid, f in zip(sources, frames)] + [('GT-depth projection', rgb)])
            count += 1
            print('selected', sample_id, j + 1, '/', len(targets), flush=True)
        report['areas'][area] = {'rgb_records': len(records), 'selected': count}
    if not manifest['samples']:
        raise RuntimeError('No training samples selected')
    report['training_source_depth_quantiles'] = dict(zip(['min', 'p01', 'p50', 'p99', 'max'], np.percentile(np.concatenate(depth_values), [0, 1, 50, 99, 100]).tolist()))
    report['training_world_height_quantiles'] = dict(zip(['min', 'p01', 'p50', 'p99', 'max'], np.percentile(np.concatenate(heights), [0, 1, 50, 99, 100]).tolist()))
    report['depth_audit_note'] = 'Every 32nd valid pixel of first source, selected training samples only. Quantiles are not exhaustive extrema.'
    (args.output / 'train_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (args.output / 'preparation.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
