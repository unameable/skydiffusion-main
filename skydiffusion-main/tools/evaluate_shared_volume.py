"""Pair frozen single, post-decoder and shared-volume branches with the same guided model."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean
import sys

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import default_collate

from bev.baseline import SingleViewBEV
from bev.dataset import WHUOMVSDataset
from bev.local_reliability import extract_signals
from bev.output_blend_model import OutputBlendModel, SUPPORT_CHECKPOINT_KIND, support_weighted_predictions
from compare_bev_height import digest, preview, scores, to_image
from evaluate_area3_output_blend import CHECKPOINT, CHECKPOINT_SHA
from evaluate_height_consistency import save_json, target_rgb
from run_area3_final import MANIFEST, MANIFEST_SHA, ROOT, RUNS, WEIGHTS
from run_local_reliability import dataset, SHA


def load_baseline(device, overrides):
    if digest(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError(f'Frozen blend checkpoint changed: {CHECKPOINT}')
    frozen = torch.load(CHECKPOINT, map_location='cpu')
    frozen = dict(frozen, single_config=dict(frozen['single_config'], **overrides))
    return OutputBlendModel.from_state(frozen).to(device), frozen


def load_shared(path, device, frozen, overrides):
    trained = torch.load(path, map_location='cpu')
    contract = trained['contract']
    if (contract.get('num_views') != 3 or contract['model'].get('num_views') != 3
            or contract['image_hw'] != frozen['contract']['image_hw'] or trained['step'] < 1):
        raise ValueError('Expected a trained, three-view shared-volume checkpoint at the deployment resolution')
    run = json.loads((path.parent / 'run_config.json').read_text(encoding='utf-8'))
    if run['contract'] != contract:
        raise ValueError('Checkpoint and training run metadata disagree')
    experiment = dict(frozen, single_config=dict(contract['model'], **overrides), single_weights=trained['model'])
    shared = SingleViewBEV(**experiment['single_config'])
    shared.load_state_dict(experiment['single_weights'])
    return shared.requires_grad_(False).eval().to(device), experiment, run, trained['step']


def load_split(split):
    if split != 'area3':
        return dataset(split), SHA[split]
    if digest(MANIFEST) != MANIFEST_SHA:
        raise ValueError('Fixed Area3 manifest changed')
    return WHUOMVSDataset(ROOT, MANIFEST, 'test', False, (96, 192), 3), MANIFEST_SHA


def surface_suffix(config):
    rise = config.get('curve_rise')
    if rise is None:
        return ''
    return ' (flat)' if rise == 0 else ' (curve)'


@torch.inference_mode()
def evaluate(ds, baseline, shared, device, out, panels='benchmark'):
    out.mkdir()
    rows = []
    mask = torch.ones((1, *ds.image_hw), dtype=torch.bool)
    for i, rec in enumerate(ds.samples):
        inputs = {k: v.to(device) for k, v in default_collate([ds[i]])['inputs'].items()}
        guided, signals = extract_signals(inputs, baseline.guided)
        predictions = {'guided': guided}
        candidates = support_weighted_predictions(baseline.single, inputs)
        if shared is not None:
            candidates['shared'] = shared(inputs)['rgb']
        for name, branch in candidates.items():
            predictions[name] = branch
            predictions[name + '_fused'] = baseline.fuse_candidate(branch, guided, signals)['rgb']
        target = target_rgb(ds, rec)
        rgb = {name: tensor.cpu() for name, tensor in predictions.items()}
        metrics = {k: scores(pred, target, mask) for k, pred in rgb.items()}
        sid = rec['sample_id']
        pairs = [('support_ABC', 'A')]
        if shared is not None:
            pairs.extend([('shared', 'A'), ('shared', 'support_ABC')])
        deltas = {f'{a}{suffix}_minus_{b}{suffix}':
                  metrics[a + suffix]['psnr'] - metrics[b + suffix]['psnr']
                  for a, b in pairs for suffix in ('', '_fused')}
        rows.append(dict(sample_id=sid, source_ids=[s['id'] for s in rec['sources'][:3]],
                         scores=metrics, psnr_deltas_db=deltas))
        if panels == 'benchmark':
            panel_rows = []
            for suffix in ('', '_fused'):
                images = {label: to_image(rgb[label + suffix]) for label in ('A', 'support_ABC', 'shared')}
                images.update(guided=to_image(rgb['guided']), target=to_image(target))
                panel_rows.append((sid + (' fused' if suffix else ' branch'), images))
        else:
            method = 'support_ABC' if panels == 'support' else 'shared'
            one_tag = surface_suffix(baseline.single.config)
            three_tag = one_tag if panels == 'support' else surface_suffix(shared.config)
            images = {'single' + one_tag: to_image(rgb['A']), 'single + guided' + one_tag: to_image(rgb['A_fused']),
                      'three views' + three_tag: to_image(rgb[method]), 'three views + guided' + three_tag: to_image(rgb[method + '_fused']),
                      'target': to_image(target)}
            panel_rows = [(sid, images)]
        preview(out / (sid + '.png'), panel_rows, list(images), ds.image_hw)
    return rows


def summarize(rows):
    means = {}
    for name in rows[0]['scores']:
        means[name] = {}
        for metric in ('psnr', 'rgb_l1', 'gradient_cosine'):
            values = [r['scores'][name][metric] for r in rows if r['scores'][name][metric] is not None]
            means[name][metric] = mean(values) if values else None
    gains = {}
    for key in rows[0]['psnr_deltas_db']:
        deltas = [r['psnr_deltas_db'][key] for r in rows]
        gains[key] = dict(mean_db=mean(deltas), wins=sum(d > 0 for d in deltas),
                          losses=sum(d < 0 for d in deltas), ties=sum(d == 0 for d in deltas))
    return dict(count=len(rows), mean_image_metrics=means, paired_gains=gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Shared-volume bev_train.py last.pt (optional with --panels support).')
    parser.add_argument('--splits', nargs='+', choices=('area2', 'holdout', 'area3'),
                        default=['area2', 'holdout', 'area3'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--panels', choices=('benchmark', 'support', 'shared'), default='benchmark',
                        help='Use support or shared for a five-column single/three-view comparison with target.')
    parser.add_argument('--curve-rise', type=float, help='Apply a radial surface at inference: 0 for flat or 3 for the curved condition.')
    parser.add_argument('--curve-plane-z', type=float, help='Centre world height for --curve-rise (default: 750).')
    parser.add_argument('--output', type=Path, help='New output directory')
    args = parser.parse_args()
    if len(args.splits) != len(set(args.splits)):
        parser.error('Repeated split')
    if args.panels != 'support' and args.checkpoint is None:
        parser.error('--checkpoint is required for benchmark and shared panels')
    if args.curve_plane_z is not None and args.curve_rise is None:
        parser.error('--curve-plane-z requires --curve-rise')
    torch.set_num_threads(4)
    overrides = {}
    if args.curve_rise is not None:
        overrides = dict(curve_rise=args.curve_rise,
                         curve_plane_z=750. if args.curve_plane_z is None else args.curve_plane_z)
    baseline, frozen = load_baseline(args.device, overrides)
    shared = None
    if args.checkpoint is not None:
        train_path = args.checkpoint
        shared, packed, run, step = load_shared(train_path, args.device, frozen, overrides)
    else:
        train_path = RUNS / WEIGHTS['single'][0]
        run = json.loads((train_path.parent / 'run_config.json').read_text(encoding='utf-8'))
        step = run['args']['steps']
    out = args.output or RUNS / ('shared_volume_paired_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    method = 'support_ABC' if args.panels == 'support' else 'shared'
    if method == 'support_ABC':
        packed = dict(frozen, kind=SUPPORT_CHECKPOINT_KIND)
    export = out / ('support_output_blend.pt' if method == 'support_ABC' else 'shared_output_blend.pt')
    torch.save(packed, export)
    configs = {'A': baseline.single.config, 'support_ABC': baseline.single.config}
    if shared is not None:
        configs['shared'] = shared.config
    report = dict(train_checkpoint=str(train_path.resolve()), step=step, device=args.device, panels=args.panels,
                  inference_curve_rise=args.curve_rise, inference_curve_plane_z=overrides.get('curve_plane_z'),
                  effective_model_configs=configs, exported_method=method,
                  shared_train_sha256=digest(train_path) if shared is not None else None, frozen_fusion_sha256=CHECKPOINT_SHA,
                  fused_checkpoint=export.name, fused_sha256=digest(export), train_contract=run['contract'],
                  trained_count=len(run['train_sample_ids']), splits={},
                  protocol='Frozen guided and both gates. The holdout split was held out from gate fitting; '
                           'its overlap with branch training is reported by sample ID.')
    train_ids = set(run['train_sample_ids'])
    for split in args.splits:
        ds, manifest_sha = load_split(split)
        rows = evaluate(ds, baseline, shared, args.device, out / split, panels=args.panels)
        overlap = [r['sample_id'] for r in rows if r['sample_id'] in train_ids]
        stats = summarize(rows)
        report['splits'][split] = dict(**stats, manifest_sha256=manifest_sha, train_overlap_ids=overlap,
                                      samples=rows)
        save_json(out / 'comparison.json', report)
        print(split, {k: round(v['psnr'], 4) for k, v in stats['mean_image_metrics'].items()},
              'train overlap:', len(overlap), flush=True)
    print(out.resolve())


if __name__ == '__main__':
    main()
