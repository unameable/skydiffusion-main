"""Learn when local regions should use single-view or depth-guided RGB."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from compare_bev_height import digest, preview, scores, to_image
from compare_bev_multiview import first_view
from evaluate_height_consistency import save_json, target_rgb
from run_area3_final import PROJECT, RUNS, WEIGHTS
from bev.dataset import WHUOMVSDataset
from bev.baseline import SingleViewBEV
from bev.height_consistency import DepthGuidedHeight
from bev import local_reliability as gate
from local_reliability_metrics import patch_diagnostics
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import default_collate


TILE = 8
SPLITS = PROJECT / 'data_splits/source_depth_spatial_20261118'
TRAIN_ROOT = Path(r'G:\datasets\WHU_OMVS\train\train')
VAL_ROOT = Path(r'G:\datasets\WHU_OMVS\test\test')
VAL_MANIFEST = Path(r'G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json')
SHA = {'train':'8692f4eab5dbf249e081188fb364282fe0930c76142d7dea546ba0da7b6fcdcc',
       'holdout':'3d89950d06183ac75b4b83f4ed2d1f9ddea582c26af5ae615a9fd9d22a01816f',
       'area2':'34e6192e8985f0d36941ef404e66d59b2c7431f411ef141196e7b7c3f66421ef'}


def dataset(part):
    manifest = VAL_MANIFEST if part == 'area2' else SPLITS / (part + '_manifest.json')
    if digest(manifest) != SHA[part]:
        raise ValueError(f'{part} manifest differs from frozen reference')
    return WHUOMVSDataset(VAL_ROOT if part == 'area2' else TRAIN_ROOT, manifest,
                          'val' if part == 'area2' else 'train', False, (96, 192), 3)


def frozen_models(device):
    models = {}
    for name in ('single', 'guided'):
        relative, expected = WEIGHTS[name]
        path = RUNS / relative
        if digest(path) != expected:
            raise ValueError(f'Changed checkpoint: {path}')
        state = torch.load(path, map_location='cpu')
        if name == 'guided':
            model = DepthGuidedHeight.from_states(state['sweep'], state['depth'])
            model.strength = state['strength']
        else:
            model = SingleViewBEV(**state['contract']['model'])
            model.load_state_dict(state['model'])
        models[name] = model.to(device).eval()
    return models


def collect(ds, models, device, limit=None):
    for i, rec in enumerate(ds.samples[:limit]):
        inputs = {k:v.to(device) for k,v in default_collate([ds[i]])['inputs'].items()}
        single = models['single'](first_view(inputs))['rgb']
        guided, signals = gate.extract_signals(inputs, models['guided'])
        # Target RGB is accessed only after both predictions and signals exist.
        yield rec['sample_id'], single.cpu(), guided.cpu(), signals.cpu(), target_rgb(ds, rec)
        if (i+1) % 8 == 0:
            print(f'Processed {i+1}/{len(ds.samples[:limit])} ({rec["sample_id"]})', flush=True)


def patch_mse(pred, target):
    return F.avg_pool2d((pred-target).square().mean(dim=1, keepdim=True), TILE)


def evaluate(rows, policy, part, out, reference=None):
    folder = out / part
    folder.mkdir()
    table, predicted, weights, single_errors, guided_errors, features = [], [], [], [], [], []
    mask = torch.ones((1, 96, 192), dtype=torch.bool)
    for sid, single, guided, signals, target in rows:
        blend, weight, advantage = gate.apply_gate(policy, signals, single, guided)
        fixed = torch.lerp(single, guided, policy['constant_guided_weight'])
        methods = dict(single=single, guided=guided, constant=fixed, local=blend)
        values = {k:scores(rgb, target, mask) for k,rgb in methods.items()}
        if reference is not None:
            ref = reference[sid]
            for name, old in [('guided',ref['corrected']['psnr']),('single',ref['single_bev_psnr'])]:
                if abs(values[name]['psnr']-old) > 0.01:
                    raise ValueError(f'{sid} {name} does not reproduce the frozen reference')
        predicted.append(advantage)
        weights.append(gate.tile_means(weight, TILE))
        single_errors.append(patch_mse(single,target))
        guided_errors.append(patch_mse(guided,target))
        features.append(gate.tile_means(signals,TILE))
        table.append(dict(sample_id=sid, scores=values))
        if part == 'area2':
            to_image(blend).save(folder / f'{sid}.png')
            pictures = {k:to_image(v) for k,v in dict(single=single, guided=guided, local=blend,
                       target=target, guided_weight=weight.expand_as(blend)).items()}
            preview(folder/f'{sid}_comparison.png',[(sid,pictures)],list(pictures),(96,192))
    advantage, weight, e1, e3 = map(torch.cat, (predicted, weights, single_errors, guided_errors))
    # A monotone transform places predicted equal MSE at 0.5 for classification.
    discrimination = patch_diagnostics(torch.sigmoid(advantage.double()), e1, e3)
    signals_by_patch = torch.cat(features)
    individual_auc = {name:patch_diagnostics(torch.sigmoid(signals_by_patch[:, j:j+1].double()),
                                              e1, e3)['auroc']
                      for j,name in enumerate(gate.SIGNAL_NAMES)}
    np.savez_compressed(folder/'patches.npz', ids=np.asarray([r['sample_id'] for r in table]),
                        features=signals_by_patch.numpy(), predicted_advantage=advantage.numpy(),
                        mean_guided_weight=weight.numpy(), single_mse=e1.numpy(), guided_mse=e3.numpy())
    means = {k:mean(r['scores'][k]['psnr'] for r in table) for k in table[0]['scores']}
    summary = dict(sample_count=len(table), mean_image_psnr=means,
                   local_minus_guided_db=means['local']-means['guided'],
                   local_minus_constant_db=means['local']-means['constant'],
                   advantage_prediction=discrimination, individual_signal_auroc=individual_auc, samples=table)
    save_json(folder/'comparison.json', summary)
    return summary


@torch.inference_mode()
def run(out, device, smoke):
    ds, held = dataset('train'), dataset('holdout')
    models = frozen_models(device)
    limit = 2 if smoke else None
    out.mkdir(parents=True, exist_ok=False)
    print(f'Output: {out}', flush=True)
    rows = list(collect(ds, models, device, limit))
    ids, single, guided, signals, targets = zip(*rows)
    policy = gate.fit_gate(torch.cat(signals),torch.cat(single),torch.cat(guided),torch.cat(targets),TILE)
    save_json(out/'gate.json', dict(policy=policy, fit_ids=list(ids), tile_hw=[TILE,TILE],
              checkpoints={k:WEIGHTS[k] for k in models}, manifest_sha256=SHA,
              smoke_only=smoke))
    print(f'Fitted using {len(ids)} training images', flush=True)
    results = {}
    results['holdout'] = evaluate(collect(held,models,device,limit),policy,'holdout',out)
    if not smoke:
        area2 = dataset('area2')
        frozen = json.loads((RUNS/'height_consistency_area2_20261120/comparison.json').read_text(encoding='utf-8'))
        ref = {r['sample_id']:r for r in frozen['samples']}
        if set(ref) != {r['sample_id'] for r in area2.samples}:
            raise ValueError('Area2 sample IDs differ from reference')
        results['area2'] = evaluate(collect(area2,models,device),policy,'area2',out,ref)
    for split, r in results.items():
        print(split, r['mean_image_psnr'], 'patch AUROC', r['advantage_prediction']['auroc'])
    save_json(out/'summary.json', {k:{a:b for a,b in v.items() if a != 'samples'}
                                  for k,v in results.items()})
    print('Results saved to:',out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Two train and two holdout samples only')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prefix = 'local_reliability_smoke_' if args.smoke else 'local_reliability_'
    run(args.output or RUNS/(prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f')), args.device, args.smoke)
