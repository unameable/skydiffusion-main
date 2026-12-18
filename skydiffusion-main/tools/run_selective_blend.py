"""Calibrate selective local blending on training areas, then score the frozen rule."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from run_local_reliability import (RUNS, SHA, collect, dataset, digest, frozen_models,
                                   gate, preview, save_json, scores, to_image)
from bev.selective_blend import apply_selective, fit_selective
import torch


BASE_RUN = RUNS / 'local_reliability_20261120_233654_942529'
GATE_SHA = '0407325ec3646fa3e736f8c70985332078c0aa63c5961943bdeb8c3a6b67dd31'


def predictions(ds, models, device, policy, limit):
    for sid, single, guided, signals, target in collect(ds, models, device, limit):
        local, _, advantage = gate.apply_gate(policy, signals, single, guided)
        yield sid, guided, local, advantage, target


def evaluate(rows, fitted, tile_size, part, out, reference):
    folder = out / part
    folder.mkdir()
    per_image = []
    for sid, guided, local, advantage, target in rows:
        selective, activation = apply_selective(fitted['best_selective'], guided, local, advantage, tile_size)
        winner, _ = apply_selective(fitted['selected'], guided, local, advantage, tile_size)
        methods = dict(guided=guided, previous_local=local, selective=selective, train_selected=winner)
        mask = torch.ones_like(target[:, 0], dtype=torch.bool)
        metrics = {k:scores(img, target, mask) for k,img in methods.items()}
        for key, old in [('guided','guided'), ('previous_local','local')]:
            if abs(metrics[key]['psnr'] - reference[sid]['scores'][old]['psnr']) > .01:
                raise ValueError(f'Prediction differs from frozen reference: {sid} {key}')
        per_image.append(dict(sample_id=sid, scores=metrics, mean_activation=activation.mean().item()))
        if part == 'area2':
            to_image(selective).save(folder / f'{sid}.png')
            images = {k:to_image(x) for k,x in dict(guided=guided, previous=local,
                      selective=selective, target=target, activation=activation.expand_as(target)).items()}
            preview(folder/f'{sid}_comparison.png', [(sid,images)], list(images), target.shape[-2:])
    means = {k:mean(r['scores'][k]['psnr'] for r in per_image) for k in methods}
    deltas = [r['scores']['selective']['psnr'] - r['scores']['previous_local']['psnr'] for r in per_image]
    summary = dict(sample_count=len(per_image), mean_image_psnr=means, selective_minus_previous_db=mean(deltas),
                   selective_wins_vs_previous=sum(x>0 for x in deltas))
    worst = min(range(len(deltas)), key=deltas.__getitem__)
    summary['worst_change_vs_previous'] = dict(sample_id=per_image[worst]['sample_id'], delta_db=deltas[worst])
    save_json(folder/'comparison.json', dict(**summary, samples=per_image))
    return summary


@torch.inference_mode()
def run(device, out, smoke):
    gate_path = BASE_RUN / 'gate.json'
    if digest(gate_path) != GATE_SHA:
        raise ValueError('The local reliability gate differs from the frozen development run')
    record = json.loads(gate_path.read_text(encoding='utf-8'))
    ds = dataset('train')
    if record['fit_ids'] != [r['sample_id'] for r in ds.samples] or record['smoke_only']:
        raise ValueError('Mismatched calibration sample IDs')
    policy = record['policy']
    tile_size = policy['tile_size']
    models = frozen_models(device)
    out.mkdir(parents=True, exist_ok=False)
    print('Output:', out, flush=True)
    limit = 2 if smoke else None
    ids, guided, local, advantage, target = zip(*predictions(ds, models, device, policy, limit))
    fitted = fit_selective(torch.cat(guided), torch.cat(local), torch.cat(advantage),
                           torch.cat(target), tile_size)
    save_json(out/'calibration.json', dict(**fitted, training_ids=list(ids), local_gate=record,
              local_gate_sha256=GATE_SHA, manifests=SHA, smoke_only=smoke))
    print('Training selection:', fitted['selected'], flush=True)
    summary = {}
    for part in (('holdout',) if smoke else ('holdout','area2')):
        previous = json.loads((BASE_RUN/part/'comparison.json').read_text(encoding='utf-8'))
        reference = {r['sample_id']:r for r in previous['samples']}
        ds = dataset(part)
        if set(reference) != {r['sample_id'] for r in ds.samples}:
            raise ValueError(f'{part} sample IDs changed')
        rows = predictions(ds, models, device, policy, limit)
        summary[part] = evaluate(rows, fitted, tile_size, part, out, reference)
        print(part, summary[part], flush=True)
    save_json(out/'summary.json', summary)
    print('Results saved to:', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', type=Path)
    p.add_argument('--smoke', action='store_true', help='Use two training and two holdout images')
    args = p.parse_args()
    torch.set_num_threads(4)
    prefix = 'selective_blend_smoke_' if args.smoke else 'selective_blend_'
    run(args.device, args.output or RUNS/(prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f')), args.smoke)
