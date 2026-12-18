"""Learn a spatial blend of the two deployed RGB outputs and evaluate it on fixed splits."""
import argparse
from copy import copy
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from run_local_reliability import (
    RUNS, SHA, WEIGHTS, collect, dataset, digest, frozen_models, gate,
    preview, save_json, scores, to_image,
)
from run_selective_blend import BASE_RUN, GATE_SHA
from bev.output_blend import fit_output_blend, apply_output_blend
from bev.output_blend_model import make_output_blend_checkpoint
import torch


def crossfit_local(single, guided, signals, target, areas, policy):
    """Render training candidates with a first-stage gate fitted on other areas."""
    local = torch.empty_like(guided)
    if len(set(areas)) < 2:
        raise ValueError('Cross-fitting needs at least two training areas')
    for held_area in sorted(set(areas)):
        held = torch.tensor([area == held_area for area in areas])
        first_stage = gate.fit_gate(
            signals[~held], single[~held], guided[~held], target[~held],
            tile_size=policy['tile_size'], ridge=policy['ridge'],
        )
        local[held], _, _ = gate.apply_gate(first_stage, signals[held], single[held], guided[held])
    return local


def fit_training(ds, models, device, policy, smoke):
    if smoke:
        # Exercise cross-fitting with one example from each of two areas.
        ds = copy(ds)
        areas = list(dict.fromkeys(row['area'] for row in ds.samples))[:2]
        ds.samples = [next(row for row in ds.samples if row['area'] == area) for area in areas]
    rows = collect(ds, models, device)
    ids, single, guided, signals, targets = zip(*rows)
    single, guided, signals, targets = map(torch.cat, (single, guided, signals, targets))
    areas = [row['area'] for row in ds.samples]
    local = crossfit_local(single, guided, signals, targets, areas, policy)
    folds = {area: [sid for sid, a in zip(ids, areas) if a == area] for area in sorted(set(areas))}
    fitted = fit_output_blend(signals, guided, local, targets, tile_size=policy['tile_size'])
    return fitted, folds


def evaluate(split, models, device, local_policy, output_policy, folder, smoke):
    ds = dataset(split)
    reference = json.loads((BASE_RUN / split / 'comparison.json').read_text(encoding='utf-8'))
    previous = {row['sample_id']: row['scores'] for row in reference['samples']}
    if set(previous) != {row['sample_id'] for row in ds.samples}:
        raise ValueError(f'{split} samples differ from the reference run')
    folder.mkdir()
    per_image = []
    for sid, single, guided, signals, target in collect(ds, models, device, 2 if smoke else None):
        local, _, _ = gate.apply_gate(local_policy, signals, single, guided)
        result, weight = apply_output_blend(output_policy, signals, guided, local)
        constant = torch.lerp(guided, local, output_policy['constant_weight'])
        candidates = dict(guided=guided, previous_local=local, constant=constant, output_blend=result)
        mask = torch.ones_like(target[:, 0], dtype=torch.bool)
        metrics = {key: scores(image, target, mask) for key, image in candidates.items()}
        for key, old in [('guided', 'guided'), ('previous_local', 'local')]:
            if abs(metrics[key]['psnr'] - previous[sid][old]['psnr']) > 0.01:
                raise ValueError(f'{sid}: {key} does not reproduce the frozen baseline')
        gain = metrics['output_blend']['psnr'] - metrics['previous_local']['psnr']
        per_image.append(dict(sample_id=sid, scores=metrics, delta_vs_previous_db=gain,
                              mean_previous_local_weight=weight.mean().item()))
        if split == 'area2' or smoke:
            to_image(result).save(folder / f'{sid}.png')
            images = dict(guided=guided, previous_local=local, output_blend=result, target=target,
                          previous_local_weight=weight.expand_as(result))
            panels = {name: to_image(image) for name, image in images.items()}
            preview(folder / f'{sid}_comparison.png', [(sid, panels)], list(panels), target.shape[-2:])
    means = {name: mean(row['scores'][name]['psnr'] for row in per_image) for name in candidates}
    worst = min(per_image, key=lambda row: row['delta_vs_previous_db'])
    summary = dict(sample_count=len(per_image), mean_image_psnr=means,
                   output_minus_previous_db=means['output_blend'] - means['previous_local'],
                   output_minus_constant_db=means['output_blend'] - means['constant'],
                   wins_vs_previous=sum(row['delta_vs_previous_db'] > 0 for row in per_image),
                   worst_change_vs_previous={k: worst[k] for k in ('sample_id', 'delta_vs_previous_db')})
    save_json(folder / 'comparison.json', dict(**summary, samples=per_image))
    return summary


@torch.inference_mode()
def run(out, device, smoke):
    ds = dataset('train')
    gate_path = BASE_RUN / 'gate.json'
    if digest(gate_path) != GATE_SHA:
        raise ValueError('Frozen local gate has changed')
    record = json.loads(gate_path.read_text(encoding='utf-8'))
    if record['smoke_only'] or record['fit_ids'] != [row['sample_id'] for row in ds.samples]:
        raise ValueError('Training IDs differ from the frozen gate')
    local_policy = record['policy']
    models = frozen_models(device)
    out.mkdir(parents=True, exist_ok=False)
    print('Output:', out, flush=True)
    policy, folds = fit_training(ds, models, device, local_policy, smoke)
    save_json(out / 'calibration.json', dict(output_policy=policy, local_gate_sha256=GATE_SHA,
              first_stage_held_out_ids_by_area=folds, split_sha256=SHA, smoke_only=smoke))
    single, guided = [torch.load(RUNS / WEIGHTS[name][0], map_location='cpu')
                      for name in ('single', 'guided')]
    state = make_output_blend_checkpoint(single, guided, local_policy, policy)
    state['smoke_only'] = smoke
    torch.save(state, out / 'output_blend.pt')
    summary = {}
    for split in (('holdout',) if smoke else ('holdout', 'area2')):
        summary[split] = evaluate(split, models, device, local_policy, policy, out / split, smoke)
        print(split, summary[split]['mean_image_psnr'], flush=True)
    save_json(out / 'summary.json', summary)
    print('Results saved to:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Two training and two holdout images')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prefix = 'output_blend_smoke_' if args.smoke else 'output_blend_'
    run(args.output or RUNS / (prefix + datetime.now().strftime('%Y%m%d_%H%M%S_%f')),
        args.device, args.smoke)
