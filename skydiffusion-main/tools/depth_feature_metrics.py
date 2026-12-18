"""Paired diagnostics for the frozen curve + guided baseline and two residual depth heads."""
import json
from pathlib import Path
from statistics import mean

from compare_bev_height import preview, scores, to_image
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from evaluate_gt_depth_blend import guided_and_fused, source_measurements
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from bev.depth_boundary_metrics import DEPTH_JUMP, depth_boundary_mask
from bev.output_blend_model import support_weighted_predictions
import numpy as np
import torch
from torch.utils.data import default_collate


METHODS = ('baseline', 'matching', 'dav2')
PAIRS = (('matching', 'baseline'), ('dav2', 'baseline'), ('dav2', 'matching'))


def _depth_errors(depths, truth, valid):
    """All valid source-camera Z labels, including those outside the model bin range."""
    truth = truth.cpu().numpy()[0]
    valid = valid.cpu().numpy()[0] & np.isfinite(truth) & (truth > 0)
    edge = np.stack([depth_boundary_mask(z, mask) for z, mask in zip(truth, valid)])
    result = {}
    for region, mask in [('all_valid', valid), ('depth_boundary', edge)]:
        count = int(mask.sum())
        mae = {}
        for name, depth in depths.items():
            error = (depth[0].cpu().numpy() - truth)[mask]
            mae[name] = float(np.abs(error).mean(dtype=np.float64)) if count else None
        result[region] = dict(pixels=count, mae=mae)
    return result


def _paired(records, higher_is_better):
    stats = {}
    for name, control in PAIRS:
        deltas = [r[name] - r[control] for r in records]
        wins = sum(d > 0 if higher_is_better else d < 0 for d in deltas)
        ties = deltas.count(0)
        stats[f'{name}_minus_{control}'] = dict(mean_delta=mean(deltas) if deltas else None,
                                                wins=wins, ties=ties, losses=len(deltas)-wins-ties)
    return stats


def _summarize(rows):
    rgb_summary = {}
    for region in ('full', 'roof'):
        values = [r['rgb'][region] for r in rows if region in r['rgb']]
        summary = dict(count=len(values))
        for stage in ('guided', 'final'):
            psnr = [{name:v[name][stage]['psnr'] for name in METHODS} for v in values]
            summary[stage] = dict(mean_image_psnr={name:mean(r[name] for r in psnr) for name in METHODS},
                                  paired_delta_db=_paired(psnr, higher_is_better=True))
        rgb_summary[region] = summary
    depth_summary = {}
    for region in ('all_valid', 'depth_boundary'):
        values = [r['source_z'][region] for r in rows if r['source_z'][region]['pixels']]
        pixels = sum(r['pixels'] for r in values)
        pooled = {name:(sum(r['mae'][name]*r['pixels'] for r in values)/pixels if pixels else None)
                  for name in METHODS}
        depth_summary[region] = dict(pixels=pixels, count=len(values), pooled_pixel_mae=pooled,
                                     paired_image_mae_delta=_paired([r['mae'] for r in values], False))
    return dict(rgb=rgb_summary, source_z=depth_summary)


@torch.inference_mode()
def evaluate(model, heads, extractor, device, out, verify_initial=False):
    """Write initial_check.json before fitting or comparison.json plus panels after fitting."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    historical = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf-8'))
    ref = historical['splits']['area2']
    ds, manifest_sha = load_split('area2')
    ids = [row['sample_id'] for row in ds.samples]
    if (manifest_sha != ref['manifest_sha256'] or len(ids) != 20
            or ids != [row['sample_id'] for row in ref['samples']]):
        raise ValueError('Area2 records differ from the frozen 20-image reference')
    if set(heads) != set(METHODS[1:]):
        raise ValueError('Expected the two heads named matching and dav2')

    stage = 'zero-initialization' if verify_initial else 'trained heads'
    model.eval()
    extractor.eval()
    for head in heads.values():
        head.eval()
    if not verify_initial:
        panel_dir = out/'area2'
        panel_dir.mkdir(exist_ok=True)
    all_pixels = torch.ones((1, *ds.image_hw), dtype=torch.bool)
    rows = []
    for i, rec in enumerate(ds.samples):
        sid = rec['sample_id']
        inputs = {k:v.to(device) for k,v in default_collate([ds[i]])['inputs'].items()}
        depth_inputs = {k:inputs[k] for k in ('images', 'K', 'c2w')}
        base = model.guided.depth(depth_inputs, return_matching=True)
        grid_hw = base['depth'].shape[-2:]
        mono = extractor(inputs['images'], grid_hw)
        branch = support_weighted_predictions(model.single, inputs)['support_ABC']
        depths = {}
        images = {}
        diffs = {}
        baseline_prob = base['log_probabilities'].exp()
        for name in METHODS:
            prediction = base if name == 'baseline' else heads[name](base, mono if name == 'dav2' else None)
            prob = baseline_prob if name == 'baseline' else prediction['log_probabilities'].exp()
            if not torch.isfinite(prob).all() or not torch.isfinite(prediction['depth']).all():
                raise ValueError(f'{sid} {name}: nonfinite depth prediction')
            if verify_initial and name != 'baseline':
                # These distributions are the only head output consumed by the frozen renderer.
                diffs[name] = (prob - baseline_prob).abs().max().item()
                if diffs[name] > 1e-6:
                    raise ValueError(f'{sid} {name}: nonzero initial probability change {diffs[name]}')
                continue
            guided, final = guided_and_fused(model, inputs, branch, prob)
            images[name] = dict(guided=guided, final=final)
            depths[name] = prediction['depth']

        # Only evaluate against held-out RGB and source EXR after producing the outputs.
        target = target_rgb(ds, rec)
        old = ref['samples'][i]['scores']
        masks = {'full':all_pixels}
        if not verify_initial and sid in ROOF_LINES:
            masks['roof'] = roof_mask(sid, ds.image_hw)
        rgb_scores = {region:{name:{k:scores(v, target, mask) for k,v in pair.items()}
                              for name,pair in images.items()} for region,mask in masks.items()}
        baseline = rgb_scores['full']['baseline']
        for key, historical_key in [('guided', 'guided'), ('final', 'support_ABC_fused')]:
            if abs(baseline[key]['psnr'] - old[historical_key]['psnr']) > .001:
                raise ValueError(f'{sid}: frozen {key} does not reproduce the reference')
        if verify_initial:
            rows.append(dict(sample_id=sid, max_abs_probability_delta=diffs,
                             baseline_final_psnr=baseline['final']['psnr']))
        else:
            truth, valid = source_measurements(ds, rec, grid_hw, 'cpu')
            source_z = _depth_errors(depths, truth, valid)
            rows.append(dict(sample_id=sid, source_ids=[s['id'] for s in rec['sources'][:3]],
                             source_z=source_z, rgb=rgb_scores))
            panels = []
            for key in ('guided', 'final'):
                pictures = {name:to_image(images[name][key]) for name in METHODS}
                pictures['target'] = to_image(target)
                panels.append((f'{sid} {key}', pictures))
            preview(panel_dir/(sid+'.png'), panels, [*METHODS, 'target'], ds.image_hw)
        print(f'Area2 {stage} {i+1}/{len(ds)} {sid}', flush=True)

    report = dict(samples=rows, manifest_sha256=manifest_sha, baseline_checkpoint_sha256=historical['fused_sha256'])
    if verify_initial:
        report['baseline_mean_final_psnr'] = mean(r['baseline_final_psnr'] for r in rows)
        save_json(out/'initial_check.json', report)
    else:
        report['source_depth_boundary_jump'] = DEPTH_JUMP
        report['source_depth_region'] = 'Both sides of a >=threshold source-camera Z jump between valid 4-neighbors on the depth prediction grid.'
        report['summary'] = _summarize(rows)
        save_json(out/'comparison.json', report)
        print('Area2 full-image final PSNR:', report['summary']['rgb']['full']['final']['mean_image_psnr'], flush=True)
    return report
