"""Inspect frozen target-height posteriors and test a label-free readout on fixed Area2."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from compare_bev_height import digest
from diagnose_guided_roof import RESIDUAL_RUN, mask_numpy, rgb_numpy, score_group
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from bev.depth_feature_inference import install_depth_feature_residual
from bev.height_consistency import candidate_depth_evidence
from bev.local_reliability import signals_from_probabilities
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
from bev_matching_visibility import load_matching_truth
from roof_contour_metrics import measure_contours, summarize_profiles
from roof_height_mode import guarded_height
from roof_height_posteriors import POSTERIOR_PROTOCOL, analyze_heights
from roof_height_score_panel import save_height_panel
from roof_projection_summary import _paired_contours
from run_area3_final import RUNS
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate


def infer(model, inputs):
    guided = model.guided
    source = guided.depth({k: inputs[k] for k in ('images','K','c2w')})['log_probabilities'].exp()
    prepared = guided.prepare(inputs, source)
    original, logits, evidence, supported = prepared
    scaled = evidence * guided.strength
    prob = (logits + scaled).softmax(1)
    eligible = logits != -1e4
    values = guided.sweep.height_values
    expected = torch.where(supported, (prob * values[None,:,None,None]).sum(1), original)
    selected, changed = guarded_height(values, prob, eligible, supported, original)
    regular = guided.render(inputs, expected)
    alternative = guided.render(inputs, selected)
    guided_rgb, signals = signals_from_probabilities(inputs, guided, source)
    torch.testing.assert_close(regular['rgb'], guided_rgb)
    # The candidate probability margin stays fixed; coverage and depth agreement follow the new surface.
    agreement, _ = candidate_depth_evidence(inputs, alternative['height'][:,None], source, guided.depth.depth_values)
    coverage = alternative['support_count'][:,None].to(source.dtype) / inputs['images'].shape[1]
    new_signals = torch.cat((coverage, agreement, signals[:,2:3]), dim=1)
    branch = support_weighted_predictions(model.single, inputs)['support_ABC']
    rendered = dict(mean=regular, guarded=alternative)
    finals = {'mean':model.fuse_candidate(branch, guided_rgb, signals)['rgb'],
              'guarded':model.fuse_candidate(branch, alternative['rgb'], new_signals)['rgb']}
    fields = {k:mask_numpy(v) for k,v in dict(prob=prob, eligible=eligible, supported=supported,
              expected=expected, selected=selected, changed=changed, logits=logits, depth_evidence=scaled).items()}
    return rendered, finals, fields


def add_statistics(records):
    if isinstance(records[0], dict):
        return {k:add_statistics([x[k] for x in records]) for k in records[0]}
    return sum(records)


def color_summary(rows):
    summary = {}
    for region in ('full','roof'):
        selected = [r for r in rows if region in r['rgb']]
        summary[region] = {}
        for stage in ('guided','final'):
            data = [r['rgb'][region][stage]['psnr'] for r in selected]
            deltas = [d['guarded'] - d['mean'] for d in data]
            summary[region][stage] = dict(images=len(data), baseline_db=mean(d['mean'] for d in data),
                    guarded_db=mean(d['guarded'] for d in data), delta_db=mean(deltas),
                    wins=sum(d>1e-5 for d in deltas), ties=sum(abs(d)<=1e-5 for d in deltas),
                    losses=sum(d < -1e-5 for d in deltas))
    return summary


def evaluate(model, ds, i, history, device, out):
    record = ds.samples[i]
    sid = record['sample_id']
    inputs = {k:v.to(device) for k,v in default_collate([ds[i]])['inputs'].items()}
    rendered, finals, f = infer(model, inputs)
    # All target reads and annotations below are used only after prediction.
    target = rgb_numpy(target_rgb(ds, record))
    stages = {'guided':{k:rgb_numpy(v['rgb']) for k,v in rendered.items()},
              'final':{k:rgb_numpy(v) for k,v in finals.items()}}
    regions = {'full':np.ones(target.shape[:2], bool)}
    if sid in ROOF_LINES:
        regions['roof'] = roof_mask(sid, ds.image_hw)[0].numpy()
    rgb = {region:{stage:score_group(arms, ('mean','guarded'), target, mask) for stage,arms in stages.items()}
           for region,mask in regions.items()}
    for region in regions:
        for stage in stages:
            old = history['rgb'][region]['dav2'][stage]['psnr']
            if abs(old - rgb[region][stage]['psnr']['mean']) > .001:
                raise ValueError(f'Historic RGB not reproduced: {sid} {region} {stage}')
    row = dict(sample_id=sid, rgb=rgb, changed_cells=int(f['changed'].sum()),
               supported_cells=int(f['supported'].sum()))
    if 'roof' not in regions:
        return row

    hw = f['expected'].shape
    truth, valid, _ = load_matching_truth(ds, i, hw)
    gt, gt_valid = truth.numpy(), valid.numpy()
    band = F.adaptive_avg_pool2d(torch.from_numpy(regions['roof'])[None,None].float(), hw)[0,0].numpy() >= .5
    vals = model.guided.sweep.height_values.cpu().numpy()
    row['attribution'] = analyze_heights(vals, f['prob'], f['eligible'], f['supported'], f['expected'],
                                         f['selected'], gt, gt_valid, band, f['logits'], f['depth_evidence'])
    row['roof_changed_cells'] = int((f['changed'] & band & gt_valid).sum())
    row['contours'] = {}
    for stage,arms in stages.items():
        for k,v in arms.items():
            mask = mask_numpy(rendered[k]['in_bounds']) if stage == 'guided' else None
            row['contours'][stage+'_'+k] = measure_contours(target, v, ROOF_LINES[sid], valid=mask)
    np.savez_compressed(out/(sid+'.npz'), values=vals, gt_height=gt, gt_valid=gt_valid, band=band, **f)
    save_height_panel(out/(sid+'.png'), sid, target, ROOF_LINES[sid], band, gt_valid, gt, vals,
                      f['prob'], f['expected'], f['selected'], f['changed'], f['eligible'] & f['supported'][None])
    return row


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    ds, sha = load_split('area2')
    prior = json.loads((RESIDUAL_RUN/'comparison.json').read_text(encoding='utf-8'))
    ref = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf-8'))
    ckpt = REFERENCE/ref['fused_checkpoint']
    ids = [r['sample_id'] for r in ds.samples]
    if (sha != prior['manifest_sha256'] or digest(ckpt) != prior['baseline_checkpoint_sha256']
            or len(ids)!=20 or ids != [r['sample_id'] for r in prior['samples']]
            or not set(ROOF_LINES).issubset(ids)):
        raise ValueError('Frozen Area2 protocol changed')
    residual = RESIDUAL_RUN/'dav2.pt'
    model = OutputBlendModel.from_state(torch.load(ckpt,map_location='cpu')).to(args.device)
    weight_info = install_depth_feature_residual(model.guided, residual, ckpt)
    out = args.output or RUNS/('guided_height_modes_area2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    rows = []
    for i, sid in enumerate(ids):
        row = evaluate(model, ds, i, prior['samples'][i], args.device, out)
        rows.append(row)
        print(f'{i+1}/20 {sid} changed {row["changed_cells"]}', flush=True)
    roof = [r for r in rows if 'attribution' in r]
    pairs = {stage:_paired_contours(roof, (stage+'_mean', stage+'_guarded')) for stage in ('guided','final')}
    coverage = {k:summarize_profiles(p for r in roof for p in r['contours'][k]['profiles'])
                for k in roof[0]['contours']}
    report = dict(weights=dict(**weight_info,residual_sha256=digest(residual)), manifest_sha256=sha,
                  height_values=model.guided.sweep.height_values.cpu().tolist(), roof_lines=ROOF_LINES,
                  posterior_protocol=POSTERIOR_PROTOCOL,
                  protocol='No fitting. One guarded mode readout with fixed thresholds on all source-only '
                           'predictions. 5px full-resolution roof band; >=50% cell occupancy for native '
                           'posterior diagnostics. True height sampled directly on the matching grid. '
                           'Each render uses the same frozen fusion policies; reliability inputs follow the selected surface.',
                  rgb_summary=color_summary(rows), pooled_attribution=add_statistics([r['attribution'] for r in roof]),
                  paired_contours=pairs, contour_coverage=coverage, samples=rows)
    save_json(out/'comparison.json',report)
    print(json.dumps(report['rgb_summary'],indent=2), flush=True)


if __name__ == '__main__':
    main()
