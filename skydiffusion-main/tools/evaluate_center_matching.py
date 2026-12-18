"""Evaluate a source-only change from a 3x3 to a one-cell height matching cost."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean, median

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from compare_bev_height import digest
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from diagnose_guided_height_modes import add_statistics
from diagnose_guided_roof import RESIDUAL_RUN, mask_numpy, rgb_numpy, score_group
from diagnose_guided_view_evidence import MODES
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from roof_center_cohort import PROTOCOL, cell_diagnostics, verify_cohort
from roof_center_matching import compare_windows
from roof_contour_metrics import measure_contours, summarize_profiles
from roof_projection_summary import _paired_contours
from roof_window_panel import save_window_panel
from run_area3_final import RUNS
from bev.depth_feature_inference import install_depth_feature_residual
from bev.output_blend_model import OutputBlendModel
import numpy as np
import torch
from torch.utils.data import default_collate


BASE_SCORES = RUNS / 'guided_view_evidence_area2_20261129_201347_660049' / 'base_scores.json'


def summarize_rgb(rows):
    summary = {}
    for region in ('full','roof'):
        subset = [r['rgb'][region]['psnr'] for r in rows if region in r['rgb']]
        summary[region] = {}
        for stage in ('guided','final'):
            before = [scores[stage+'_window'] for scores in subset]
            after = [scores[stage+'_center'] for scores in subset]
            deltas = [b-a for a,b in zip(before, after)]
            summary[region][stage] = dict(images=len(subset), window=mean(before), center=mean(after),
                mean_delta=mean(deltas), median_delta=median(deltas),
                wins=sum(d>1e-5 for d in deltas), ties=sum(abs(d)<=1e-5 for d in deltas),
                losses=sum(d < -1e-5 for d in deltas))
    return summary


def evaluate_scene(ds, i, model, historical, attribution, out, device):
    record = ds.samples[i]
    sid = record['sample_id']
    inputs = {k:v.to(device) for k,v in default_collate([ds[i]])['inputs'].items()}
    rgb, fields = compare_windows(model, inputs, need_terms=sid in ROOF_LINES)
    # Both predictions, including the final fusion, have been completed before any target read.
    images = {k:rgb_numpy(v) for k,v in rgb.items()}
    target = rgb_numpy(target_rgb(ds,record))
    regions = {'full': np.ones(target.shape[:2],bool)}
    if sid in ROOF_LINES:
        regions['roof'] = roof_mask(sid,ds.image_hw)[0].numpy()
    metrics = {region:score_group(images,list(images),target,mask) for region,mask in regions.items()}
    for region in regions:
        for stage in ('guided','final'):
            score = metrics[region]['psnr'][stage+'_window']
            expected = historical['rgb'][region][stage]['psnr']['mean']
            np.testing.assert_allclose(score, expected, rtol=0, atol=.001, equal_nan=False,
                                       err_msg=f'{sid}: {region}/{stage} differs from historical window baseline')
    row = dict(sample_id=sid, source_ids=[s['id'] for s in record['sources'][:3]], rgb=metrics)
    if sid not in ROOF_LINES:
        return row

    cache_path = MODES / (sid+'.npz')
    if digest(cache_path) != attribution['cached_npz_sha256']:
        raise ValueError(f'{sid}: historical coarse fields changed')
    f = {k:mask_numpy(v) for k,v in fields.items()}
    with np.load(cache_path) as cache:
        for label, key in [('base_window','logits'),('posterior_window','prob'),('mean_window','expected')]:
            np.testing.assert_allclose(f[label], cache[key], atol=2e-4, rtol=1e-5, equal_nan=False)
        np.testing.assert_array_equal(f['supported'],cache['supported'])
        stats, archive = cell_diagnostics(cache, f['terms_window'], f['base_center'],
                                          f['posterior_center'], f['mean_center'], f['count'])
    verify_cohort(stats,attribution)
    row['cells'] = stats
    row['contours'] = {k:measure_contours(target,v,ROOF_LINES[sid],
        valid=f['valid_'+k.split('_')[1]] if k.startswith('guided') else None) for k,v in images.items()}
    save_window_panel(out/(sid+'.png'),sid,ROOF_LINES[sid],dict(target=target,**images))
    np.savez_compressed(out/(sid+'.npz'), **archive)
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ds, manifest = load_split('area2')
    ref = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf-8'))
    modes = json.loads((MODES/'comparison.json').read_text(encoding='utf-8'))
    decomposition = json.loads(BASE_SCORES.read_text(encoding='utf-8'))
    ckpt = REFERENCE / ref['fused_checkpoint']
    residual = RESIDUAL_RUN / 'dav2.pt'
    ids = [r['sample_id'] for r in ds.samples]
    historical = {r['sample_id']:r for r in modes['samples']}
    cohorts = {r['sample_id']:r for r in decomposition['samples']}
    if (manifest != modes['manifest_sha256'] or manifest != decomposition['manifest_sha256']
            or decomposition['weights'] != modes['weights'] or digest(ckpt) != modes['weights']['base_sha256']
            or digest(residual) != modes['weights']['residual_sha256'] or len(ids)!=20 or ids!=list(historical)
            or set(cohorts)!=set(ROOF_LINES) or decomposition['summary']['hard_both_maps_far']['strongest_adverse']['matching_cost_term']!=200):
        raise ValueError('Prior run, weights, roof cohort or manifest differ')
    model = OutputBlendModel.from_state(torch.load(ckpt,map_location='cpu')).to(args.device).eval()
    install_depth_feature_residual(model.guided,residual,ckpt)
    out = args.output or RUNS / ('guided_center_matching_area2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    print(out.resolve(), flush=True)
    rows = []
    for i,sid in enumerate(ids):
        row = evaluate_scene(ds,i,model,historical[sid],cohorts.get(sid),out,args.device)
        rows.append(row)
        print(f'{i+1}/20 {sid}', flush=True)
    annotated = [r for r in rows if 'cells' in r]
    coverage = {k:summarize_profiles(p for r in annotated for p in r['contours'][k]['profiles'])
                for k in annotated[0]['contours']}
    comparison = {k:_paired_contours(annotated,(k+'_window',k+'_center')) for k in ('guided','final')}
    report = dict(manifest_sha256=manifest,weights=modes['weights'],base_scores_sha256=digest(BASE_SCORES),
                  cohort_protocol=PROTOCOL, roof_lines=ROOF_LINES,
                  protocol='Replace only the masked 3x3 color-cost average by the center variance '
                           'on the native matching grid. Same candidates, support policy, learned residual, '
                           'prior, frozen source depth, color rendering and fusion policies. RGB is scored '
                           'on all target pixels and the historical 5-pixel bands, paired by image. '
                           'GT is used after inference to score the fixed cohorts.',
                  paired_contours=comparison, contour_coverage=coverage, rgb_summary=summarize_rgb(rows),
                  cells=add_statistics([r['cells'] for r in annotated]), samples=rows)
    save_json(out/'comparison.json',report)
    print(json.dumps(report['rgb_summary'],indent=2), flush=True)


if __name__=='__main__':
    main()
