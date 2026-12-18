"""Audit per-source depth evidence and a frozen source-only occlusion rule on Area2."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from compare_bev_height import digest, preview, to_image
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from diagnose_guided_height_modes import add_statistics
from diagnose_guided_roof import RESIDUAL_RUN, mask_numpy, rgb_numpy, score_group
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from bev.depth_feature_inference import install_depth_feature_residual
from bev.height_consistency import candidate_depth_evidence
from bev.local_reliability import signals_from_probabilities
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
from bev_matching_visibility import gt_source_visibility
from roof_contour_metrics import measure_contours
from roof_projection_summary import _paired_contours
from roof_view_evidence_stats import PROTOCOL, view_stats
from roof_view_weighting import suppress_occluded_votes
from run_area3_final import RUNS
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate


MODES = RUNS / 'guided_height_modes_area2_20261129_130427_381499'


def trigger_at_truth(values, truth, evidence, available, attenuated, visible, occluded):
    """Count view votes at the nearest candidate to the measured surface."""
    idx = np.abs(values[:,None] - truth).argmin(0)
    cells = np.arange(idx.size)
    sampled = available[:,idx,cells]
    triggered = attenuated[:,idx,cells]
    negative = evidence[:,idx,cells] < 0
    return {name:dict(available=int((category & sampled).sum()),
                      negative=int((category & sampled & negative).sum()),
                      attenuated=int((category & triggered).sum()))
            for name,category in [('visible',visible),('occluded',occluded)]}


def per_source(inputs, heights, source, bins):
    votes, available = [], []
    for index in range(source.shape[1]):
        single = {k:v[:, index:index+1] if k in ('images','K','c2w') else v for k,v in inputs.items()}
        vote, valid = candidate_depth_evidence(single, heights, source[:, index:index+1], bins)
        votes.append(vote)
        available.append(valid)
    return torch.stack(votes,1), torch.stack(available,1)


def predictive_control(model, inputs):
    guided = model.guided
    bins = guided.depth.depth_values
    values = guided.sweep.height_values
    source = guided.depth({k:inputs[k] for k in ('images','K','c2w')})['log_probabilities'].exp()
    prepared = guided.prepare(inputs, source)
    original, base, evidence, supported = prepared
    heights = values[None,:,None,None].expand_as(base)
    votes, available = per_source(inputs, heights, source, bins)
    torch.testing.assert_close(votes.mean(1), evidence, atol=2e-5, rtol=2e-5)
    updated, attenuated = suppress_occluded_votes(inputs, heights, source, bins, votes, available)
    regular = guided.corrected(inputs, prepared, guided.strength)
    alternative = guided.corrected(inputs, (original,base,updated,supported), guided.strength)
    rgb, signals = signals_from_probabilities(inputs, guided, source)
    torch.testing.assert_close(rgb, regular['rgb'])

    # Keep the calibrated gate policy and original definition of its depth-agreement signal.
    # Update its inputs for the changed surface, camera coverage and height posterior.
    agreement, _ = candidate_depth_evidence(inputs, alternative['height'][:,None], source, bins)
    coverage = alternative['support_count'][:,None].to(source.dtype) / source.shape[1]
    probs = (base + guided.strength * updated).softmax(1)
    two = probs.topk(2,dim=1).values
    comparable = supported & ((base != -1e4).sum(1) >= 2)
    margin = torch.where(comparable,two[:,0]-two[:,1],0.)
    margin = F.interpolate(margin[:,None],alternative['height'].shape[-2:],mode='bilinear',align_corners=False)
    new_signals = torch.cat((coverage,agreement,margin), dim=1)
    branch = support_weighted_predictions(model.single,inputs)['support_ABC']
    images = {'guided_base':rgb, 'guided_soft':alternative['rgb'],
              'final_base':model.fuse_candidate(branch,rgb,signals)['rgb'],
              'final_soft':model.fuse_candidate(branch,alternative['rgb'],new_signals)['rgb']}
    return images, dict(source=source, votes=votes, available=available, base=base, supported=supported,
                        probs=probs, attenuated=attenuated, valid_base=regular['in_bounds'],
                        valid_soft=alternative['in_bounds'])


def roof_analysis(ds,i,inputs,model,fields,folder,sid,images,target):
    with np.load(MODES / (sid+'.npz')) as cache:
        vals, gt, gt_valid, band = (cache[k] for k in ('values','gt_height','gt_valid','band'))
        supported = mask_numpy(fields['supported'])
        base = mask_numpy(fields['base'])
        eligible = base != -1e4
        assert np.array_equal(vals, model.guided.sweep.height_values.cpu().numpy())
        assert np.array_equal(eligible, cache['eligible']) and np.array_equal(supported,cache['supported'])
        votes = mask_numpy(fields['votes']) * (model.guided.strength / fields['votes'].shape[1])
        np.testing.assert_allclose(base,cache['logits'],atol=1e-4,rtol=1e-5)
        np.testing.assert_allclose(votes.sum(0), cache['depth_evidence'], atol=2e-4,rtol=1e-4)
        expected = cache['expected']
    full_band = roof_mask(sid,ds.image_hw)[0].numpy()
    colors = {k:rgb_numpy(v) for k,v in images.items()}
    contours = {k:measure_contours(rgb_numpy(target),image,ROOF_LINES[sid],
                        valid=mask_numpy(fields['valid_'+k.split('_')[1]]) if k.startswith('guided') else None)
                for k,image in colors.items()}
    pictures = {k:to_image(v.cpu()) for k,v in images.items()}
    pictures['target'] = to_image(target)
    preview(folder/(sid+'.png'), [(sid,pictures)], list(pictures), ds.image_hw)

    gt_tensor = torch.as_tensor(gt,device=fields['source'].device)[None,None]
    _, available_gt = per_source(inputs,gt_tensor,fields['source'],model.guided.depth.depth_values)
    avail_gt = available_gt[0,:,0].cpu().numpy()
    physical = gt_source_visibility(ds,i,gt,gt_valid,tolerance=2.)
    visible, occluded, known = (physical[k] & avail_gt for k in ('visible','occluded','depth_known'))
    band_valid = band & gt_valid & supported & eligible.any(axis=0) & (gt>=vals[0]) & (gt<=vals[-1])
    available = mask_numpy(fields['available'])
    stats = view_stats(vals,base,votes,available,eligible,gt,band_valid,visible,occluded,known)
    expected_soft = (mask_numpy(fields['probs']) * vals[:,None,None]).sum(0)
    archive=dict(values=vals, xy=np.argwhere(band_valid)[:,::-1],
              gt=gt[band_valid], expected=expected[band_valid], soft=expected_soft[band_valid],
              base=base[:,band_valid], contributions=votes[:,:,band_valid], available=available[:,:,band_valid],
              available_gt=avail_gt[:,band_valid], visible=visible[:,band_valid], occluded=occluded[:,band_valid],
              known=known[:,band_valid], attenuated=mask_numpy(fields['attenuated'])[:,:,band_valid])
    triggers=trigger_at_truth(vals,archive['gt'],archive['contributions'],archive['available'],
                              archive['attenuated'],archive['visible'],archive['occluded'])
    np.savez_compressed(folder/(sid+'.npz'),**archive)
    return dict(attribution=stats, triggers_at_nearest_bin=triggers, contours=contours, roof_cells=int(band_valid.sum()),
                roof_soft_error_sum=float(abs(expected_soft-gt)[band_valid].sum(dtype=np.float64)),
                roof_base_error_sum=float(abs(expected-gt)[band_valid].sum(dtype=np.float64)),
                roof_psnr=score_group(colors, list(colors),rgb_numpy(target),full_band)['psnr'])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    ds, sha = load_split('area2')
    prior=json.loads((MODES/'comparison.json').read_text(encoding='utf-8'))
    ref=json.loads((REFERENCE/'comparison.json').read_text(encoding='utf-8'))
    ckpt=REFERENCE/ref['fused_checkpoint']
    residual=RESIDUAL_RUN/'dav2.pt'
    if (sha != prior['manifest_sha256'] or digest(ckpt)!=prior['weights']['base_sha256']
            or digest(residual)!=prior['weights']['residual_sha256'] or len(ds.samples)!=20
            or [r['sample_id'] for r in ds.samples]!=[r['sample_id'] for r in prior['samples']]):
        raise ValueError('Frozen model or evaluation set changed')
    model=OutputBlendModel.from_state(torch.load(ckpt,map_location='cpu')).to(args.device)
    install_depth_feature_residual(model.guided,residual,ckpt)
    out=args.output or RUNS/('guided_view_evidence_area2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    rows=[]
    for i,rec in enumerate(ds.samples):
        inputs={k:v.to(args.device) for k,v in default_collate([ds[i]])['inputs'].items()}
        images,fields=predictive_control(model,inputs)
        target=target_rgb(ds,rec)
        sid=rec['sample_id']
        colors={k:rgb_numpy(v) for k,v in images.items()}
        full=score_group(colors,list(colors),rgb_numpy(target),np.ones(ds.image_hw,bool))['psnr']
        row=dict(sample_id=sid, source_ids=[s['id'] for s in rec['sources'][:3]], full_psnr=full)
        if sid in ROOF_LINES:
            row.update(roof_analysis(ds,i,inputs,model,fields,out,sid,images,target))
        for region in prior['samples'][i]['rgb']:
            for stage in ('guided','final'):
                old=prior['samples'][i]['rgb'][region][stage]['psnr']['mean']
                if abs(row[region+'_psnr'][stage+'_base']-old) > .001:
                    raise ValueError(f'{sid} {region} {stage} did not reproduce')
        rows.append(row)
        print(f'{i+1}/20 {sid}',flush=True)
    roof=[r for r in rows if 'attribution' in r]
    summary={}
    for key, group in [('full_psnr',rows),('roof_psnr',roof)]:
        summary[key]={}
        for stage in ('guided','final'):
            baseline=[r[key][stage+'_base'] for r in group]
            soft=[r[key][stage+'_soft'] for r in group]
            deltas=[a-b for a,b in zip(soft,baseline)]
            summary[key][stage]=dict(base=mean(baseline),soft=mean(soft),delta=mean(deltas),
                  wins=sum(d>1e-5 for d in deltas),ties=sum(abs(d)<=1e-5 for d in deltas),n=len(deltas))
    summary['contours']={k:_paired_contours(roof,(k+'_base',k+'_soft')) for k in ('guided','final')}
    summary['attribution']=add_statistics([r['attribution'] for r in roof])
    summary['triggers_at_nearest_bin']=add_statistics([r['triggers_at_nearest_bin'] for r in roof])
    save_json(out/'comparison.json',dict(manifest_sha256=sha,weights=prior['weights'],summary=summary,samples=rows,
              attribution_protocol=PROTOCOL,
              protocol='Source-only soft attenuation of negative height votes with strong predicted foreground '
                       'and another positive vote, fixed 3-view denominator. All-views baseline reproduced. '
                       'EXR classifications at actual target height are offline only. Native source tolerance 2. '
                       'Saved contributions include strength divided by number of cameras; XY are low-grid pixels.'))
    print(json.dumps(summary['roof_psnr']),flush=True)


if __name__=='__main__':
    main()
