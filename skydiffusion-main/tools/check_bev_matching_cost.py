"""Offline cost-ranking diagnosis at the native matching grid; never a model score."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate
from PIL import Image, ImageDraw
from bev.dataset import WHUOMVSDataset
from bev.multiview import MultiViewHeightWarp, candidate_statistics, sample_heights


def rank_cost(cost, values, truth):
    """D,H,W cost; ties within absolute 1e-8 are explicit, missing is never zero."""
    finite = torch.isfinite(cost)
    cost = torch.where(finite, cost, torch.full_like(cost, float('inf')))
    count = finite.sum(0)
    nearest = (values[:, None, None]-truth).abs().argmin(0)
    ids = torch.arange(len(values))[:, None, None]
    near = (ids-nearest).abs() <= 1
    nc = cost.gather(0, nearest[None])[0]
    bc = cost.masked_fill(~near, float('inf')).amin(0)
    best = cost.amin(0)
    tied = finite & ((cost-best[None]).abs() <= 1e-8)
    ntie = tied.sum(0).clamp_min(1)
    near_count=(finite & near).sum(0)
    miss=torch.ones_like(truth)
    for i in range(5):
        factor=(count-near_count-i).clamp_min(0)/(count-i).clamp_min(1)
        miss=miss*torch.where(count>i,factor,torch.ones_like(factor))
    abs_error = (values[:, None, None]-truth).abs()
    out = {'finite_candidates': count.float(), 'any_finite': count > 0,
           'nearest_finite': torch.isfinite(nc), 'neighborhood_finite': torch.isfinite(bc),
           'minimum_tie_count': tied.sum(0).float(),
           'cost_min_height_error': (abs_error*tied).sum(0)/ntie,
           'cost_min_near_hit': (tied & near).sum(0)/ntie,
           'random_finite_near_hit': (finite & near).sum(0)/count.clamp_min(1),
           'random_finite_top5_near_hit': 1-miss,
           'nearest_cost': nc, 'near_best_cost': bc,
           'cost_range': cost.masked_fill(~finite, -float('inf')).amax(0)-best}
    for name, reference in [('nearest',nc), ('near',bc)]:
        good = torch.isfinite(reference)
        lower = (finite & (cost < reference[None]-1e-8)).sum(0)
        equal = (finite & ((cost-reference[None]).abs() <= 1e-8)).sum(0)
        # For a neighborhood, rank the FIRST of its members in a tied block.
        equal_near = (finite & near & ((cost-reference[None]).abs() <= 1e-8)).sum(0)
        worst = lower+equal if name=='nearest' else lower+equal-equal_near+1
        out[name+'_rank_best'] = (1+lower).float()
        out[name+'_rank_worst'] = worst.float()
        out[name+'_rank_fraction'] = lower/count.clamp_min(1)
        out[name+'_top5_possible'] = good & (lower < 5)
        out[name+'_top5_guaranteed'] = good & (worst <= 5)
    return out


def pooled_cost(raw, comparable):
    usable=comparable & torch.isfinite(raw)
    num=F.avg_pool2d(torch.where(usable,raw,torch.zeros_like(raw))[:,None],3,1,1)
    den=F.avg_pool2d(usable.float()[:,None],3,1,1)
    return (num/den.clamp_min(1e-8))[:,0].masked_fill(~usable,float('inf'))


def regions(base, bounds, known, residual, tolerance):
    known = known & np.isfinite(residual)
    visible = bounds & known & (np.abs(residual) <= tolerance)
    occ = bounds & known & (residual > tolerance)
    front = bounds & known & (residual < -tolerance)
    n = bounds.sum(0)
    unknown = (bounds & ~known).any(0)
    two = visible.sum(0) >= 2
    return {'all':base, 'visible_ge2':base & two,
            'visible_all3':base & (visible.sum(0)==3),
            'visible_ge2_with_occluded':base & two & occ.any(0),
            'coverage_lt2':base & (n<2),
            'coverage_ge2_unknown_depth':base & (n>=2) & unknown,
            'known_coverage_ge2_visible_lt2':base & (n>=2) & ~unknown & ~two,
            'any_occluded':base & occ.any(0), 'any_front_mismatch':base & front.any(0)}


def stat(x, mask):
    use = mask & np.isfinite(x)
    a=np.asarray(x[use],dtype=np.float64)
    return {'n':int(use.sum()),'mean':float(a.mean()) if a.size else None,
            'median':float(np.median(a)) if a.size else None,
            'p90':float(np.percentile(a,90)) if a.size else None}


def describe(arr, masks):
    masks=dict(masks)
    if 'support' in arr:
        base=masks['all']; support=arr['support']
        masks.update({
            'nearest_bin_count2':base & (support['nearest_count']==2),
            'nearest_bin_count3':base & (support['nearest_count']==3),
            'nearest_bin_count_lt2':base & (support['nearest_count']<2),
            'candidate_count_mixes2and3':base & support['mixed23'],
            'visible_ge2_nearest_count2':masks['visible_ge2'] & (support['nearest_count']==2),
            'visible_ge2_nearest_count3':masks['visible_ge2'] & (support['nearest_count']==3)})
    report={}
    for name, mask in masks.items():
        row={'pixels':int(mask.sum()),'methods':{}}
        for method, fields in arr['methods'].items():
            any_mask=mask & fields['any_finite']
            near_mask=mask & fields['neighborhood_finite']
            nearest_mask=mask & fields['nearest_finite']
            common=nearest_mask  # same pixels for cost, plane, prior and learned errors
            metrics={}
            for key, value in fields.items():
                m = (nearest_mask if key.startswith('nearest_') and key!='nearest_finite' else
                     near_mask if key.startswith('near_') else any_mask)
                if key in ('any_finite','nearest_finite','neighborhood_finite','finite_candidates'): m=mask
                if key.endswith('_top5_possible') or key.endswith('_top5_guaranteed'): m=any_mask
                metrics[key]=stat(value,m)
            metrics['common_nearest_comparable_errors']={
                'cost_min':stat(fields['cost_min_height_error'], common),
                **{key:stat(value,common) for key,value in arr['height_errors'].items()}}
            row['methods'][method]=metrics
        report[name]=row
    return report


def preview(path, rows):
    h,w=rows[0]['truth'].shape
    titles=['target','GT visible sources / 3','nearest GT cost rank','cost-min height error / 25','learned height error / 25']
    canvas=Image.new('RGB',(w*2*len(titles),(h*2+26)*len(rows)),'white')
    draw=ImageDraw.Draw(canvas)
    for r,row in enumerate(rows):
        fields=row['arrays']['methods']['pooled_variance']
        rank=fields['nearest_rank_fraction'].copy()
        rank[~fields['nearest_finite']]=np.nan
        error=fields['cost_min_height_error'].copy()/25
        error[~fields['any_finite']]=np.nan
        values=[row['visible']/3,rank,error,
                row['arrays']['height_errors']['learned']/25]
        imgs=[row['rgb']]
        for value in values:
            a=np.clip(np.nan_to_num(value),0,1)
            color=np.stack([a,1-a,np.zeros_like(a)],-1)
            color[~np.isfinite(value)]=.5
            color[~row['valid']]=.5
            imgs.append((color*255).round().astype(np.uint8))
        for c,img in enumerate(imgs):
            x,y=c*w*2,r*(h*2+26)
            draw.text((x+2,y+2),row['id'] if c==0 else titles[c],fill='black')
            canvas.paste(Image.fromarray(img).resize((w*2,h*2),Image.Resampling.NEAREST),(x,y+26))
    canvas.save(path)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.no_grad()
def main():
    from tools.bev_matching_visibility import load_matching_truth, gt_source_visibility
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('training_runs/bev_mv3_20261105'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Use a new output directory')
    torch.set_num_threads(args.threads)
    meta=json.loads((args.run/'run_config.json').read_text(encoding='utf-8'))
    state=torch.load(args.run/'last.pt',map_location='cpu')
    contract=state['contract']
    if contract!=meta['contract'] or state['step']!=2000 or contract['num_views']!=3:
        raise ValueError('Expected the formal 3-view step-2000 checkpoint')
    model=MultiViewHeightWarp(**contract['model']).eval()
    model.load_state_dict(state['model'])
    values=model.height_values
    hw=tuple(n//model.config['match_stride'] for n in contract['image_hw'])
    args.output.mkdir(parents=True)
    report={'checkpoint':str(args.run/'last.pt'),'checkpoint_sha256':digest(args.run/'last.pt'),
            'contract':contract,'matching_hw':hw,'tolerances':[.5,1.,2.],
            'source_sha256':{name:digest(Path(__file__).resolve().parents[1]/name) for name in
                             ['tools/check_bev_matching_cost.py','tools/bev_matching_visibility.py','bev/multiview.py']},
            'notes':[
                'Offline GT diagnostic; no training or checkpoint changes, no area3 access.',
                'GT depth sampled directly at native matching pixel centres, not averaged or twice resized.',
                'Visibility is nearest original-source camera-Z depth agreement, not guaranteed physical visibility. Tolerances use original units.',
                'Cost uses only source RGB/calibration. Exact GT is used for region labels and ranking targets only.',
                'Near means nearest height bin and its adjacent bins (up to 1.5 bin widths from GT); nearest-bin rank also reported.',
                'Costs tied within absolute 1e-8 receive rank intervals; neighborhood ranks refer to its first member. Minimum height error/hit averages uniformly over minimum ties, never first-index argmin.',
                'Top5 hit depends on finite candidate count; random-finite near-hit and counts are reported.',
                'Top1/top5 and random baselines share the any-finite mask; missing GT neighborhoods count as misses. Rank values themselves condition on an available GT candidate/neighborhood.',
                'Common-nearest-comparable errors use the same pixel mask for all four estimators. Learned/prior are pre-upsampling heights.',
                'raw_variance removes local smoothing; pooled_pair_normalized multiplies raw variance by (2/3)*n/(n-1) before identical smoothing (n=3 unchanged, n=2 times 4/3).',
                'Metrics aggregate matching-grid pixels; per-image results also provided. Regions overlap unless explicitly named coverage groups.',
                'Visibility labels apply at exact GT, not every candidate or the RGB interpolation footprint.'
            ],'splits':{}}
    for split in ['val','train']:
        manifest=meta['args'][split+'_manifest']
        if digest(manifest)!=contract[split+'_manifest_sha256']: raise ValueError('Manifest changed')
        ds=WHUOMVSDataset(contract[split+'_root'],manifest,split,include_supervision=False,
                          image_hw=tuple(contract['image_hw']),num_views=3)
        indices=contract['train_indices'] if split=='train' else list(range(len(ds)))
        samples=[]; collected=[]; bounds_all=[]; known_all=[]; residual_all=[]; base_all=[]; rows=[]
        for index in indices:
            sample=ds[index]
            inputs=default_collate([sample])['inputs']
            truth, valid, rgb=load_matching_truth(ds,index,hw)
            truth=torch.as_tensor(truth,dtype=torch.float32)
            valid=np.asarray(valid,dtype=bool)
            vis=gt_source_visibility(ds,index,truth,valid,tolerance=1.)
            _,gt_bounds=sample_heights(inputs,truth[None,None])
            bounds=gt_bounds[0,:,0].numpy() & np.asarray(vis['in_bounds'])
            known=np.asarray(vis['depth_known']); residual=np.asarray(vis['residual'])
            base=valid & (truth.numpy()>=float(values[0])) & (truth.numpy()<=float(values[-1]))
            stats=candidate_statistics(inputs,values,model.config['match_stride'])
            raw=stats['variance'][0].mean(1); comp=stats['comparable'][0]; count=stats['count'][0]
            costs={'pooled_variance':stats['cost'][0],
                   'raw_variance':raw.masked_fill(~comp,float('inf')),
                   'pooled_pair_normalized':pooled_cost(raw*(2./3.)*count/count.sub(1).clamp_min(1),comp)}
            learned,_,_=model.select(stats,True)
            prior,_,_=model.select(stats,False)
            arr={'methods':{name:{k:v.numpy() for k,v in rank_cost(cost,values,truth).items()} for name,cost in costs.items()},
                 'support':{'nearest_count':count.gather(0,(values[:,None,None]-truth).abs().argmin(0)[None])[0].numpy(),
                            'mixed23':((count==2).any(0) & (count==3).any(0)).numpy()},
                 'height_errors':{'plane':(truth-model.config['plane_z']).abs().numpy(),
                                  'prior':(truth-prior[0]).abs().numpy(),'learned':(truth-learned[0]).abs().numpy()}}
            masks=regions(base,bounds,known,residual,1.)
            samples.append({'id':sample['sample_id'],'valid_gt':int(valid.sum()),'in_range_gt':int(base.sum()),
                            'visibility_source_hw':np.asarray(vis['source_hw']).tolist(),
                            'regions':describe(arr,masks)})
            collected.append(arr); bounds_all.append(bounds.reshape(3,-1)); known_all.append(known.reshape(3,-1))
            residual_all.append(residual.reshape(3,-1)); base_all.append(base.ravel())
            if len(rows)<4:
                rows.append({'id':sample['sample_id'],'rgb':rgb,'truth':truth.numpy(),'valid':base,'arrays':arr,
                             'visible':(bounds & known & (np.abs(residual)<=1.)).sum(0)})
            print(split,sample['sample_id'],flush=True)
        if [s['id'] for s in samples]!=meta[split+'_sample_ids']: raise ValueError('Sample order changed')
        aggregate={'methods':{name:{k:np.concatenate([a['methods'][name][k].ravel() for a in collected])
                                 for k in collected[0]['methods'][name]} for name in collected[0]['methods']},
                   'support':{k:np.concatenate([a['support'][k].ravel() for a in collected]) for k in collected[0]['support']},
                   'height_errors':{k:np.concatenate([a['height_errors'][k].ravel() for a in collected])
                                    for k in collected[0]['height_errors']}}
        base=np.concatenate(base_all); bounds=np.concatenate(bounds_all,1)
        known=np.concatenate(known_all,1); residual=np.concatenate(residual_all,1)
        summaries={str(t):describe(aggregate,regions(base,bounds,known,residual,t)) for t in [.5,1.,2.]}
        result={'sample_count':len(samples),'valid_in_range_pixels':int(base.sum()),'by_visibility_tolerance':summaries,'samples':samples}
        report['splits'][split]=result
        preview(args.output/(split+'.png'),rows)
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print('COMPLETE',split,flush=True)
    print('Saved',args.output,flush=True)


if __name__=='__main__': main()
