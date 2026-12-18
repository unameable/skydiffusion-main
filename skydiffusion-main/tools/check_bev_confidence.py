"""Train-region calibrated confidence audit with a frozen validation policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from bev.dataset import WHUOMVSDataset
from bev.multiview import MultiViewHeightWarp, candidate_statistics
from tools.bev_matching_visibility import load_matching_truth
from tools.bev_matching_confidence import confidence_features
from tools.bev_confidence_metrics import select_threshold, apply_threshold, risk_summary

FRACTIONS=[.1,.2,.4,.6,.8,1.]
SELECTION_FRACTIONS=[.4,.6]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def summarize(data, selection, population=None):
    if population is None: population=np.ones_like(data['eligible'])
    selected=selection & population
    valid=data['valid'] & population
    eligible=data['eligible'] & population
    scored=selected & valid
    base=eligible & valid
    return {'selected_score_pixels':int(selected.sum()),
            'population_pixels':int(population.sum()),
            'score_coverage':float(selected.sum()/population.sum()) if population.any() else None,
            'eligible_coverage':float(selected.sum()/eligible.sum()) if eligible.any() else None,
            'valid_gt_coverage':float(scored.sum()/valid.sum()) if valid.any() else None,
            'matching':risk_summary(data['matching_error'],scored),
            'learned_same_mask':risk_summary(data['learned_error'],scored),
            'random_eligible_expectation':risk_summary(data['matching_error'],base),
            'eligible_learned':risk_summary(data['learned_error'],base)}


@torch.no_grad()
def collect(model, contract, meta, split, output):
    manifest=meta['args'][split+'_manifest']
    if digest(manifest)!=contract[split+'_manifest_sha256']: raise ValueError('Manifest changed')
    ds=WHUOMVSDataset(contract[split+'_root'],manifest,split,include_supervision=False,
                      image_hw=tuple(contract['image_hw']),num_views=3)
    indices=contract['train_indices'] if split=='train' else list(range(len(ds)))
    hw=tuple(x//model.config['match_stride'] for x in contract['image_hw'])
    chunks=[];ids=[];slices=[];offset=0
    for index in indices:
        sample=ds[index]; inputs=default_collate([sample])['inputs']
        stats=candidate_statistics(inputs,model.height_values,model.config['match_stride'])
        feat=confidence_features(stats['cost'][0],model.height_values,stats['count'][0],
                                 temperature=model.config['temperature'])
        learned,_,_=model.select(stats,True)
        # Features and eligibility are already computed before any GT read.
        truth,valid,_=load_matching_truth(ds,index,hw)
        valid=valid & (truth>=model.height_values[0]) & (truth<=model.height_values[-1])
        arrays={k:feat[k].numpy().ravel() for k in ['matching_height','eligible','finite_count','winner_support']}
        arrays.update({'score_'+k:v.numpy().ravel() for k,v in feat['scores'].items()})
        arrays.update(valid=valid.numpy().ravel(),matching_error=(feat['matching_height']-truth).abs().numpy().ravel(),
                      learned_error=(learned[0]-truth).abs().numpy().ravel(),
                      learned_height=learned[0].numpy().ravel(),
                      area=np.repeat(ds.samples[index]['area'],truth.numel()))
        chunks.append(arrays); ids.append(sample['sample_id'])
        slices.append({'id':sample['sample_id'],'area':ds.samples[index]['area'],'start':offset,'end':offset+truth.numel()})
        offset+=truth.numel()
        print(split,sample['sample_id'],flush=True)
    if ids!=meta[split+'_sample_ids']: raise ValueError('Sample order changed')
    data={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    np.savez_compressed(output/(split+'_cache.npz'),**data)
    write_json(output/(split+'_samples.json'),slices)
    return data,slices


def calibrate(data):
    """LOAO score selection, all thresholds depend only on calibration-side scores."""
    areas=sorted(set(data['area'].tolist()))
    if len(areas)!=4: raise ValueError('Expected four training areas')
    candidates=sorted(k[6:] for k in data if k.startswith('score_'))
    all_candidates={}
    for name in candidates:
        scores=data['score_'+name]; fold_rows=[]
        for area in areas:
            calibration=data['area']!=area; held=~calibration
            points=[]
            for fraction in SELECTION_FRACTIONS:
                threshold=select_threshold(scores,data['eligible'] & calibration,fraction)
                chosen=apply_threshold(scores,data['eligible'],threshold['threshold'])
                summary=summarize(data,chosen,held)
                random=summary['random_eligible_expectation']; matching=summary['matching']
                points.append({'fraction':fraction,'calibration':threshold,'evaluation':summary,
                               'bad10_reduction':random['bad10_fraction']-matching['bad10_fraction'] if matching['n'] else None,
                               'mae_reduction':random['mae']-matching['mae'] if matching['n'] else None})
            complete=all(p['bad10_reduction'] is not None for p in points)
            fold_rows.append({'area':area,'points':points,
                              'mean_bad10_reduction':float(np.mean([p['bad10_reduction'] for p in points])) if complete else None,
                              'mean_mae_reduction':float(np.mean([p['mae_reduction'] for p in points])) if complete else None})
        complete=all(r['mean_bad10_reduction'] is not None for r in fold_rows)
        all_candidates[name]={'folds':fold_rows,
                              'complete_folds':complete,
                              'mean_bad10_reduction':float(np.mean([r['mean_bad10_reduction'] for r in fold_rows])) if complete else None,
                              'mean_mae_reduction':float(np.mean([r['mean_mae_reduction'] for r in fold_rows])) if complete else None,
                              'positive_bad10_areas':sum(r['mean_bad10_reduction'] is not None and r['mean_bad10_reduction']>0 for r in fold_rows)}
    # Deterministic lexicographic score name breaks exact objective ties.
    available=[k for k in candidates if all_candidates[k]['complete_folds']]
    if not available:
        return {'selected_score':None,'train_oof_gate_passed':False,'candidates':all_candidates,
                'thresholds':{},'failure':'No score has evaluable selections in all held-area operating points.'}
    selected=sorted(available,key=lambda k:(-all_candidates[k]['mean_bad10_reduction'],k))[0]
    best=all_candidates[selected]
    usable=best['mean_bad10_reduction']>0 and best['mean_mae_reduction']>0 and best['positive_bad10_areas']>=3
    thresholds={str(f):select_threshold(data['score_'+selected],data['eligible'],f) for f in FRACTIONS}
    return {'selected_score':selected,'train_oof_gate_passed':bool(usable),
            'selection_objective':'Equal-area mean reduction in >10-unit error rate at train-calibrated eligible coverages 40% and 60%',
            'gate':'Positive mean bad10 and MAE reduction, bad10 reduction positive in at least 3 of 4 training areas',
            'candidates':all_candidates,'thresholds':thresholds,
            'notes':['No validation data are read before saving this policy.',
                     'The base model was trained on all 64 training images; LOAO isolates confidence calibration/selection only, not base-model training.',
                     'This small four-area study selects among four prespecified score families, not a new trained network.',
                     'Threshold quantiles use all eligible inference-side pixels, irrespective of GT validity; all score ties are retained.']}


def evaluate_policy(data,samples,policy):
    score=data['score_'+policy['selected_score']]
    curves=[]
    for fraction in FRACTIONS:
        threshold=policy['thresholds'][str(fraction)]['threshold']
        selected=apply_threshold(score,data['eligible'],threshold)
        row={'requested_train_keep':fraction,'frozen_threshold':threshold,**summarize(data,selected)}
        row['samples']=[]
        for sample in samples:
            mask=np.zeros_like(selected);mask[sample['start']:sample['end']]=True
            row['samples'].append({'id':sample['id'],'area':sample['area'],**summarize(data,selected,mask)})
        # Support/finite-count groups do not use visibility GT.
        row['strata']={name:summarize(data,selected,mask) for name,mask in {
            'winner_support2':data['winner_support']==2,'winner_support3':data['winner_support']==3,
            'finite_candidates3to9':(data['finite_count']>=3)&(data['finite_count']<10),
            'finite_candidates_ge10':data['finite_count']>=10}.items()}
        curves.append(row)
    return {'eligible_fraction':float(data['eligible'].mean()),'valid_gt_pixels':int(data['valid'].sum()),
            'all_eligible':summarize(data,data['eligible']), 'frozen_threshold_curve':curves}


def plot_curves(path,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for split,color in [('train','#2166ac'),('val','#b2182b')]:
        points=report['splits'][split]['frozen_threshold_curve']
        x=[p['valid_gt_coverage']*100 for p in points]
        for ax,key,label in [(axes[0],'mae','Matching height MAE'),(axes[1],'bad10_fraction','Fraction of errors >10 units')]:
            ax.plot(x,[p['matching'][key] for p in points],'o-',color=color,label=split+' fixed thresholds')
            baseline=report['splits'][split]['all_eligible']['matching'][key]
            ax.axhline(baseline,color=color,linestyle=':',label=split+' random eligible')
            ax.set(xlabel='Selected fraction of valid GT pixels (%)',ylabel=label)
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Source-only confidence: '+report['policy']['selected_score']+' (not RGB performance)')
    fig.savefig(path,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('training_runs/bev_mv3_20261105'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Use a new output directory')
    torch.set_num_threads(4)
    meta=json.loads((args.run/'run_config.json').read_text(encoding='utf-8'))
    state=torch.load(args.run/'last.pt',map_location='cpu')
    contract=state['contract']
    if state['kind']!='multiview_height' or state['step']!=2000 or contract!=meta['contract']:
        raise ValueError('Expected original formal checkpoint')
    model=MultiViewHeightWarp(**contract['model']).eval();model.load_state_dict(state['model'])
    args.output.mkdir(parents=True)
    train,train_samples=collect(model,contract,meta,'train',args.output)
    policy=calibrate(train)
    policy.update(checkpoint_sha256=digest(args.run/'last.pt'),contract=contract,
                  source_sha256={p:digest(Path(__file__).resolve().parents[1]/p) for p in
                  ['tools/check_bev_confidence.py','tools/bev_matching_confidence.py','tools/bev_confidence_metrics.py',
                   'tools/bev_matching_visibility.py','bev/multiview.py']})
    write_json(args.output/'policy.json',policy)
    frozen=digest(args.output/'policy.json')
    print('POLICY FROZEN',policy['selected_score'],'train gate',policy['train_oof_gate_passed'],flush=True)
    if policy['selected_score'] is None:
        write_json(args.output/'report.json',{'policy_sha256':frozen,'policy':policy,'splits':{},'status':'training calibration failed; validation unopened'})
        return
    val,val_samples=collect(model,contract,meta,'val',args.output)
    if frozen!=digest(args.output/'policy.json'): raise RuntimeError('Policy changed during validation')
    report={'policy_sha256':frozen,'policy':policy,'splits':{
        'train':evaluate_policy(train,train_samples,policy),'val':evaluate_policy(val,val_samples,policy)}}
    write_json(args.output/'report.json',report)
    plot_curves(args.output/'risk_coverage.png',report)
    print('Saved',args.output,flush=True)


if __name__=='__main__': main()
