"""Training-only admission test for hard matching-height fusion.

Six prespecified candidates are evaluated once. This program never opens a
validation cache/dataset and never relaxes failed requirements.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.bev_confidence_metrics import select_threshold, apply_threshold, risk_summary
from tools.check_bev_confidence import digest,write_json

KEEP_FRACTIONS=(.1,.2,.4)
MIN_COVERAGE=.05


def fusion_population(data,support):
    if support not in ('any','three'): raise ValueError('Unknown support rule')
    return data['eligible'] & ((data['winner_support']==3) if support=='three' else True)


def paired_summary(data,selected,population):
    valid=population & data['valid']
    mask=selected & valid
    matching=risk_summary(data['matching_error'],mask)
    learned=risk_summary(data['learned_error'],mask)
    if matching['n']!=int(mask.sum()) or learned['n']!=int(mask.sum()):
        raise ValueError('Valid selected points must have finite paired errors')
    result={'population_valid_pixels':int(valid.sum()),'selected_pixels':int((selected & population).sum()),
            'coverage_valid_in_range':float(mask.sum()/valid.sum()) if valid.any() else None,
            'matching':matching,'learned':learned}
    reasons=[]
    if not matching['n']: reasons.append('empty_selection')
    if result['coverage_valid_in_range'] is None or result['coverage_valid_in_range']<MIN_COVERAGE:
        reasons.append('coverage_below_5_percent')
    if matching['n']:
        if matching['mae']>=learned['mae']: reasons.append('mae_not_improved')
        if matching['bad10_fraction']>learned['bad10_fraction']+1e-9: reasons.append('bad10_increased')
        if matching['p90']>learned['p90']+1e-9: reasons.append('p90_increased')
    return {**result,'passed':not reasons,'reasons':reasons}


def calibrate_fusion(data):
    areas=sorted(set(data['area'].tolist()))
    if areas!=['area1','area4','area5','area6']: raise ValueError('Expected training areas only')
    scores=data['score_negative_min_cost']
    candidates={}
    for support in ['any','three']:
        eligible=fusion_population(data,support)
        for fraction in KEEP_FRACTIONS:
            name=support+'_keep'+str(round(fraction*100))
            folds=[]
            for area in areas:
                held=data['area']==area
                calibrated=select_threshold(scores,eligible & ~held,fraction)
                selected=apply_threshold(scores,eligible,calibrated['threshold'])
                folds.append({'area':area,'calibration':calibrated,
                              **paired_summary(data,selected,held)})
            candidates[name]={'support':support,'requested_calibration_keep':fraction,'folds':folds,
                              'passed':all(x['passed'] for x in folds),
                              'mean_held_coverage':float(np.mean([x['coverage_valid_in_range'] or 0. for x in folds]))}
    accepted=[k for k,v in candidates.items() if v['passed']]
    selected_name=sorted(accepted,key=lambda k:(-candidates[k]['mean_held_coverage'],k))[0] if accepted else None
    result={'accepted':bool(accepted),'selected_name':selected_name,'score':'negative_min_cost',
            'support':None,'threshold':None,'candidates':candidates,
            'protocol':{'keep_fractions':list(KEEP_FRACTIONS),'support_rules':['any','three'],
                        'minimum_per_area_valid_in_range_coverage':MIN_COVERAGE,
                        'requirements':'Every held training area: lower paired MAE, non-increasing bad10 and P90, coverage >=5%',
                        'tie_break':'Maximum equal-area mean held coverage, then candidate name',
                        'validation_access':'None; only the training cache is opened',
                        'scope':'Gate applies to matching-grid errors before spatial upsampling; RGB outcomes still require separate evaluation'}}
    if accepted:
        chosen=candidates[selected_name]
        calibration=select_threshold(scores,fusion_population(data,chosen['support']),chosen['requested_calibration_keep'])
        result.update(support=chosen['support'],threshold=calibration['threshold'],final_calibration=calibration)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confidence-run',type=Path,default=Path('training_runs/bev_confidence_20261106'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Use a new output directory')
    previous=json.loads((args.confidence_run/'policy.json').read_text(encoding='utf-8'))
    if previous['selected_score']!='negative_min_cost': raise ValueError('Expected frozen score family')
    cache_path=args.confidence_run/'train_cache.npz'
    with np.load(cache_path,allow_pickle=False) as source:
        data={k:source[k] for k in source.files}
    policy=calibrate_fusion(data)
    policy.update(parent_policy_sha256=digest(args.confidence_run/'policy.json'),
                  train_cache_sha256=digest(cache_path),checkpoint_sha256=previous['checkpoint_sha256'],
                  contract=previous['contract'],source_sha256={p:digest(Path(__file__).resolve().parents[1]/p) for p in
                      ['tools/calibrate_bev_fusion.py','tools/bev_confidence_metrics.py']},
                  notes=['No score family, threshold or support condition was chosen using this round of validation data.',
                         'This is an exploratory extension suggested by prior development diagnostics, not an untouched holdout experiment.',
                         'The frozen base model saw all four training areas; held areas isolate only threshold calibration.',
                         'Support means source in-bounds count, not visibility. GT is used only for paired evaluation.',
                         'No passing candidate means no fusion evaluation or relaxed threshold search in this run.'])
    args.output.mkdir(parents=True)
    write_json(args.output/'policy.json',policy)
    for name,row in policy['candidates'].items():
        print(name,'PASS' if row['passed'] else 'FAIL',[(x['area'],x['reasons']) for x in row['folds']],flush=True)
    print('ACCEPTED',policy['accepted'],'SELECTED',policy['selected_name'],flush=True)


if __name__=='__main__': main()
