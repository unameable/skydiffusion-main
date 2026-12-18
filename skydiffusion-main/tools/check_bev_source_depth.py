"""Training-only oracle test: source GT depth checks PREDICTED matching points."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from bev.dataset import WHUOMVSDataset,safe_relative
from tools.bev_confidence_metrics import apply_threshold,risk_summary
from tools.check_bev_confidence import digest,write_json

TOLERANCES=(1.,2.,4.)


def ratio(a,b):
    return float(a/b) if b else None


def assess(data, population, gate, area_mask=None):
    """GT restricts evaluation only. Selection and depth gate were computed earlier."""
    if area_mask is None: area_mask=np.ones_like(population)
    population=population & area_mask
    evaluated=population & data['valid']
    if not np.isfinite(data['matching_error'][evaluated]).all() or not np.isfinite(data['learned_error'][data['valid'] & area_mask]).all():
        raise ValueError('Nonfinite valid evaluation label')
    accepted=population & gate['accepted']
    kept=evaluated & accepted
    rejected=evaluated & ~accepted
    bad=evaluated & (data['matching_error']>10.)
    good=evaluated & (data['matching_error']<=10.)
    precise=evaluated & (data['matching_error']<=1.5625)
    all_valid=data['valid'] & area_mask
    # This is an oracle diagnostic on matching-grid errors, not a deployed model.
    hybrid=np.where(accepted,data['matching_error'],data['learned_error'])
    n=int(evaluated.sum())
    return {
        'inference_population_pixels':int(population.sum()),'evaluable_population_pixels':n,
        'accepted_inference_pixels':int(accepted.sum()),'accepted_evaluable_pixels':int(kept.sum()),
        'retained_population_fraction':ratio(kept.sum(),n),
        'retained_inference_population_fraction':ratio(accepted.sum(),population.sum()),
        'accepted_full_inference_grid_fraction':ratio(accepted.sum(),area_mask.sum()),
        'accepted_full_valid_grid_fraction':ratio(kept.sum(),all_valid.sum()),
        'bad10_population_pixels':int(bad.sum()),'bad10_rejected_pixels':int((bad & ~accepted).sum()),
        'bad10_rejection_fraction':ratio((bad & ~accepted).sum(),bad.sum()),
        'good_le10_population_pixels':int(good.sum()),'good_le10_retention_fraction':ratio((good & accepted).sum(),good.sum()),
        'precise_le_half_bin_pixels':int(precise.sum()),'precise_le_half_bin_retention_fraction':ratio((precise & accepted).sum(),precise.sum()),
        'baseline_matching':risk_summary(data['matching_error'],evaluated),
        'accepted_matching':risk_summary(data['matching_error'],kept),
        'accepted_learned_same_mask':risk_summary(data['learned_error'],kept),
        'rejected_matching':risk_summary(data['matching_error'],rejected),
        'rejected_learned_same_mask':risk_summary(data['learned_error'],rejected),
        'oracle_hybrid_full_valid_grid':risk_summary(hybrid,all_valid),
        'original_learned_full_valid_grid':risk_summary(data['learned_error'],all_valid),
        'fewer_than_two_model_in_bounds_fraction':ratio((evaluated & (gate['in_bounds_count']<2)).sum(),n),
        'fewer_than_two_known_depths_fraction':ratio((evaluated & (gate['comparable_count']<2)).sum(),n),
        'inference_rejection_counts':{
            'model_bounds_lt2':int((population & (gate['in_bounds_count']<2)).sum()),
            'bounds_ge2_known_depth_lt2':int((population & (gate['in_bounds_count']>=2) & (gate['comparable_count']<2)).sum()),
            'known_depth_ge2_agreement_lt2':int((population & (gate['comparable_count']>=2) & (gate['agreement_count']<2)).sum())},
    }


def preview(path,rows):
    h,w=rows[0]['selected'].shape
    titles=['target (reference)','frozen color selection','source-depth accepted','removed MAP bad10','removed MAP <=10']
    canvas=Image.new('RGB',(len(titles)*w*2,len(rows)*(h*2+26)),'white');draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(rows):
        imgs=[row['rgb']]
        masks=[row['selected'],row['selected'] & row['accepted'],
               row['selected'] & ~row['accepted'] & row['valid'] & (row['error']>10),
               row['selected'] & ~row['accepted'] & row['valid'] & (row['error']<=10)]
        for j,m in enumerate(masks):
            rgb=np.full((h,w,3),35,np.uint8);rgb[m]=[65,180,90] if j<2 else [225,75,45]
            imgs.append(rgb)
        for j,img in enumerate(imgs):
            x,y=j*w*2,i*(h*2+26)
            draw.text((x+2,y+3),row['id'] if j==0 else titles[j],fill='black')
            canvas.paste(Image.fromarray(img).resize((w*2,h*2),Image.Resampling.NEAREST),(x,y+26))
    canvas.save(path)


def main():
    from tools.bev_source_depth_gate import source_depth_gate
    import torch
    torch.set_num_threads(4)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('training_runs/bev_confidence_20261106'))
    p.add_argument('--train-manifest',type=Path,default=Path('G:/datasets/WHU_OMVS/train_baseline_64_20261021_v2/train_manifest.json'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): p.error('Use a new output directory')
    policy=json.loads((args.input/'policy.json').read_text(encoding='utf-8'))
    with np.load(args.input/'train_cache.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
    slices=json.loads((args.input/'train_samples.json').read_text(encoding='utf-8'))
    contract=policy['contract']; cfg=contract['model']
    if not np.isclose((cfg['z_max']-cfg['z_min'])/(cfg['height_bins']-1),3.125):
        raise ValueError('The half-bin evaluation category requires 3.125 height spacing')
    if policy['selected_score']!='negative_min_cost' or contract['num_views']!=3: raise ValueError('Unexpected policy')
    if digest(args.train_manifest)!=contract['train_manifest_sha256']: raise ValueError('Training manifest changed')
    if set(data['area'].tolist())!={'area1','area4','area5','area6'}: raise ValueError('Not training-only')
    ds=WHUOMVSDataset(contract['train_root'],args.train_manifest,'train',include_supervision=False,
                      image_hw=tuple(contract['image_hw']),num_views=3)
    hw=tuple(d//cfg['match_stride'] for d in contract['image_hw'])
    selected=apply_threshold(data['score_negative_min_cost'],data['eligible'],policy['thresholds']['0.4']['threshold'])
    if int(selected.sum())!=policy['thresholds']['0.4']['kept_count']: raise ValueError('Frozen population changed')
    if len(slices)!=64 or len(contract['train_indices'])!=64: raise ValueError('Require train64')
    chunks={str(t):[] for t in TOLERANCES}; rows=[]; previous=0
    args.output.mkdir(parents=True)
    for entry,index in zip(slices,contract['train_indices']):
        start,end=entry['start'],entry['end']; sl=slice(start,end)
        if start!=previous or end-start!=int(np.prod(hw)): raise ValueError('Invalid cache slices')
        if ds.samples[index]['sample_id']!=entry['id'] or not np.all(data['area'][sl]==entry['area']):
            raise ValueError('Sample ID or area mismatch')
        previous=end
        height=data['matching_height'][sl].reshape(hw)
        # Deliberately NOT data['valid']: no target label influences geometry or gating.
        candidate=data['eligible'][sl].reshape(hw) & np.isfinite(height)
        for tolerance in TOLERANCES:
            gate=source_depth_gate(ds,index,height,candidate,tolerance=tolerance)
            chunks[str(tolerance)].append({k:np.asarray(gate[k]).ravel() for k in
                ['accepted','agreement_count','comparable_count','in_bounds_count']})
            if tolerance==2. and len(rows)<4:
                rec=ds.samples[index]
                with Image.open(ds.root/rec['area']/'images'/safe_relative(rec['target']['name'])) as im:
                    rgb=np.asarray(im.convert('RGB').resize((hw[1],hw[0]),Image.Resampling.BILINEAR))
                rows.append({'id':entry['id'],'rgb':rgb,'selected':selected[sl].reshape(hw),
                             'accepted':gate['accepted'],'valid':data['valid'][sl].reshape(hw),
                             'error':data['matching_error'][sl].reshape(hw)})
        print(entry['id'],flush=True)
    if previous!=len(selected): raise ValueError('Incomplete sample mapping')
    report={'oracle':True,'deployable':False,'primary_tolerance':2.,'tolerances':list(TOLERANCES),
            'sample_count':64,'matching_hw':list(hw),'contract':contract,
            'parent_policy_sha256':digest(args.input/'policy.json'),
            'train_cache_sha256':digest(args.input/'train_cache.npz'),
            'train_samples_sha256':digest(args.input/'train_samples.json'),
            'source_sha256':{name:digest(Path(__file__).resolve().parents[1]/name) for name in
                ['tools/check_bev_source_depth.py','tools/bev_source_depth_gate.py','tools/bev_matching_visibility.py']},
            'notes':[
                'TRAIN ONLY. No validation data, training, fusion activation, or model changes.',
                'Source native EXR camera-Z is oracle information, not available to RGB-only deployment.',
                'Check the PREDICTED cached MAP height, not the GT target point. Target depth/errors never enter the guard.',
                'Require at least two known in-model-bounds source depths within the fixed absolute camera-Z tolerance.',
                'Primary tolerance=2, sensitivity=1/4 original units, set before the experiment. No best tolerance is selected.',
                'All-eligible and frozen color-threshold40 populations are separate. Error labels only restrict reporting.',
                'Good<=10 is a coarse category; precise<=1.5625 (half a 3.125 height bin) is separately reported.',
                'Hybrid errors choose MAP where guard passes and old learned height elsewhere at 48x96, before upsampling/rendering.',
                'Coverage denominators are all valid AND in-height-range GT. Source unknown/out-of-bounds abstains.',
                'Inference-grid coverage is separately reported without GT masks. Inference rejection counts form disjoint categories; evaluable bounds/known-depth fractions overlap.',
                'Two source surfaces may agree on a different surface along the target ray; this guard does not prove target first-surface visibility.',
                'Real source depth noise, quantized MAP height and nearest depth sampling can reject otherwise accurate points.'
            ],'results':{}}
    counts={}
    for tolerance in TOLERANCES:
        key=str(tolerance)
        gate={k:np.concatenate([x[k] for x in chunks[key]]) for k in chunks[key][0]}
        counts.update({key+'_'+k:v for k,v in gate.items()})
        populations={'all_eligible':data['eligible'],'frozen_color40':selected}
        report['results'][key]={}
        for name,population in populations.items():
            areas={a:assess(data,population,gate,data['area']==a) for a in ['area1','area4','area5','area6']}
            samples=[]
            for entry in slices:
                m=np.zeros_like(selected); m[entry['start']:entry['end']]=True
                samples.append({'id':entry['id'],'area':entry['area'],**assess(data,population,gate,m)})
            report['results'][key][name]={'aggregate':assess(data,population,gate),'areas':areas,'samples':samples}
    np.savez_compressed(args.output/'gate_counts.npz',**counts)
    write_json(args.output/'report.json',report)
    preview(args.output/'train_first4_tolerance2.png',rows)
    print('Saved',args.output,flush=True)


if __name__=='__main__': main()
