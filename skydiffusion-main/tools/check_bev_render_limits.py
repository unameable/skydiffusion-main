"""Frozen-height rendering controls: source-color medoid and GT height resolution."""
import argparse
import json
import os
import sys
from pathlib import Path
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset
from bev.baseline import scaled_intrinsics
from bev.height import target_world_height, inverse_warp
from bev.multiview import multiview_render, sample_heights
from compare_bev_multiview import open_checkpoint, first_view
from compare_bev_height import digest, scores, mean_metrics, to_image, preview


def color_medoid(colors, valid, fill):
    """Choose existing RGB with least total L1 distance; average exact ties.

    colors B,V,3,H,W, valid B,V,H,W; no GT, ordering, or tunable rejection threshold.
    A tie for two views necessarily retains their arithmetic mean.
    """
    distance=(colors[:,:,None]-colors[:,None,:]).abs().mean(3)
    total=(distance*valid[:,None]).sum(2)
    total=total.masked_fill(~valid,float('inf'))
    lowest=total.min(1,keepdim=True).values
    chosen=(total==lowest)&valid
    rgb=(colors*chosen[:,:,None]).sum(1)/chosen.sum(1).clamp_min(1)[:,None]
    return torch.where(valid.any(1)[:,None],rgb,fill)


def medoid_render(inputs,height):
    rgb,valid=sample_heights(inputs,height[:,None])
    fill=inputs['images'].mean((1,3,4))[:,:,None,None]
    return color_medoid(rgb[:,:,0],valid[:,:,0],fill)


def coarse_truth(inputs, labels, stride, values, plane_z=750.):
    depth=labels['target_depth'];h,w=depth.shape[-2:];lh,lw=h//stride,w//stride
    y=((torch.arange(lh)+.5)*h/lh).long().clamp_max(h-1)
    x=((torch.arange(lw)+.5)*w/lw).long().clamp_max(w-1)
    low_depth=depth[:,y[:,None],x[None,:]]
    low_valid=labels['target_depth_valid'][:,y[:,None],x[None,:]]
    low_input={**inputs,'target_K':scaled_intrinsics(inputs['target_K'],(h,w),(lh,lw))}
    truth=target_world_height(low_input,low_depth)
    # Only invalid labels fall back to the established plane (tracked in the report).
    truth=torch.where(low_valid,truth,torch.full_like(truth,plane_z))
    index=((truth-values[0])/(values[-1]-values[0])*(len(values)-1)).round().long().clamp(0,len(values)-1)
    quantized=values[index]
    def up(z):return F.interpolate(z[:,None],(h,w),mode='bilinear',align_corners=False)[:,0]
    return up(truth),up(quantized),float(low_valid.float().mean())


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Choose a new output directory')
    torch.set_num_threads(2)
    model,contract,run,provenance=open_checkpoint(args.checkpoint,'sweep',2000)
    if contract.get('num_views')!=3:raise ValueError('Three-view checkpoint required')
    result={'checkpoint':provenance,'notes':[
        'No training or hyperparameter selection; one predetermined color-medoid alternative.',
        'Frozen learned height, compare mean versus medoid on exactly the same source samples.',
        'Medoid is not an occlusion oracle; incorrect views may agree.',
        'GT full/coarse/quantized height rows use target depth for diagnostic rendering only.',
        'Coarse GT uses nearest depth at matching-grid centres and correspondingly scaled target K.',
        'All rows scored on full image and identical first-source plane support; per-image means.'],
        'splits':{}}
    pictures={}
    for split in ['train','val']:
        manifest=run['args'][split+'_manifest']
        if digest(manifest)!=contract[split+'_manifest_sha256']:raise ValueError('Manifest changed')
        ds=WHUOMVSDataset(contract[split+'_root'],manifest,split,image_hw=tuple(contract['image_hw']),num_views=3)
        indices=contract['train_indices'] if split=='train' else list(range(len(ds)))
        names=['pred mean3','pred medoid3','GT full mean3','GT full medoid3','GT coarse mean3','GT quantized mean3']
        rows={n:[] for n in names};ims=[];ids=[];valid_fractions=[]
        for i in indices:
            s=ds[i];b=default_collate([s]);inputs,labels=b['inputs'],b['supervision'];gt=labels['target_rgb']
            ids.append(s['sample_id'])
            out=model(inputs)
            truth=target_world_height(inputs,labels['target_depth'])
            truth=torch.where(labels['target_depth_valid'],truth,torch.full_like(truth,model.config['plane_z']))
            low,quant,fraction=coarse_truth(inputs,labels,model.config['match_stride'],model.height_values,model.config['plane_z'])
            valid_fractions.append(fraction)
            masks={'full':torch.ones_like(truth,dtype=torch.bool),
                   'fixed_first_source_plane':inverse_warp(first_view(inputs),torch.full_like(truth,model.config['plane_z']))['in_bounds']}
            preds={'pred mean3':out['rgb'],'pred medoid3':medoid_render(inputs,out['height']),
                   'GT full mean3':multiview_render(inputs,truth)['rgb'],'GT full medoid3':medoid_render(inputs,truth),
                   'GT coarse mean3':multiview_render(inputs,low)['rgb'],'GT quantized mean3':multiview_render(inputs,quant)['rgb']}
            for name,rgb in preds.items():
                rows[name].append({'sample_id':s['sample_id'],'scores':{k:scores(rgb,gt,m) for k,m in masks.items()}})
            if len(ims)<4:
                ims.append((s['sample_id'],{**{k:to_image(v) for k,v in preds.items()},'target':to_image(gt)}))
        if ids!=run[split+'_sample_ids']:raise ValueError('Sample IDs changed')
        result['splits'][split]={'n':len(ids),'sample_ids':ids,'coarse_valid_fraction':sum(valid_fractions)/len(ids),
                                'methods':{k:{'means':mean_metrics(v),'samples':v} for k,v in rows.items()}}
        pictures[split]=ims
        print(split,{k:result['splits'][split]['methods'][k]['means']['full']['psnr'] for k in names},flush=True)
    args.output.mkdir(parents=True)
    (args.output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for split,ims in pictures.items():preview(args.output/(split+'.png'),ims,names+['target'],contract['image_hw'])


if __name__=='__main__':main()
