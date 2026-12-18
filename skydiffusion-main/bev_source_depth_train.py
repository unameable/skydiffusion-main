"""Train or independently predict source depths; this does not render target RGB."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data._utils.collate import default_collate
from bev.source_depth import SourceDepthNet, source_depth_loss
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from bev.source_depth_data import SourceDepthDataset
from bev.baseline import scaled_intrinsics
from bev.depth_boundary_metrics import (
    DEPTH_JUMP, absolute_error_metrics, boundary_breakdown, depth_boundary_mask,
)


# Existing single-scale checkpoints carry only "kind". Use that same field
# for dispatch so old runs keep their original constructor and state dict.
ARCHITECTURES = {
    'baseline': ('source_depth_v1', SourceDepthNet),
    'multiscale': ('source_depth_multiscale_v1', MultiScaleSourceDepthNet),
}


def select_architecture(requested, checkpoint):
    if checkpoint is None:
        return requested or 'baseline'
    for name, (kind, _) in ARCHITECTURES.items():
        if checkpoint.get('kind') == kind:
            if requested is not None and requested != name:
                raise ValueError(f'Requested {requested} but checkpoint contains {name}')
            return name
    raise ValueError(f"Unsupported source-depth checkpoint kind: {checkpoint.get('kind')!r}")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def batch(sample,device):
    data=default_collate([sample])
    return {k:{n:x.to(device) for n,x in value.items()} if isinstance(value,dict) else value
            for k,value in data.items()}


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def preview(path,sample,result,model):
    h,w=sample['inputs']['images'].shape[-2:]
    canvas=Image.new('RGB',(w*4,(h+22)*3),'white');draw=ImageDraw.Draw(canvas)
    lo,hi=model.config['depth_min'],model.config['depth_max']
    for v in range(3):
        rgb=(sample['inputs']['images'][v].transpose(1,2,0)*255).round().astype(np.uint8)
        pred=result['depth'][0,v].detach().cpu().numpy()
        truth=sample['supervision']['source_depth'][v]
        valid=sample['supervision']['source_depth_valid'][v]
        error=np.where(valid,np.abs(pred-truth),0)
        def gray(x):
            return Image.fromarray((x.clip(0,1)*255).round().astype(np.uint8)).convert('RGB').resize((w,h),Image.Resampling.NEAREST)
        cells=[Image.fromarray(rgb),gray(np.where(valid,(truth-lo)/(hi-lo),0)),
               gray((pred-lo)/(hi-lo)),gray(error/30)]
        for c,(label,im) in enumerate(zip(['source RGB','GT depth','predicted depth','abs error 0..30'],cells)):
            draw.text((c*w+3,v*(h+22)+3),label,fill='black');canvas.paste(im,(c*w,v*(h+22)+22))
    canvas.save(path)


@torch.no_grad()
def evaluate(model,cache,device,output,step,scope='selected training samples only; no RGB or generalization claim',prefix='fit'):
    model.eval();rows=[];errors=[];losses=[]
    boundary_flags = []
    sample_regions = {}
    folder=output/('%s_step_%04d'%(prefix,step));folder.mkdir(exist_ok=True)
    for i,sample in enumerate(cache):
        data=batch(sample,device);result=model(data['inputs'])
        if not all(torch.isfinite(v).all() for v in result.values()):
            raise RuntimeError('Nonfinite evaluation output')
        loss,parts=source_depth_loss(result,data['supervision'],model.depth_values)
        losses.append(float(loss))
        values=result['depth'][0].cpu().numpy()
        np.savez_compressed(folder/('%04d.npz'%i),depth=values,
                            map_depth=result['map_depth'][0].cpu().numpy(),
                            has_overlap=result['has_overlap'][0].cpu().numpy(),
                            concentration=result['concentration'][0].cpu().numpy())
        for v in range(3):
            gt=sample['supervision']['source_depth'][v];valid=sample['supervision']['source_depth_valid'][v]
            valid = valid & np.isfinite(gt) & (gt > 0)
            on_boundary = depth_boundary_mask(gt, valid)[valid]
            boundary_flags.append(on_boundary)
            e=np.abs(values[v]-gt)[valid];errors.append(e)
            rows.append(dict(sample_id=sample['sample_id'],area=sample['area'],view=v,valid_pixels=int(e.size),
                             depth_regions=boundary_breakdown(e, on_boundary),
                             mae=float(e.mean()) if e.size else None,
                             within_2=float((e<=2).mean()) if e.size else None,
                             in_range_fraction=float(((gt[valid]>=model.config['depth_min']) &
                                                       (gt[valid]<=model.config['depth_max'])).mean()) if e.size else None))
        sample_regions[sample['sample_id']] = boundary_breakdown(
            np.concatenate(errors[-len(values):]), np.concatenate(boundary_flags[-len(values):]))
        preview(folder/('%04d.png'%i),sample,result,model)
    e=np.concatenate(errors)
    by_area={}
    for area in sorted({r['area'] for r in rows}):
        area_errors=np.concatenate([a for r,a in zip(rows,errors) if r['area']==area])
        area_boundary = np.concatenate([b for r,b in zip(rows,boundary_flags) if r['area']==area])
        by_area[area] = absolute_error_metrics(area_errors)
        by_area[area]['depth_regions'] = boundary_breakdown(area_errors, area_boundary)
    summary=dict(step=step,loss=float(np.mean(losses)),mae=float(e.mean()) if e.size else None,
                 within_2=float((e<=2).mean()) if e.size else None,
                 p90=float(np.percentile(e,90)) if e.size else None,
                 valid_pixels=int(e.size),by_area=by_area,scope=scope,
                 depth_regions=boundary_breakdown(e, np.concatenate(boundary_flags)),
                 boundary_definition=dict(min_jump_inclusive=DEPTH_JUMP,
                    units='dataset camera Z', grid_hw=list(values.shape[-2:]), connectivity=4,
                    rule='both endpoints of valid neighbor pairs; no dilation; depth only'))
    write_json(folder/'metrics.json',dict(**summary, rows=rows, by_sample_depth_regions=sample_regions))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','predict','evaluate'])
    p.add_argument('--architecture', choices=tuple(ARCHITECTURES),
                   help='Fresh training defaults to baseline. Loading uses the checkpoint architecture.')
    p.add_argument('--root',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--cost-visibility-checkpoint', type=Path,
                   help='Apply a fitted visibility gate during multiscale prediction/evaluation')
    p.add_argument('--split',choices=['train','val'],default='train')
    p.add_argument('--height',type=int,default=96);p.add_argument('--width',type=int,default=192)
    p.add_argument('--feature-stride',type=int,choices=[1,2,4],default=2)
    p.add_argument('--depth-min',type=float,default=180.);p.add_argument('--depth-max',type=float,default=360.)
    p.add_argument('--depth-bins',type=int,default=48);p.add_argument('--channels',type=int,default=8)
    p.add_argument('--steps',type=int,default=200);p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--limit',type=int,default=4,help='Evenly spread samples; 0 selects all')
    p.add_argument('--learning-rate',type=float,default=.001);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if min(args.height,args.width,args.steps,args.eval_every,args.threads)<1 or args.limit<0:
        p.error('Invalid sizes/counts')
    if not np.isfinite(args.learning_rate) or args.learning_rate<=0:p.error('Invalid learning rate')
    if args.mode=='train' and args.split!='train':p.error('Training requires train split')
    if args.mode=='train' and args.checkpoint:p.error('Use --resume for training')
    if args.mode == 'train' and args.cost_visibility_checkpoint:
        p.error('Train the visibility gate using tools/evaluate_cost_occlusion.py')
    if args.mode!='train' and (not args.checkpoint or args.resume):p.error('Prediction/evaluation requires --checkpoint only')
    if args.output.exists() and not args.resume:p.error('Use a new output directory')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    state=torch.load(args.checkpoint or args.resume,map_location='cpu') if args.checkpoint or args.resume else None
    try:
        architecture = select_architecture(args.architecture, state)
    except ValueError as exc:
        p.error(str(exc))
    checkpoint_kind, model_type = ARCHITECTURES[architecture]
    config=dict(depth_min=args.depth_min,depth_max=args.depth_max,depth_bins=args.depth_bins,
                channels=args.channels,feature_stride=args.feature_stride)
    hw=(args.height,args.width)
    if args.mode!='train':config=state['model_config'];hw=tuple(state['contract']['image_hw'])
    model=model_type(**config).to(device)
    dataset=SourceDepthDataset(args.root,args.manifest,args.split,hw,model.config['feature_stride'],
                               include_supervision=args.mode!='predict')
    partition=dataset.spec.get('partition',{})
    if args.mode=='train' and partition.get('role','train')!='train':p.error('Holdout/buffer manifests cannot be used for training')
    if args.mode=='evaluate' and partition.get('role')=='holdout':
        if state['contract']['manifest_sha256']!=partition.get('expected_train_manifest_sha256'):
            p.error('Holdout requires a checkpoint trained on its paired training manifest; do not reuse the fit4 checkpoint')
        if str(Path(args.root).resolve())!=state['contract']['root']:
            p.error('Holdout dataset root differs from the training dataset root')
    indices=np.linspace(0,len(dataset)-1,min(args.limit,len(dataset)),dtype=int).tolist() if args.limit else list(range(len(dataset)))
    inference_info = {}
    if args.mode != 'train':
        model.load_state_dict(state['model'])
        if args.cost_visibility_checkpoint:
            from bev.visibility_inference import install_visibility_gate
            inference_info['cost_visibility'] = install_visibility_gate(model, args.cost_visibility_checkpoint)
        model.eval()
        args.output.mkdir(parents=True)
    if args.mode=='evaluate':
        scope=('spatial holdout inside training areas; source depth only, no target RGB claim'
               if partition.get('role')=='holdout' else 'evaluation manifest; source depth only, no spatial independence asserted')
        metrics=evaluate(model,[dataset[i] for i in indices],device,args.output,state['step'],scope,'evaluation')
        write_json(args.output/'evaluation.json',dict(**metrics,architecture=architecture,checkpoint=str(args.checkpoint.resolve()),
                   checkpoint_sha256=digest(args.checkpoint),manifest_sha256=digest(args.manifest),
                   training_manifest_sha256=state['contract']['manifest_sha256'],partition=partition,
                   sample_ids=[dataset.samples[i]['sample_id'] for i in indices],
                   reads_gt_depth_for_metrics_only=True,reads_target_rgb=False,reads_target_cameras=False,
                   gt_depth_in_model_inputs=False, **inference_info))
        print('Evaluation',metrics,flush=True);return
    if args.mode=='predict':
        mapping=[]
        with torch.no_grad():
            for n,index in enumerate(indices):
                sample=dataset[index];data=batch(sample,device);result=model(data['inputs'])
                if not all(torch.isfinite(v).all() for v in result.values()):raise RuntimeError('Nonfinite prediction')
                depth=result['depth'][0].cpu().numpy();name='%04d.npz'%n
                camera=scaled_intrinsics(data['inputs']['K'],hw,depth.shape[-2:])[0].cpu().numpy()
                np.savez_compressed(args.output/name,depth=depth,K=camera,
                                    c2w=data['inputs']['c2w'][0].cpu().numpy(),
                                    has_overlap=result['has_overlap'][0].cpu().numpy(),
                                    in_bounds_support=result['in_bounds_support'][0].cpu().numpy(),
                                    concentration=result['concentration'][0].cpu().numpy())
                mapping.append(dict(sample_id=sample['sample_id'],file=name,
                                    sources=dataset.samples[index]['sources'][:3]))
        write_json(args.output/'predictions.json',dict(architecture=architecture,checkpoint=str(args.checkpoint.resolve()),
                   checkpoint_sha256=digest(args.checkpoint),step=state['step'],
                   manifest_sha256=digest(args.manifest),reads_target_rgb=False,reads_gt_depth=False,
                   reads_target_cameras=False,concentration_is_calibrated=False,samples=mapping, **inference_info))
        print('Saved source-only predictions:',len(mapping),flush=True);return
    contract=dict(model=model.config,image_hw=list(hw),indices=indices,
                  root=str(Path(args.root).resolve()),manifest_sha256=digest(args.manifest),
                  learning_rate=args.learning_rate,seed=args.seed)
    if state and state['contract']!=contract:p.error('Resume data/config differs')
    start=state['step'] if state else 0
    if start>=args.steps:p.error('Steps must exceed checkpoint step')
    if args.output.exists():
        previous=args.output/'last.pt'
        if not previous.is_file() or digest(previous)!=digest(args.resume):p.error('Output does not match resume checkpoint')
    args.output.mkdir(parents=True,exist_ok=True)
    cache=[dataset[i] for i in indices]
    if not any(s['supervision']['source_depth_valid'].any() for s in cache):p.error('No valid labels')
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    rng=np.random.default_rng(args.seed)
    if state:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['sampler_state'];torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    files=['bev/source_depth.py','bev/source_depth_data.py','bev_source_depth_train.py','bev/dataset.py','bev/baseline.py','bev/geometry.py']
    files.append('bev/depth_boundary_metrics.py')
    if architecture == 'multiscale':
        files.append('bev/source_depth_multiscale.py')
    write_json(args.output/'run_config.json',dict(contract=contract,architecture=architecture,source_sha256={f:digest(Path(__file__).parent/f) for f in files},
               sample_ids=[s['sample_id'] for s in cache],torch_version=torch.__version__,
               device=str(device),stage='source-depth training; reported fit metrics are training-only',
               partition=partition,no_target_rgb_metrics=True))
    initial=evaluate(model,cache,device,args.output,start)
    original_initial=state.get('initial',initial) if state else initial
    print('Initial',initial,flush=True)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    begin=time.perf_counter()
    with (args.output/'training.jsonl').open('a',encoding='utf-8') as log:
        for step in range(start+1,args.steps+1):
            model.train();data=batch(cache[int(rng.integers(len(cache)))],device)
            optimizer.zero_grad(set_to_none=True);result=model(data['inputs'])
            loss,parts=source_depth_loss(result,data['supervision'],model.depth_values)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
            optimizer.step()
            row=dict(step=step,loss=float(loss),gradient_norm=float(norm),**{k:float(x) for k,x in parts.items()})
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
            if step==start+1 or step%25==0:print(row,flush=True)
            if step%args.eval_every==0 or step==args.steps:
                metrics=evaluate(model,cache,device,args.output,step)
                checkpoint=dict(kind=checkpoint_kind,step=step,contract=contract,model_config=model.config,initial=original_initial,
                                model=model.state_dict(),optimizer=optimizer.state_dict(),sampler_state=rng.bit_generator.state,
                                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
                temp=args.output/'last.tmp';torch.save(checkpoint,temp);temp.replace(args.output/'last.pt')
                summary=dict(initial=original_initial,segment_initial=initial,final=metrics,
                             elapsed_seconds=time.perf_counter()-begin,
                             peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None)
                write_json(args.output/'summary.json',summary);print('Evaluation',summary,flush=True)


if __name__=='__main__':main()
