"""Train the calibrated BEV reconstruction model with one or three source views."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data._utils.collate import default_collate
import numpy as np
from PIL import Image, ImageDraw

from bev.dataset import WHUOMVSDataset
from bev.baseline import SingleViewBEV, reconstruction_loss


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_device(batch, device):
    return {k: {name: value.to(device) for name, value in section.items()}
            if isinstance(section, dict) else section for k, section in batch.items()}


def save_preview(path, rows):
    h, w = rows[0][1].shape[:2]
    canvas = Image.new('RGB', (3*w, len(rows)*(h+24)), 'white')
    draw=ImageDraw.Draw(canvas)
    for i,(name,source,pred,target) in enumerate(rows):
        y=i*(h+24)
        for j,(label,pixels) in enumerate([('source '+name,source),('prediction',pred),('target',target)]):
            draw.text((j*w+3,y+4),label,fill='black');canvas.paste(Image.fromarray(pixels),(j*w,y+24))
    canvas.save(path)


@torch.no_grad()
def evaluate(model, cache, device, output, label, step, mean_color):
    model.eval(); scores=[]; rows=[]
    for sample in cache:
        batch=to_device(default_collate([sample]),device)
        result=model(batch['inputs']); gt=batch['supervision']['target_rgb']
        mse=(result['rgb']-gt).square().mean().clamp_min(1e-12)
        mean_mse=(mean_color[None,:,None,None]-gt).square().mean().clamp_min(1e-12)
        loss, parts=reconstruction_loss(result,batch['supervision'],model.depth_centers)
        scores.append({'sample_id':sample['sample_id'],'rgb_l1':float(parts['rgb_l1']),
                       'psnr':float(-10*torch.log10(mse)), 'constant_color_psnr':float(-10*torch.log10(mean_mse)),
                       'depth_ce':float(parts['depth_ce']), 'depth_in_range':float(parts['depth_in_range']),
                       'prediction_std':float(result['rgb'].std())})
        if len(rows)<4:
            def im(x):return (x.detach().cpu().permute(1,2,0).clamp(0,1).numpy()*255).round().astype(np.uint8)
            rows.append((sample['sample_id'],im(batch['inputs']['images'][0,0]),im(result['rgb'][0]),im(gt[0])))
    summary={k:float(np.mean([s[k] for s in scores])) for k in scores[0] if k!='sample_id'}
    (output/('{}_step_{:06d}.json'.format(label,step))).write_text(json.dumps({'summary':summary,'samples':scores},indent=2),encoding='utf-8')
    save_preview(output/('{}_step_{:06d}.png'.format(label,step)),rows)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root',required=True);p.add_argument('--train-manifest',required=True)
    p.add_argument('--val-root',required=True);p.add_argument('--val-manifest',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=300);p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--limit-train',type=int,default=0)
    p.add_argument('--height',type=int,default=96);p.add_argument('--width',type=int,default=192)
    p.add_argument('--learning-rate',type=float,default=1e-3);p.add_argument('--depth-weight',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda')
    p.add_argument('--resume',type=Path);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--depth-min',type=float,default=180);p.add_argument('--depth-max',type=float,default=360)
    p.add_argument('--depth-bins',type=int,default=48)
    p.add_argument('--num-views', type=int, choices=(1, 3), default=1,
                   help='Number of source cameras contributing to the shared voxel volume.')
    p.add_argument('--z-min',type=float,default=700);p.add_argument('--z-max',type=float,default=850)
    p.add_argument('--height-layers',type=int,default=24)
    p.add_argument('--xy-extent',type=float,default=128);p.add_argument('--grid-size',type=int,default=96)
    p.add_argument('--feature-stride',type=int,choices=(2,4),default=4,
                   help='Stride of source features and target readout; four reproduces the original baseline.')
    p.add_argument('--curve-rise',type=float,default=None,
                   help='Radial surface rise z0 + rise*r^4 blended into the target readout; None disables the curve.')
    p.add_argument('--curve-plane-z',type=float,default=750.,
                   help='World height at the centre of the radial curved surface.')
    args=p.parse_args()
    if args.steps<1 or args.eval_every<1 or args.batch_size<1 or args.limit_train<0 or args.learning_rate<=0 or args.depth_weight<0:
        p.error('Invalid training settings')
    if args.height<16 or args.width<16 or args.height%args.feature_stride or args.width%args.feature_stride:
        p.error('Image dimensions must be >=16 and divisible by feature stride')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable; explicitly use --device cpu')
    torch.set_num_threads(args.threads)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    train=WHUOMVSDataset(args.train_root,args.train_manifest,'train',image_hw=(args.height,args.width),num_views=args.num_views)
    val=WHUOMVSDataset(args.val_root,args.val_manifest,'val',image_hw=(args.height,args.width),num_views=args.num_views)
    train_indices=np.linspace(0,len(train)-1,min(args.limit_train,len(train)),dtype=int).tolist() if args.limit_train else list(range(len(train)))
    model_config={k:getattr(args,k) for k in ['depth_min','depth_max','depth_bins','z_min','z_max','height_layers','xy_extent','grid_size']}
    # Omit the historical default to retain strict resume compatibility.
    if args.feature_stride != 4:
        model_config['feature_stride'] = args.feature_stride
    if args.num_views != 1:
        model_config['num_views'] = args.num_views
    if args.curve_rise is not None:
        model_config['curve_rise'] = args.curve_rise
        model_config['curve_plane_z'] = args.curve_plane_z
    contract={'model':model_config,'train_manifest_sha256':digest(args.train_manifest),'val_manifest_sha256':digest(args.val_manifest),
              'train_root':str(Path(args.train_root).resolve()),'val_root':str(Path(args.val_root).resolve()),
              'train_indices':train_indices,'image_hw':[args.height,args.width], 'batch_size':args.batch_size,
              'learning_rate':args.learning_rate,'depth_weight':args.depth_weight,'seed':args.seed}
    if args.num_views != 1:
        contract['num_views'] = args.num_views
    if not args.resume and args.output.exists():p.error('Use a new output directory or --resume')
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint=None
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu')
        if checkpoint['contract']!=contract:p.error('Resume configuration/data differs from checkpoint')
        if checkpoint['step']>=args.steps:p.error('--steps must exceed restored step')
    print('Caching training samples:',len(train_indices),'validation:',len(val),flush=True)
    train_cache=[train[i] for i in train_indices];val_cache=[val[i] for i in range(len(val))]
    model=SingleViewBEV(**model_config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    rng=np.random.default_rng(args.seed)
    mean_color=torch.tensor(np.mean([s['supervision']['target_rgb'].mean(axis=(1,2)) for s in train_cache],axis=0),device=device)
    start_step=0
    if checkpoint:
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        rng.bit_generator.state=checkpoint['sampler_state'];torch.set_rng_state(checkpoint['torch_rng'])
        if device.type=='cuda' and checkpoint.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        start_step=checkpoint['step']
    metadata={'contract':contract,'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              'train_sample_ids':[s['sample_id'] for s in train_cache], 'val_sample_ids':[s['sample_id'] for s in val_cache],
              'parameters':sum(p.numel() for p in model.parameters()),'device':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
              'limitations':['Short prototype run, not full convergence.','FP32 baseline, nearest-bin depth supervision.',
                             'Known target camera and fixed global height/extent are required.',
                             'CUDA scatter_add may be nondeterministic; resume is not bitwise reproducibility.']}
    (args.output/'run_config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Model parameters:',metadata['parameters'],'device:',metadata['device'],flush=True)
    initial_train=evaluate(model,train_cache,device,args.output,'train',start_step,mean_color)
    initial_val=evaluate(model,val_cache,device,args.output,'val',start_step,mean_color)
    print('Initial train',initial_train,'val',initial_val,flush=True)
    t0=time.perf_counter();gradient_report=None
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    with (args.output/'training.jsonl').open('a',encoding='utf-8') as log:
        for step in range(start_step+1,args.steps+1):
            model.train();optimizer.zero_grad(set_to_none=True)
            indices=rng.integers(0,len(train_cache),size=args.batch_size)
            batch=to_device(default_collate([train_cache[int(i)] for i in indices]),device)
            result=model(batch['inputs']);loss,parts=reconstruction_loss(result,batch['supervision'],model.depth_centers,args.depth_weight)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward()
            if gradient_report is None:
                gradient_report={name:sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                                 for name,module in [('encoder',model.encoder),('depth_head',model.depth_head),('features',model.features),('height_score',model.height_score),('decoder',model.decoder)]}
                if not all(np.isfinite(v) and v>0 for v in gradient_report.values()):raise RuntimeError('Missing or invalid gradients: '+repr(gradient_report))
                (args.output/'gradient_check.json').write_text(json.dumps(gradient_report,indent=2),encoding='utf-8')
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient norm')
            optimizer.step()
            row={'step':step,'loss':float(loss),'gradient_norm':float(norm),**{k:float(v) for k,v in parts.items()}}
            log.write(json.dumps(row)+'\n');log.flush()
            if step==start_step+1 or step%25==0:print('step',step,'loss',round(row['loss'],5),'RGB L1',round(row['rgb_l1'],5),flush=True)
            if step%args.eval_every==0 or step==args.steps:
                train_metrics=evaluate(model,train_cache,device,args.output,'train',step,mean_color)
                val_metrics=evaluate(model,val_cache,device,args.output,'val',step,mean_color)
                state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'contract':contract,'step':step,
                       'sampler_state':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
                       'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
                temp=args.output/'last.tmp';torch.save(state,temp);temp.replace(args.output/'last.pt')
                summary={'step':step,'initial_train':initial_train,'initial_val':initial_val,'train':train_metrics,'val':val_metrics,
                         'elapsed_seconds_this_run':time.perf_counter()-t0,
                         'peak_allocated_MiB':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None}
                (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
                print('Evaluation',json.dumps(summary),flush=True)


if __name__=='__main__':main()
