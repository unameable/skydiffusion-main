"""Run the existing frozen checkpoint and export Gaussian data separately from EXR labels."""
import os,sys,runpy,json,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',OPENCV_IO_ENABLE_OPENEXR='1')
repo=HERE.parents[2]/'skydiffusion-main'
prev=repo/'training_runs/bev_shared_height_check_20261212/recheck.py'
globals().update({k:v for k,v in runpy.run_path(str(prev)).items() if not k.startswith('__')})
from run_local_reliability import dataset
from bev.dataset import WHUOMVSDataset
from run_area3_final import ROOT
from bev.local_reliability import signals_from_probabilities

def datasets(group):
    if group not in ('replica2','replica3'):raise ValueError(group)
    return WHUOMVSDataset(ROOT,HERE/(group+'.json'),'val' if group.endswith('2') else 'test',False,(96,192),3)

def export(ds,i,group):
    sid=ds.samples[i]['sample_id']
    folder=HERE/'cache'/group
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(sid+'.npz')
    lbl=folder/(sid+'_label.npz')
    if path.exists() and lbl.exists():return
    inp=camera_inputs(ds,i,device)
    heights=[];good=[]
    for ids in ([0,1],[0,2],[1,2],[0,1,2]):
        h,ok,pr=estimate({k:v[:,ids] if k in ('images','K','c2w') else v for k,v in inp.items()})
        heights.append(h);good.append(ok)
    z0,logits,e,supp=g.prepare(inp,pr)
    joint=logits+g.strength*e
    sf=g.render(inp,h[None])
    obs={}
    def watch(frame,event,arg):
        if event=='return' and frame.f_code is head._rasterize.__func__.__code__:
            for key in ['centers','params','rgb','scales','pixel','splat','weights','alpha','z']:
                obs[key]=frame.f_locals[key].detach().cpu().numpy()
    sys.setprofile(watch)
    try:o=head(inp,sf['height'],pr,g.depth.depth_values,sf['rgb'],support=sf['in_bounds'])
    finally:sys.setprofile(None)
    arrays={k:v[0].cpu().numpy().copy() for k,v in inp.items()}
    arrays.update(obs)
    arrays.update(h=torch.stack(heights).cpu().numpy(),inside=torch.stack(good).all(0).cpu().numpy(),
                  bg=sf['rgb'][0].cpu().numpy(),orig=o['rgb'][0].cpu().numpy(),cost=joint[0].cpu().numpy(),
                  axis=axis.cpu().numpy(),prior=pr[0].cpu().numpy(),depth_axis=g.depth.depth_values.cpu().numpy())
    # Only for post-hoc full RGB checks. Fusion inputs are frozen before reading labels.
    curve=support_weighted_predictions(model.single,inp)['support_ABC']
    _,signals=signals_from_probabilities(inp,g,pr,return_surface=True)
    arrays['curve']=curve[0].cpu().numpy()
    arrays['signals']=signals[0].cpu().numpy()
    np.savez(path,**arrays)
    gt,valid,_=load_matching_truth(ds,i,(48,96))
    vis=gt_source_visibility(ds,i,gt,valid,tolerance=2.)['visible'].sum(0)
    gt2,valid2,_=load_matching_truth(ds,i,(96,192))
    tar=target_rgb(ds,ds.samples[i])[0].numpy()
    np.savez(lbl,gt=gt.numpy(),valid=valid.numpy(),vis=vis,full=gt2.numpy(),validfull=valid2.numpy(),tar=tar)
    print(group,i,sid,len(obs['centers']),round(time.time()-start,1),flush=True)

if __name__=='__main__':
    start=time.time()
    check={'blend':base,'depth':RESIDUAL_RUN/'dav2.pt','gauss':out/'gaussian.pt','loader':prev,
           'renderer':repo/'bev/guided_voxel_gaussian.py'}
    loaded={k:[str(v),hashlib.sha256(v.read_bytes()).hexdigest()] for k,v in check.items()}
    assert loaded==json.loads((HERE.parents[1]/'gs_order_learning_20261214'/'checkpoints.json').read_bytes())
    (HERE/'replica_checkpoints.json').write_text(json.dumps(loaded,indent=2),encoding='utf-8')
    audit=json.loads((HERE/'replica_audit.json').read_bytes())
    assert audit['no_cross_manifest_reuse']
    for group in sys.argv[1:]:
        assert audit['manifests'][group]['sha256']==hashlib.sha256((HERE/(group+'.json')).read_bytes()).hexdigest()
        ds=datasets(group)
        (HERE/(group+'_ids.json')).write_text(json.dumps(ds.samples,indent=1),encoding='utf-8')
        for i in range(len(ds.samples)):export(ds,i,group)
