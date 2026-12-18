"""Exploratory intervention. Frozen target kernels and source colors, rerank and recompose."""
import os
os.environ['ORDER_PRECISION']='union'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from rays import np,projection,patches
from augment import root,output
from cache import model,torch,device
from PIL import Image
import csv,time
folder=output/'trial'
names=['orig','zncc','A','B','C','D']
def choose(d,f,scores,limits,detail=False):
    C=d['centers'].astype(float);O=d['target_c2w'][:3,3].astype(float)
    lam=1-3.125/(C[:,2]-O[2])
    assert (lam>1).all()
    shift=O+lam[:,None]*(C-O)
    feat=[]
    for loc in [C,shift]:
        bank=[]
        for K,T,img in zip(d['K'],d['c2w'],d['images']):
            uv,_,J=projection(loc,K.astype(float),T.astype(float))
            bank.append(patches(uv,J,img))
        feat.append(bank)
    gains=np.zeros(len(C));count=np.zeros(len(C))
    for a,b in [(0,1),(1,2),(0,2)]:
        ok=np.logical_and.reduce([bank[i][1] for bank in feat for i in [a,b]])
        sims=[np.sum(bank[a][0]*bank[b][0],axis=1) for bank in feat]
        gains+=ok*(sims[1]-sims[0]);count+=ok
    ids=f['ids'];w=f['w']
    stable=(d['inside']&(np.ptp(d['h'][:3],0)<=1.5625)).ravel()
    candidates=stable&(w>.2)&(gains[ids]>0)&(count[ids]>0)
    if detail:return candidates,ids,gains/np.maximum(count,1),lam
    valid=np.vstack([np.zeros_like(candidates),candidates,candidates[None]&(scores>=limits[:,None])])
    masks=np.zeros((len(valid),len(C)),bool)
    for i,flag in enumerate(valid):masks[i,ids[flag]]=True
    return masks,lam

def compose(d,mask,lam):
    z=d['z'].astype(float).copy();z[mask]*=lam[mask]
    height=d['centers'][:,2].astype(float).copy();height[mask]-=3.125
    pix=d['pixel'];gi=d['splat'];alpha=d['alpha'].astype(float)
    rank=np.lexsort((gi,z[gi],pix))
    pix=pix[rank];gi=gi[rank];alpha=alpha[rank]
    cnt=np.bincount(pix,minlength=192*96)
    ind=np.cumsum(cnt)-cnt
    log=np.r_[0,np.cumsum(np.log1p(-alpha))]
    weight=alpha*np.exp(log[:-1]-log[ind[pix]])
    coverage=np.clip(np.bincount(pix,weights=weight,minlength=len(cnt)),0,1)
    colors=d['rgb'][gi].astype(float)
    render=np.stack([np.bincount(pix,weights=weight*c,minlength=len(cnt)) for c in colors.T])
    render+=(1-coverage[None,:])*d['bg'].reshape(3,-1)
    biggest=np.zeros_like(coverage);np.maximum.at(biggest,pix,weight)
    idx=np.flatnonzero(biggest[pix]==weight)
    tops=np.full(len(cnt),-1,int)
    tops[pix[idx]]=gi[idx]
    return render.reshape(3,96,192).astype(np.float32),height[tops].reshape(96,192),tops.reshape(96,192)

def predict(group,sid,limits):
    with np.load(root/'cache'/group/(sid+'.npz')) as data:
        d={k:data[k] for k in ['centers','target_c2w','K','c2w','images','inside','h','z','pixel','splat','alpha','rgb','bg','orig','curve','signals']}
    with np.load(root/'features'/group/(sid+'.npz')) as f:
        scores=np.load(output/'scores'/group/(sid+'.npy')).astype(float).mean(1)
        masks,lam=choose(d,f,scores,limits)
    out=[compose(d,m,lam) for m in masks]
    rgb,height,ids=map(np.stack,zip(*out))
    maxdiff=float(np.max(np.abs(d['orig']-rgb[0])))
    assert maxdiff<1e-5,(sid,maxdiff)
    curve,signals=[torch.from_numpy(d[k]).to(device)[None].expand(len(names),-1,-1,-1) for k in ['curve','signals']]
    final=model.fuse_candidate(curve,torch.from_numpy(rgb).to(device),signals)['rgb'].cpu().numpy()
    np.savez_compressed(folder/(sid+'.npz'),height=height,ids=ids,final=final,masks=masks)
    if sid in ['area2_2242','area3_2541']:
        for j,n in enumerate(names):
            arr=np.rint(np.clip(final[j],0,1)*255).astype(np.uint8)
            Image.fromarray(arr.transpose(1,2,0)).save(folder/(sid+'_'+n+'.png'))
    return final,height,ids,masks,maxdiff

def assess(group,sid,pred):
    final,h,ids,masks,maxdiff=pred
    with np.load(root/'cache'/group/(sid+'_label.npz')) as gt:
        truth=gt['full'].astype(float)
        ok=gt['validfull']&(truth>=700)&(truth<=850)&(ids[0]>=0)
        ref=gt['tar'].astype(float)
    assert ((ids>=0)==(ids[0]>=0)).all() and ok.any()
    err=np.abs(h-truth);correct=ok&(err[0]<=1.5625)
    bad=ok&((h[0]-truth)>3.125)
    records=[]
    for i,name in enumerate(names):
        records.append(dict(area=group,sid=sid,method=name,moved=int(masks[i].sum()),valid=int(ok.sum()),
           height_mae=float(err[i][ok].mean()),psnr=float(-10*np.log10(((final[i]-ref)**2).mean())),
           correct=int(correct.sum()),spoiled=int((correct&(err[i]>1.5625)).sum()),
           high=int(bad.sum()),high_better=int((bad&(err[i]<err[0]-1e-6)).sum()),
           better=int((ok&(err[i]<err[0]-1e-6)).sum()),worse=int((ok&(err[i]>err[0]+1e-6)).sum()),
           changed_top=int((ok&(ids[0]!=ids[i])).sum()),check_max=maxdiff))
    return records

def save(name,rows):
    with (folder/(name+'.csv')).open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def summarize(records):
    rows=[];rng=np.random.default_rng(2468)
    for area in ['new2','new3','both']:
        subset=[r for r in records if area=='both' or r['area']==area]
        def col(m,k):return np.array([r[k] for r in subset if r['method']==m])
        n=len(subset)//6
        draw=np.hstack([rng.integers(j,j+40,size=(2000,40)) for j in range(0,n,40)])
        for method in names:
            row=dict(area=area,method=method,images=n)
            for k in ['moved','valid','correct','spoiled','high','high_better','better','worse','changed_top']:
                row[k]=int(col(method,k).sum())
            row['spoil_rate']=row['spoiled']/row['correct']
            for k in ['height_mae','psnr']:
                x=col(method,k)
                delta=x-col('orig',k)
                row[k]=x.mean()
                row['delta_'+k]=delta.mean()
                row['lo_'+k],row['hi_'+k]=np.quantile(delta[draw].mean(1),[.025,.975])
            rows.append(row)
            print(area,method,row['moved'],row['delta_height_mae'],row['delta_psnr'],row['spoiled'],flush=True)
    save('summary',rows)
if __name__=='__main__':
    folder.mkdir(exist_ok=True)
    limits=np.array([float(r['threshold']) for r in csv.DictReader((output/'metrics.csv').open()) if r['group']=='holdout'])
    assert limits.shape==(4,)
    records=[];start=time.time()
    for group in ['new2','new3']:
        for p in sorted((output/'scores'/group).glob('*.npy')):
            result=predict(group,p.stem,limits)
            records+=assess(group,p.stem,result)
            if len(records)%60==0:print('images',len(records)//6,'seconds',time.time()-start,flush=True)
    assert len(records)==480
    save('per_image',records);summarize(records)
