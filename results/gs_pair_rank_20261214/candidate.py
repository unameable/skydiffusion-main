"""Calculate candidate observations one changed Gaussian at a time, without target labels."""
from common import *
import rays as ray
from trial import choose
import time
fields='centers params rgb scales pixel splat alpha z weights K c2w images target_c2w inside h'.split()

def shifted_features(d,seed,pix,lam):
    # For each row exactly one ellipsoid changes. The pre-sorted union of two
    # tables is common, but every row has its own visibility mask.
    if len(seed)==0:return np.zeros((0,52),np.float32)
    C=d['centers'].astype(float);colors=d['rgb'].astype(float)
    par=d['params'].astype(float);scale=d['scales'].astype(float)
    O=d['target_c2w'][:3,3].astype(float)
    moved=O+lam[:,None]*(C-O)
    mask=seed[:,None]==np.arange(len(C))[None,:]
    assert np.allclose(moved[:,2]-C[:,2],-3.125)
    base=tuple(d[k] for k in ['pixel','splat','alpha'])+(d['z'].astype(float),)
    main=ray.sorted_table(base,base[:3]+(base[3]*lam,))
    target=ray.sample_ray(main,seed,pix,mask,colors)
    obs=[];patch=[]
    for K,T,img in zip(d['K'].astype(float),d['c2w'].astype(float),d['images']):
        oldtab,_,_=ray.source_table(C,K,T,par,scale)
        newtab,uv,J=ray.source_table(moved,K,T,par,scale*lam[:,None])
        u,v=np.rint(uv[seed]).astype(int).T
        q=np.where((u>=0)&(u<192)&(v>=0)&(v<96),u+v*192,-1)
        obs.append(ray.sample_ray(ray.sorted_table(oldtab,newtab),seed,q,mask,colors,img))
        patch.append(ray.patches(uv[seed],J[seed],img))
    obs=np.stack(obs)
    sim=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        ok=patch[a][1]&patch[b][1]
        sim.append(np.where(ok,(patch[a][0]*patch[b][0]).sum(1),-1.1))
    return np.column_stack([target,obs.mean(0),obs.min(0),obs.max(0),
                            np.sort(np.stack(sim,1),axis=1)]).astype(np.float32)

def input_cache(group,sid):
    with np.load(here/'cache'/group/(sid+'.npz')) as d:return {k:d[k] for k in fields}
def build(group,sid,sanity):
    d=input_cache(group,sid)
    ids,pix,w=ray.representatives(d)
    original=ray.features(d,ids,pix)
    original[w==0]=0
    valid,_,gain,lam=choose(d,dict(ids=ids,w=w),None,None,detail=True)
    idx=np.flatnonzero(valid)
    x1=shifted_features(d,ids[idx],pix[idx],lam)
    assert np.isfinite(x1).all()
    peak=0.
    if sanity:
        for j in range(min(2,len(idx))):
            row=idx[j];seed=ids[row]
            # Conventional single-scene re-evaluation for a numerical check.
            clone=d.copy();o=d['target_c2w'][:3,3].astype(float)
            for k in ['centers','scales','z']:clone[k]=d[k].astype(float)
            clone['centers'][seed]=o+lam[seed]*(clone['centers'][seed]-o)
            clone['scales'][seed]*=lam[seed];clone['z'][seed]*=lam[seed]
            brute=ray.features(clone,ids[[row]],pix[[row]])[0]
            np.testing.assert_allclose(x1[j],brute,atol=2e-6)
            peak=max(peak,float(np.max(np.abs(brute-x1[j]))))
    folder=here/'features'/group;folder.mkdir(parents=True,exist_ok=True)
    np.savez(folder/(sid+'.npz'),x=original,y=x1,idx=idx,ids=ids,pix=pix,lam=lam,w=w,gain=gain)
    return dict(group=group,sid=sid,query=len(idx),unique=len(np.unique(ids[idx])),
                checked=min(2,len(idx)) if sanity else 0,max_error=peak)

if __name__=='__main__':
    t=time.time();records=[]
    for g in groups:
        for i,sid in enumerate(sids(g)):
            records.append(build(g,sid,i%8==0))
            if i%5==4:print(g,i+1,round(time.time()-t,1),flush=True)
    write_csv('candidate_audit',records)
    print('checked',sum(r['checked'] for r in records),'max difference',max(r['max_error'] for r in records))
