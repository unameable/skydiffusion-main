"""Commit all new predictions without reading any height or RGB labels."""
from guard import *
import time
OUT=HERE/'comparison'
LOCK=OUT/'frozen.json'
def metadata():
    code=['protocol.md','common.py','evidence.py','guard.py','run_fresh.py','fresh/next2.json','fresh/next3.json']
    names=['heads.py','geometry.py','predict.py','move_features.py','frozen_bev.py']
    state={k:fingerprint(HERE/k) for k in code}
    state.update({k:fingerprint(BASE/k) for k in names})
    return dict(files=state,parameters=fingerprint(),policy=fingerprint(POLICY),tau=threshold(),methods=list(METHODS))

def scenes():
    for group in ('next2','next3'):
        items=json.loads((HERE/'fresh'/(group+'.json')).read_bytes())['samples']
        assert len(items)==40
        for item in items:
            yield group,HERE/'fresh'/'cache'/group/(item['sample_id']+'.npz')

def run():
    heads=load_heads()
    out=OUT/'predictions'
    out.mkdir(exist_ok=True,parents=True)
    current=metadata()
    if not LOCK.exists():
        with LOCK.open('x',encoding='utf8') as fp:json.dump(current,fp,indent=2)
    assert current==json.loads(LOCK.read_bytes())
    start=time.time()
    digests={}
    for i,(group,path) in enumerate(scenes()):
        target=out/path.name
        if not target.exists():
            d=scene(path)
            with np.load(path) as f:d.update(prior=f['prior'],depth_axis=f['depth_axis'])
            t,x=score(d,heads)
            delta,ev=policies(d,t,current['tau'])
            assert (delta[3]>0).sum()==(delta[4]>0).sum()
            assert np.array_equal(np.minimum(delta[1:],0),np.broadcast_to(delta[2],delta[1:].shape))
            uniques,idx=np.unique(delta,axis=0,return_inverse=True)
            idx=idx.ravel()
            views=[render(d,dz) for dz in uniques]
            np.testing.assert_allclose(views[idx[0]]['rgb'],d['orig'],rtol=0,atol=1e-5)
            final=np.stack([fuse(d,v['rgb']) for v in views])
            temp=target.with_suffix('.part')
            with temp.open('wb') as fp:
                np.savez_compressed(fp,**t,delta=delta,index=idx,final=final,
                    height=np.stack([v['height'] for v in views]),**{'up_'+k:v for k,v in ev.items()})
            temp.replace(target)
        digests[path.name]=fingerprint(target)
        if (i+1)%10==0:print('wrote',i+1,round(time.time()-start,1),flush=True)
    assert len(digests)==80 and metadata()==current
    done=OUT/'predictions.json'
    if not done.exists():
        with done.open('x') as f:json.dump(digests,f,indent=2)
    assert json.loads(done.read_bytes())==digests
if __name__=='__main__':run()
