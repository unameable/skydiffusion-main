r"""Build matched up/down examples. Original cache and previous results are read-only.

Run in the project outer directory with F:\anconda\python.exe -X utf8 -B
results/gs_pair_rank_20261214/build_pairs.py. CPU only. Does not touch rank2/rank3.
"""
import os, sys, csv, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'gs_order_learning_20261214'
sys.path.insert(0,str(OLD))
sys.dont_write_bytecode=True
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_THREADING_LAYER='SEQUENTIAL',CUDA_VISIBLE_DEVICES='')
from audit_rgb import model, render, order_changes, rgb_changes, torch, np
from precision_fix import closure
from rays import projection,features
from augment import labels


def init():
    global head
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    head=model()


def select(group,sid,d,f,rng):
    # Selection is unchanged for training; holdout is solely a matched synthetic diagnostic.
    y,vis=labels(group,sid)
    with np.load(OLD/'cache'/group/(sid+'_label.npz')) as t:
        gt=t['full'].ravel()[f['pix']]
        valid=t['validfull'].ravel()[f['pix']]
    ids=f['ids']
    o=float(d['target_c2w'][2,3])
    lam=np.array([1+6.25/(750-o),1-6.25/(750-o)])
    z=d['centers'][ids,2].astype(float)
    z1=o+lam[:,None]*(z-o)
    good=(y==0)&vis&(f['w']>.2)&valid&(abs(z-gt)<=1.5625)&(z1[0]-gt>3.125)
    pool=rng.permutation(np.where(good)[0])
    _,unique=np.unique(ids[pool],return_index=True)
    idx=pool[np.sort(unique)[:64 if group=='train' else 32]]
    # Checking the low shift is not used to remove examples.
    assert (z1[1,idx]-gt[idx]<-3.125).all()
    if group=='train':
        assert (OLD/'union/pairs'/(sid+'.npz')).exists()==bool(len(idx))
    return idx,ids[idx],lam,z1[:,idx]-z[idx]


def edges(pixel,splat,z,lam):
    ok=pixel[:-1]==pixel[1:]
    front=splat[:-1][ok]; back=splat[1:][ok]
    assert (z[front]<=z[back]).all()
    if lam<1:
        hit=lam*z[back]<=z[front]+1e-9
        return np.unique(back[hit]*len(z)+front[hit])
    # Going farther from the nadir camera, a shifted front may pass the rear.
    hit=lam*z[front]>=z[back]-1e-9
    return np.unique(front[hit]*len(z)+back[hit])


def make_masks(c,ids,codes,rng):
    n=len(c)
    masks=np.zeros((3,len(ids),n),bool)
    masks[:2,np.arange(len(ids)),ids]=True
    masks[2]=closure(n,codes,ids)
    for j,seed in enumerate(ids):
        size=int(masks[2,j].sum())
        if size>1:
            dist=((c-c[seed])**2).sum(1)
            dist[seed]=np.inf
            length=min(n-1,2*size)
            local=np.argpartition(dist,length-1)[:length]
            masks[1,j,rng.choice(local,size-1,replace=False)]=True
    assert np.array_equal(masks[1].sum(1),masks[2].sum(1))
    assert masks[:,np.arange(len(ids)),ids].all()
    a,b=divmod(codes,n)
    cross=np.array([np.sum(g[:,a]&~g[:,b],1) for g in masks])
    assert not cross[2].any()
    return masks,cross


def projected_in_frame(c,d):
    ok=[]
    for k,t in zip(d['K'],d['c2w']):
        uv,depth,_=projection(c,k.astype(float),t.astype(float))
        ok.append((depth>0)&(uv[:,0]>=0)&(uv[:,0]<=191)&(uv[:,1]>=0)&(uv[:,1]<=95))
    return np.stack(ok)


def scene(d):
    C,P,rgb,T,K,bg=[torch.from_numpy(d[k]).double() for k in
                    ('centers','params','rgb','target_c2w','target_K','bg')]
    args=(rgb,T[:3,:3],T[:3,3],K,bg,False)
    base=render(head,C,P,args)
    return C,P,args,base


def build(group,path):
    sid=path.stem
    rng=np.random.default_rng(int(hashlib.sha256(sid.encode()).hexdigest()[:8],16)+14)
    with np.load(OLD/'cache'/group/path.name) as d,np.load(path) as f:
        idx,seeds,lams,dz=select(group,sid,d,f,rng)
        if len(idx)==0:return sid,0
        c=d['centers'].astype(float)
        origin=d['target_c2w'][:3,3].astype(float)
        x=f['x'][idx]
        px=f['pix'][idx]
        n=len(c)
        _,_,_,base=scene(d)
        camera_ok=projected_in_frame(c[seeds],d)
        common=[];packed=[];crossings=[];fake=[]
        for i,lam in enumerate(lams):
            e32=edges(d['pixel'],d['splat'],d['z'].astype(float),lam)
            e64=edges(base['pixel'].numpy(),base['splat'].numpy(),base['z'].numpy(),lam)
            masks,cross=make_masks(c,seeds,np.union1d(e32,e64),rng)
            if group=='train' and i==0:
                # Exact old training reference and up-shift, including random-neighbor draws.
                with np.load(OLD/'union/pairs'/path.name) as old:
                    assert old['lam']==lam and old['n']==n
                    for k,value in [('base',x),('idx',idx),('seed',seeds),
                                    ('packed',np.packbits(masks,axis=2)),('cross',cross)]:
                        np.testing.assert_array_equal(value,old[k])
                    feats=old['fake']
            else:
                feats=features(d,np.tile(seeds,3),np.tile(px,3),lam,masks.reshape(-1,n)).reshape(3,len(idx),52)
            assert np.isfinite(feats).all()
            np.testing.assert_allclose(feats[0,:,-3:],feats[1,:,-3:])
            np.testing.assert_allclose(feats[0,:,-3:],feats[2,:,-3:])
            moved=origin+lam*(c[seeds]-origin)
            common.append(np.sum(camera_ok&projected_in_frame(moved,d),axis=0))
            packed.append(np.packbits(masks,axis=2));crossings.append(cross);fake.append(feats)
        counts=np.stack(common)
        dest=HERE/'pairs'/group/path.name
        np.savez_compressed(dest,base=x,fake=np.stack(fake),idx=idx,seed=seeds,lam=lams,n=n,
                            packed=np.stack(packed),cross=np.stack(crossings),dz=dz,
                            common3=counts==3,ncommon=counts)
    return sid,len(idx)


def replay(C,P,args,base,mask,lam):
    O,K=args[2],args[3]
    focal=(K[0,0]*K[1,1]).abs().sqrt().clamp_min(1e-6)
    m=torch.from_numpy(mask)
    moved,params=C.clone(),P.clone()
    moved[m]=O+lam*(C[m]-O)
    size=(lam*base['z'][m]/focal).clamp_min(head.voxel_size)
    adj=P[m,3:6].tanh()+(lam*base['size'][m]/size).log()[:,None]
    assert float(adj.abs().max())<1
    params[m,3:6]=torch.atanh(adj)
    shifted=render(head,moved,params,args)
    order,footprint=order_changes(base,shifted)
    changed,peak=rgb_changes(base['rgb'],shifted['rgb'])
    return order,footprint,changed,peak


def audit(group,p):
    with np.load(p) as data:
        n=int(data['n']);seeds=data['seed'];idx=data['idx'];dz=data['dz'];lams=data['lam']
        masks=np.unpackbits(data['packed'][:,2],axis=2,count=n).astype(bool)
        common=data['ncommon'];cross=data['cross']
    with np.load(OLD/'cache'/group/p.name) as d:
        C,P,args,base=scene(d)
    if group=='train':
        with (OLD/'precision_fix.csv').open() as fp:
            records=[r for r in csv.DictReader(fp) if r['sid']==p.stem]
        assert len(records)==len(seeds)
    rows=[]
    for i,lam in enumerate(lams):
        for j,seed in enumerate(seeds):
            if group=='train' and i==0:
                r=records[j]
                assert int(r['seed'])==seed and int(r['index'])==j
                assert int(r['updated_size'])==masks[i,j].sum() and float(r['lam'])==lam
                order=int(r['new_order_pixels']);foot=int(r['new_footprint_pixels'])
                changed=int(r['new_changed_pixels_8bit']);peak=float(r['new_rgb_max255'])
                source='prior_FP64_verified_same_mask'
            else:
                order,foot,changed,peak=replay(C,P,args,base,masks[i,j],lam)
                source='FP64_replay'
            rows.append(dict(group=group,sid=p.stem,seed=int(seed),cell=int(idx[j]),
                      direction=['up','down'][i],lam=lam,dz=dz[i,j],ncommon=common[i,j],
                      linked_size=int(masks[i,j].sum()),single_cross=cross[i,0,j],
                      random_cross=cross[i,1,j],linked_cross=cross[i,2,j],source=source,
                      order_pixels=order,footprint_pixels=foot,changed_pixels_8bit=changed,rgb_max255=peak))
    return rows


def main():
    start=time.perf_counter()
    rows=[]
    def sec():return round(time.perf_counter()-start,2)
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        for group,n in [('train',48),('holdout',16)]:
            dest=HERE/'pairs'/group
            dest.mkdir(exist_ok=True,parents=True)
            files=sorted((OLD/'features'/group).glob('*.npz'))
            assert len(files)==n
            futures=[pool.submit(build,group,p) for p in files]
            sizes={}
            for job in as_completed(futures):
                sid,count=job.result()
                sizes[sid]=count
                print(group,sid,count,'cumulative',sum(sizes.values()),sec(),flush=True)
            assert {p.stem for p in dest.glob('*.npz')}=={k for k,v in sizes.items() if v}
            if group=='train': assert sum(sizes.values())==2347
            print('READY',group,'scenes',sum(v>0 for v in sizes.values()),'seeds',sum(sizes.values()),sec(),flush=True)
        futures=[pool.submit(audit,g,p) for g in ['train','holdout'] for p in sorted((HERE/'pairs'/g).glob('*.npz'))]
        for job in as_completed(futures):
            part=job.result()
            rows+=part
            print('audit',part[0]['sid'],len(part),'cumulative',len(rows),sec(),flush=True)
    rows.sort(key=lambda r:(r['group'],r['sid'],r['cell'],r['direction']))
    with (HERE/'pairs_audit.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    for group in ['train','holdout']:
        for direction in ['up','down']:
            part=[r for r in rows if r['group']==group and r['direction']==direction]
            print(group,direction,len(part),flush=True)
            for k in ['dz','ncommon','linked_size','single_cross','random_cross','linked_cross','order_pixels',
                      'footprint_pixels','changed_pixels_8bit','rgb_max255']:
                v=np.array([r[k] for r in part])
                print(k,'min median max',*np.quantile(v,[0,.5,1]),'positive',sum(v>0),'equal3',sum(v==3))
    assert all(r['linked_cross']==r['order_pixels']==r['footprint_pixels']==r['changed_pixels_8bit']==0 for r in rows)
    print('PASS',len(rows),'linked pairs,',len(rows)*96*192,'pixels',sec(),flush=True)


if __name__=='__main__':
    with (HERE/'build_pairs.log').open('w',encoding='utf8') as log:
        sys.stdout=log
        main()
        sys.stdout=sys.__stdout__
