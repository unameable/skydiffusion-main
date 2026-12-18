"""Train-only construction for deciding whether or not to lower a queried primitive.

Cache access is limited to prior training inputs, training reference depths and
training features. No score or decision threshold from a fitted head is read.
"""
import sys, time, csv, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent))
from build_pairs import OLD, np, features, scene, edges, make_masks, replay, init
from rays import projection,patches


def choose(d,f):
    # Exact candidate logic from trial.choose(detail=True), no model imports.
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
    return candidates,ids,gains/np.maximum(count,1),lam


def candidate_indices(f,ids,candidates):
    # De-duplicate before any reference depth is opened.
    cols=np.flatnonzero(candidates)
    order=np.lexsort((cols,-f['w'][cols],ids[cols]))
    unique,first=np.unique(ids[cols[order]],return_index=True)
    idx=np.sort(cols[order[first]])
    assert len(idx)==len(unique)
    return idx


def train_labels(path,d,f,idx,ids,lam):
    z=d['centers'][ids[idx],2].astype(float)
    O=float(d['target_c2w'][2,3])
    moved=O+lam*(z-O)
    exact=z-3.125
    pix=f['pix'][idx]
    with np.load(OLD/'cache/train'/(path.stem+'_label.npz')) as l:
        gt=l['full'].ravel()[pix].astype(float)
        valid=l['validfull'].ravel()[pix]&(gt>=700)&(gt<=850)
    delta=np.abs(z-gt)-np.abs(moved-gt)
    exact_delta=np.abs(z-gt)-np.abs(exact-gt)
    decisive=valid&(np.abs(delta)>=.5)
    same=decisive&((delta*exact_delta)>0)
    stats=dict(unique=len(idx),valid=int(sum(valid)),decisive=int(sum(decisive)),same=int(sum(same)))
    return idx[same],delta[same],exact_delta[same],z[same]-moved[same],stats


def build(path):
    sid=path.stem
    rng=np.random.default_rng(int(hashlib.sha256(sid.encode()).hexdigest()[:8],16)+14)
    with np.load(OLD/'cache/train'/path.name) as d,np.load(path) as f:
        candidates,ids,gains,_=choose(d,f)
        pool=candidate_indices(f,ids,candidates)
        lam=1+3.125/(float(d['target_c2w'][2,3])-750)
        idx,delta,exact_delta,drop,stats=train_labels(path,d,f,pool,ids,lam)
        seeds=ids[idx];pix=f['pix'][idx];n=len(d['centers']);m=len(idx)
        assert len(np.unique(seeds))==m
        if m:
            _,_,_,base=scene(d)
            e32=edges(d['pixel'],d['splat'],d['z'].astype(float),lam)
            e64=edges(base['pixel'].numpy(),base['splat'].numpy(),base['z'].numpy(),lam)
            masks,cross=make_masks(d['centers'].astype(float),seeds,np.union1d(e32,e64),rng)
            fake=features(d,np.tile(seeds,3),np.tile(pix,3),lam,masks.reshape(-1,n)).reshape(3,m,52)
            assert np.isfinite(fake).all()
            np.testing.assert_allclose(fake[0,:,-3:],fake[1,:,-3:])
            np.testing.assert_allclose(fake[0,:,-3:],fake[2,:,-3:])
        else:
            masks=np.zeros((3,0,n),bool);cross=np.empty((3,0),int)
            fake=np.empty((3,0,52),np.float32)
        np.savez_compressed(HERE/'train'/path.name,base=f['x'][idx],fake=fake,
                            idx=idx,seed=seeds,better=delta>0,lam=lam,n=n,pix=pix,
                            gain=gains[seeds],packed=np.packbits(masks,axis=2),cross=cross,
                            drop=drop,delta=delta,exact_delta=exact_delta)
        return dict(sid=sid,candidate_cells=int(sum(candidates)),**stats,
                    better=int(sum(delta>0)),worse=int(sum(delta<0)))


def audit(path):
    with np.load(path) as data:
        n=int(data['n']);seeds=data['seed'];idx=data['idx'];lam=float(data['lam'])
        masks=np.unpackbits(data['packed'][2],axis=1,count=n).astype(bool)
        pix,delta,exact,drop,cross,better=[data[k] for k in ('pix','delta','exact_delta','drop','cross','better')]
        assert (np.abs(delta)>=.5).all() and (delta*exact>0).all()
        assert np.array_equal(better,delta>0) and not cross[2].any()
    if not len(idx):return []
    with np.load(OLD/'cache/train'/path.name) as d:
        C,P,args,base=scene(d)
    rows=[]
    for j,s in enumerate(seeds):
        order,foot,changed,peak=replay(C,P,args,base,masks[j],lam)
        rows.append(dict(sid=path.stem,cell=int(idx[j]),seed=int(s),pix=int(pix[j]),
                         better=int(better[j]),error_reduction=delta[j],exact_reduction=exact[j],
                         lam=lam,drop=drop[j],linked_size=int(masks[j].sum()),single_cross=cross[0,j],
                         random_cross=cross[1,j],linked_cross=cross[2,j],order_pixels=order,
                         footprint_pixels=foot,changed_pixels_8bit=changed,rgb_max255=peak))
    return rows


def save(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    start=time.perf_counter()
    def sec():return round(time.perf_counter()-start,2)
    dest=HERE/'train';dest.mkdir(exist_ok=True)
    files=sorted((OLD/'features/train').glob('*.npz'))
    assert len(files)==48
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        counts=[]
        for job in as_completed([pool.submit(build,p) for p in files]):
            c=job.result();counts.append(c)
            print('train',c['sid'],'original',c['worse'],'lower',c['better'],sec(),flush=True)
        counts.sort(key=lambda r:r['sid'])
        save('train_pairs_scenes.csv',counts)
        total={k:sum(r[k] for r in counts) for k in list(counts[0])[1:]}
        active=sum(r['same']>0 for r in counts)
        print('READY',total,'scenes',active,'of',len(counts),sec(),flush=True)
        assert {p.name for p in files}=={p.name for p in dest.glob('*.npz')}
        rows=[]
        for job in as_completed([pool.submit(audit,dest/p.name) for p in files]):
            part=job.result()
            rows.extend(part)
            if part:print('audit',part[0]['sid'],len(part),'cumulative',len(rows),sec(),flush=True)
    rows.sort(key=lambda r:(r['sid'],r['cell']))
    assert len(rows)==total['same']
    save('train_pairs_audit.csv',rows)
    for name in ('drop','linked_size','single_cross','random_cross','linked_cross','order_pixels',
                 'footprint_pixels','changed_pixels_8bit','rgb_max255'):
        v=np.array([r[name] for r in rows])
        print(name,'min median max',*np.quantile(v,[0,.5,1]),'positive',sum(v>0))
    assert all(r['linked_cross']==r['order_pixels']==r['footprint_pixels']==r['changed_pixels_8bit']==0 for r in rows)
    print('PASS',len(rows),'linked pairs,',len(rows)*96*192,'pixels',sec(),flush=True)


if __name__=='__main__':
    with (HERE/'role_pairs.log').open('w',encoding='utf8') as log:
        sys.stdout=log
        main()
        sys.stdout=sys.__stdout__
