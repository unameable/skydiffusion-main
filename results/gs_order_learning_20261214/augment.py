"""Paired upward training examples. No test scene is perturbed."""
from extract import root,features,np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
import time,csv,hashlib,os
output=root/'union' if os.getenv('ORDER_PRECISION')=='union' else root

def labels(group,sid):
    f=root/'cache'/group/sid
    with np.load(str(f)+'.npz') as d,np.load(str(f)+'_label.npz') as l:
        h=d['h'];gt=l['gt']
        use=d['inside']&l['valid']&(gt>=700)&(gt<=850)&(np.ptp(h[:3],0)<=1.5625)
        delta=h-gt
        high=use&(delta.min(0)>3.125)
        right=use&(np.abs(delta).max(0)<=1.5625)
        y=np.where(high,1,np.where(right,0,-1))
        return y.ravel(),(l['vis']>=2).ravel()

def adjacency(d,lam):
    p=d['pixel'];s=d['splat'];z=d['z'].astype(float)
    ok=p[:-1]==p[1:]
    front=s[:-1][ok];back=s[1:][ok]
    assert np.all(z[back]>=z[front]) and 0<lam<1
    hit=z[back]*lam<=z[front]+1e-9
    n=len(z)
    codes=np.unique(back[hit]*n+front[hit])
    return codes//n,codes%n

def make_groups(d,ids,lam,rng,sid):
    C=d['centers'].astype(float);m=len(ids);n=len(C)
    a,b=adjacency(d,lam)
    if output!=root:
        with np.load(root/'precision_edges'/(sid+'.npz')) as e:
            both=np.unique(np.concatenate([a*n+b,e['a'].astype(np.int64)*n+e['b']]))
            a,b=both//n,both%n
    graph=csr_matrix((np.ones(len(a),dtype=np.int8),(a,b)),shape=(n,n))
    masks=np.zeros((3,m,n),bool);num=np.zeros((3,m),int)
    for j,seed in enumerate(ids):
        members=breadth_first_order(graph,int(seed),directed=True,return_predecessors=False)
        k=len(members)
        masks[:,j,seed]=True
        masks[2,j,members]=True
        dist=((C-C[seed])**2).sum(1)
        dist[seed]=np.inf
        pool=min(n-1,2*k)
        nearest=np.argpartition(dist,pool-1)[:pool]
        if k>1:masks[1,j,rng.choice(nearest,k-1,replace=False)]=True
        for arm in range(3):
            v=masks[arm,j]
            num[arm,j]=np.count_nonzero(v[a]&~v[b])
        assert not num[2,j] and masks[1,j].sum()==k
    return masks,num

def prepare(p):
    sid=p.stem
    y,v=labels('train',sid)
    rng=np.random.default_rng(int(hashlib.sha256(sid.encode()).hexdigest()[:8],16)+14)
    with np.load(p) as f,np.load(root/'cache/train'/p.name) as d,np.load(root/'cache/train'/(sid+'_label.npz')) as truth:
        gids,pix=f['ids'],f['pix'];c=d['centers'].astype(float);o=d['target_c2w'][:3,3].astype(float)
        lam=1+6.25/(750-o[2])
        z=c[gids,2];z1=o[2]+lam*(z-o[2])
        gt=truth['full'].ravel()[pix]
        ok=(y==0)&v&(f['w']>.2)&truth['validfull'].ravel()[pix]&(np.abs(z-gt)<=1.5625)&(z1-gt>3.125)
        candidates=rng.permutation(np.where(ok)[0])
        _,keep=np.unique(gids[candidates],return_index=True)
        idx=candidates[np.sort(keep)[:64]]
        if not len(idx):return []
        seeds=gids[idx]
        masks,cross=make_groups(d,seeds,lam,rng,sid)
        fake=features(d,np.tile(seeds,3),np.tile(pix[idx],3),lam,masks.reshape(-1,len(c))).reshape(3,len(idx),-1)
        base=f['x'][idx]
        assert np.allclose(fake[:,:, -3:],fake[:1,:, -3:])
        # An unchanged membership mask should reproduce the original observations.
        control=features(d,seeds[:2],pix[idx[:2]],lam,np.zeros_like(masks[0,:2]))
        np.testing.assert_allclose(control,base[:2],atol=1e-6)
        np.savez_compressed(output/'pairs'/p.name,base=base,fake=fake,seed=seeds,idx=idx,
            packed=np.packbits(masks,axis=2),n=len(c),lam=lam,cross=cross)
        return [dict(sid=sid,cell=int(i),seed=int(seeds[j]),height_shift=z1[i]-z[i],size=masks[2,j].sum(),
            B_cross=cross[0,j],C_cross=cross[1,j],D_cross=cross[2,j],
            source_BD=np.max(np.abs(fake[0,j,10:-3]-fake[2,j,10:-3])),
            source_CD=np.max(np.abs(fake[1,j,10:-3]-fake[2,j,10:-3])),
            target_BD=np.max(np.abs(fake[0,j,:10]-fake[2,j,:10]))) for j,i in enumerate(idx)]

if __name__=='__main__':
    start=time.time()
    (output/'pairs').mkdir(exist_ok=True,parents=True)
    files=sorted((root/'features/train').glob('*.npz'))
    assert len(files)==48
    rows=[]
    for p in files:
        r=prepare(p);rows.extend(r)
        print(p.stem,len(r),len(rows),round(time.time()-start,2),flush=True)
    with (output/'paired_audit.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    for k in list(rows[0])[3:]:
        v=np.array([r[k] for r in rows])
        print(k,np.quantile(v,[0,.5,1]),(v>1e-6).sum())
