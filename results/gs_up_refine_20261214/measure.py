"""GT is opened only after all 80 images and their policy hashes are complete."""
from run_fresh import *
from labels import truth,local_mae

def summary(per,group,name):
    rows=[r for r in per if r['method']==name and (r['group']==group or group=='all')]
    col=lambda k:np.array([r[k] for r in rows])
    counts='checked up down up_better up_worse up_reduction correct spoiled better worse'.split()
    return dict(group=group,method=name,images=len(rows),active=int((col('up')>0).sum()),
                **{k:col(k).sum() for k in counts},
                mae=col('mae').mean(),psnr=col('psnr').mean())

def main():
    assert metadata()==json.loads(LOCK.read_bytes())
    hashes=json.loads((OUT/'predictions.json').read_bytes())
    assert len(hashes)==80
    jobs=list(scenes())
    for _,p in jobs:
        assert hashes[p.name]==fingerprint(OUT/'predictions'/p.name)
    rows=[];up=[]
    for group,p in jobs:
        with np.load(OUT/'predictions'/p.name) as f:
            data={k:f[k] for k in f.files}
        delta=data['delta'];idx=data['index']
        h=data['height'][idx].reshape(len(idx),-1)
        y=data['final'][idx]
        ids=data['up_up_ids']; move=data['up_shift']; votes=data['up_votes']
        assert np.array_equal(votes.sum(1)>=2,delta[3,ids]>0)
        assert (delta[3]>0).sum()==(delta[4]>0).sum()
        gt,ok=truth(p)
        ok &= np.isfinite(h[0])
        assert np.isfinite(h[:,ok]).all()
        with np.load(p.with_name(p.stem+'_label.npz')) as lab:
            rgb=lab['tar'].astype(float)
        e=abs(h[:,ok]-gt[ok]);orig=e[0]
        inside=orig<=1.5625
        E,n=local_mae(scene(p),ids,gt,ok)
        a=(move[:,None]==SHIFTS).argmax(1)
        diff=E[:,0]-E[np.arange(len(ids)),a]
        for j,g in enumerate(ids):
            up.append(dict(group=group,sid=p.stem,gaussian=g,delta=move[j],pixels=n[j],
                           predicted=data['up_predicted'][j],actual=diff[j],
                           texture=int(votes[j,0]),depth=int(votes[j,1]),neighbor=int(votes[j,2]),
                           texture_margin=data['up_texture'][j],depth_margin=data['up_depth'][j],
                           neighbor_margin=data['up_neighbor'][j],
                           accepted=int(delta[3,g]>0),matched=int(delta[4,g]>0)))
        for k,m in enumerate(METHODS):
            keep=delta[k,ids]>0
            contribution=(diff[keep]*n[keep]).sum()
            if k!=0:
                np.testing.assert_allclose((e[2]-e[k]).sum(),contribution,rtol=0,atol=1e-7)
            rows.append(dict(group=group,sid=p.stem,method=m,checked=len(data['chosen']),up=keep.sum(),
                             down=(delta[k]<0).sum(),up_better=(diff[keep]>0).sum(),
                             up_worse=(diff[keep]<0).sum(),up_reduction=contribution,
                             correct=inside.sum(),spoiled=(inside & (e[k]>1.5625)).sum(),
                             better=(e[k]<orig-1e-6).sum(),worse=(e[k]>orig+1e-6).sum(),
                             mae=e[k].mean(),psnr=-10*np.log10(((y[k]-rgb)**2).mean())))
    write_csv('comparison/per_image.csv',rows)
    write_csv('comparison/up_moves.csv',up)
    stats=[summary(rows,g,m) for g in ('next2','next3','all') for m in METHODS]
    write_csv('comparison/summary.csv',stats)
    rng=np.random.default_rng(20261214)
    paired=[]
    for group in ('next2','next3','all'):
        subset=[r for r in rows if r['group']==group or group=='all']
        draw=np.column_stack([rng.integers(i,i+40,size=(2000,40)) for i in range(0,len(subset)//5,40)])
        for other in METHODS:
            if other=='guard':continue
            for key in ['mae','spoiled','psnr']:
                val=lambda name:np.array([r[key] for r in subset if r['method']==name])
                shift=val('guard')-val(other)
                lo,hi=np.quantile(shift[draw].mean(1),[.025,.975])
                paired.append(dict(group=group,other=other,metric=key,mean=shift.mean(),lo=lo,hi=hi,
                                   lower=(shift<-1e-12).sum(),equal=(abs(shift)<=1e-12).sum(),
                                   higher=(shift>1e-12).sum()))
    write_csv('comparison/paired.csv',paired)
    print('Verified',len(rows),'rows and',len(up),'up moves')
    for row in stats[-5:]: print(row)
    print([r for r in paired if r['metric']=='mae' and r['group']=='all'])
if __name__=='__main__':main()
