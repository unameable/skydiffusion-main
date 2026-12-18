"""Post hoc diagnostic restricted to movements accepted by the seven-position policy."""
import json
import numpy as np
from geometry import files,scene,render,D,SHIFTS
from labels import truth
from evaluate import OUT,write_table
from frozen_bev import fuse
import torch
import csv

def check():
    torch.set_num_threads(1)
    rows=[]
    for group in ('replica2','replica3'):
        for p in files(group):
            d=scene(p)
            with np.load(OUT/'predictions'/p.name) as t:
                original=t['height'][0]
                valid=t['dominant'][0]>=0
                candidates=t['ids'][t['chosen']]
                ids=candidates[t['valid'][:,3] & (t['delta'][2,candidates]!=0)]
                moves=t['delta'][2,ids]
                rgb=t['final'][0]
            # Generate both counterfactuals on identical nonoverlapping sites.
            fixed=np.zeros(len(d['z']))
            adaptive=fixed.copy()
            fixed[ids]=-D
            adaptive[ids]=moves
            outputs=[render(d,v) for v in (fixed,adaptive)]
            views=[rgb]+[fuse(d,x['rgb']) for x in outputs]
            gt,ok=truth(p)
            ok &= valid.ravel()
            with np.load(p.with_name(p.stem+'_label.npz')) as f:
                target=f['tar'].astype(float)
            base=abs(original.ravel()[ok]-gt[ok])
            row=dict(group=group,sid=p.stem,sites=len(ids))
            for key,h,y in zip(('stay','down','seven'),[original]+[x['height'] for x in outputs],views):
                err=abs(h.ravel()[ok]-gt[ok])
                row[key+'_mae']=float(err.mean())
                row[key+'_spoiled']=int(((base<=D/2)&(err>D/2)).sum())
                row[key+'_better']=int((err<base-1e-6).sum())
                row[key+'_worse']=int((err>base+1e-6).sum())
                row[key+'_psnr']=float(-10*np.log10(((target-y)**2).mean()))
            rows.append(row)
    write_table('same_sites',rows)
    rng=np.random.default_rng(20261214)
    res=[]
    for group in ['replica2','replica3','both']:
        data=[r for r in rows if r['group']==group or group=='both']
        draw=np.hstack([rng.integers(a,a+40,size=(2000,40)) for a in range(0,len(data),40)])
        for k in ['stay','down','seven']:
            vec=lambda key:np.array([a[key] for a in data])
            diff=vec('seven_mae')-vec(k+'_mae')
            lo,hi=np.quantile(diff[draw].mean(1),[.025,.975])
            res.append(dict(group=group,method=k,sites=vec('sites').sum(),mae=vec(k+'_mae').mean(),
                           spoiled=vec(k+'_spoiled').sum(),better=vec(k+'_better').sum(),worse=vec(k+'_worse').sum(),
                           psnr=vec(k+'_psnr').mean(),seven_minus_this=diff.mean(),low=lo,high=hi))
    write_table('same_summary',res)
    print(res[-3:])
    with (OUT/'moves.csv').open(encoding='utf8') as f:
        moved=list(csv.DictReader(f))
    delta=np.array([float(m['delta']) for m in moved])
    groups=[]
    for label,idx in [('all',delta!=0),('down',delta<0),('up',delta>0)]+[(str(x),delta==x) for x in SHIFTS[1:]]:
        numeric=lambda k:np.array([float(m[k]) for m in moved])[idx]
        gain=numeric('realized')
        groups.append(dict(step=label,n=len(gain),better=(gain>0).sum(),worse=(gain<0).sum(),
                        predicted=numeric('estimated').mean() if len(gain) else '',
                        actual=gain.mean() if len(gain) else '',pixel_error_reduction=(gain*numeric('pixels')).sum()))
    write_table('by_step',groups)
if __name__=='__main__':
    check()
