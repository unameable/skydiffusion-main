"""Read-only re-evaluation of the frozen predictions, including per-move attribution."""
import csv,json
import numpy as np
from geometry import files, scene, SHIFTS, HERE
from run_images import METHODS, OUT
from heads import fingerprint
from predict import png, POLICY
from labels import local_mae, truth

def write_table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows,group,method):
    subset=[r for r in rows if r['method']==method and (group=='both' or r['group']==group)]
    vec=lambda k:np.array([q[k] for q in subset])
    count=['pool','checked','moved','up','down','correct','spoiled','better','worse','pixels','high_better','low_better']
    result=dict(group=group,method=method,images=len(subset),active=int((vec('moved')>0).sum()),
                **{k:int(vec(k).sum()) for k in count})
    result.update(mae=float(vec('mae').mean()),psnr=float(vec('psnr').mean()),
                  spoil_pct=float(100*vec('spoiled').sum()/vec('correct').sum()))
    return result


def run():
    lock=json.loads((OUT/'frozen.json').read_bytes())
    assert lock['model']==fingerprint() and lock['policy']==fingerprint(POLICY)
    assert lock['protocol']==fingerprint(HERE/'protocol.md')
    rows=[];moves=[]
    for group in ('replica2','replica3'):
        for path in files(group):
            with np.load(OUT/'predictions'/path.name) as a:
                assert list(a['methods'])==list(METHODS)
                cols=a['ids'][a['chosen']]
                delta=a['delta']; final=a['final']; h=a['height']; t=a['dominant']
                valid=a['valid'];scores=a['scores'];n=len(a['ids']);check=float(a['check'])
            assert np.isfinite(final).all() and np.all((t[0]>=0)==(t>=0)) and check<1e-5
            gt,ok=truth(path)
            ok &= t[0].ravel()>=0
            err=abs(h.reshape(3,-1)[:,ok]-gt[ok])
            ref=err[0]; original=ref<=1.5625
            signed=h[0].ravel()[ok]-gt[ok]
            with np.load(path.with_name(path.stem+'_label.npz')) as f:
                rgb=f['tar'].astype(float)
            for i,name in enumerate(METHODS):
                e=err[i]; v=delta[i]
                assert np.all(np.isin(np.flatnonzero(v),cols))
                rows.append(dict(group=group,sid=path.stem,method=name,pool=n,checked=len(cols),
                        moved=int(np.count_nonzero(v)),up=int((v>0).sum()),down=int((v<0).sum()),
                        pixels=len(e),correct=int(original.sum()),spoiled=int((original & (e>1.5625)).sum()),
                        better=int((e<ref-1e-6).sum()),worse=int((e>ref+1e-6).sum()),
                        high_better=int(((e<ref-1e-6)&(signed>3.125)).sum()),
                        low_better=int(((e<ref-1e-6)&(signed < -3.125)).sum()),
                        mae=float(e.mean()),d_mae=float(e.mean()-ref.mean()),
                        psnr=float(-10*np.log10(np.mean((final[i]-rgb)**2))),baseline_check=check))
            chosen=np.flatnonzero(delta[2,cols]!=0)
            if len(chosen):
                d=scene(path)
                ids=cols[chosen]
                E,count=local_mae(d,ids,gt,ok)
                actual=delta[2,ids]
                a=(actual[:,None]==SHIFTS).argmax(1)
                assert valid[chosen,a].all()
                diff=E[:,0]-E[np.arange(len(ids)),a]
                np.testing.assert_allclose(np.sum(diff*count), (ref-err[2]).sum(),atol=1e-7,rtol=0)
                for j,r in enumerate(chosen):
                    moves.append(dict(group=group,sid=path.stem,gaussian=int(ids[j]),delta=float(actual[j]),
                            estimated=float(scores[r,a[j]]),realized=float(diff[j]),pixels=int(count[j]),
                            down_valid=int(valid[r,3]),down_gain=float(E[j,0]-E[j,3])))
    assert len(rows)==240
    write_table('per_image',rows)
    write_table('moves',moves)
    summary=[summarize(rows,g,m) for g in ('replica2','replica3','both') for m in METHODS]
    write_table('summary',summary)
    rng=np.random.default_rng(20261214)
    draw=np.hstack([rng.integers(a,a+40,size=(2000,40)) for a in (0,40)])
    pairs=[]
    for method in ['stay','down']:
        for key in ['mae','psnr']:
            values=lambda name:np.array([r[key] for r in rows if r['method']==name])
            diff=values('seven')-values(method)
            lo,hi=np.quantile(diff[draw].mean(1),[.025,.975])
            pairs.append(dict(comparator=method,metric=key,delta=diff.mean(),low=lo,high=hi,
                              negative=(diff<0).sum(),positive=(diff>0).sum(),unchanged=(diff==0).sum()))
    write_table('paired',pairs)
    seven=[r for r in rows if r['method']=='seven']
    cases=[min(seven,key=lambda r:r['d_mae']),max(seven,key=lambda r:r['d_mae']),
           next(r for r in seven if r['moved']==0)]
    out=OUT/'cases'
    out.mkdir(exist_ok=True)
    for r in cases:
        with np.load(OUT/'predictions'/(r['sid']+'.npz')) as data:
            for method,rgb in zip(METHODS,data['final']):
                png(out/(r['sid']+'_'+method+'.png'),rgb)
    print('cases',[(r['sid'],r['d_mae']) for r in cases])
    print('max original RGB delta',max(r['baseline_check'] for r in rows))
    for row in summary[-3:]:print(row)
    print(pairs)
if __name__=='__main__':
    run()
