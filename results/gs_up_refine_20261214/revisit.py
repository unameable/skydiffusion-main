"""Retrospective check. No change to the frozen rules; do not pool with new frames."""
from guard import *
from labels import truth
from run_fresh import metadata, LOCK

def run():
    assert metadata()==json.loads(LOCK.read_bytes())
    rows=[]
    for group in ('replica2','replica3'):
        for p in files(group):
            d=scene(p)
            with np.load(p) as data:
                d.update(prior=data['prior'],depth_axis=data['depth_axis'])
            with np.load(BASE/'comparison'/'predictions'/p.name) as a:
                t={k:a[k] for k in ('scores','valid','chosen','pixels','ids')}
                delta,ev=policies(d,t,threshold())
                np.testing.assert_array_equal(a['delta'][2],delta[1])
                original=a['height'][0]
            gt,ok=truth(p)
            ok &= np.isfinite(original.ravel())
            base=abs(original.ravel()[ok]-gt[ok])
            for j,name in enumerate(METHODS):
                h=render(d,delta[j])['height']
                e=abs(h.ravel()[ok]-gt[ok])
                rows.append(dict(group=group,sid=p.stem,method=name,up=(delta[j]>0).sum(),
                          down=(delta[j]<0).sum(),mae=e.mean(),spoiled=((base<=1.5625)&(e>1.5625)).sum()))
    write_csv('comparison/retrospective.csv',rows)
    for group in ('replica2','replica3','both'):
        print(group)
        for name in METHODS:
            lst=[r for r in rows if r['method']==name and (group=='both' or r['group']==group)]
            print(name,sum(x['up'] for x in lst),sum(x['spoiled'] for x in lst),np.mean([x['mae'] for x in lst]))

if __name__=='__main__':run()
