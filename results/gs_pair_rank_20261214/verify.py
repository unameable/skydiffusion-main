"""Check model-free audit rows, per-image summaries, and exploratory original-risk selection."""
from common import *
from PIL import Image
import hashlib
def read(f):
    with f.open(encoding='utf8') as inp:return list(csv.DictReader(inp))
def pair_check():
    rows=read(here/'pairs_audit.csv')+read(here/'role/train_pairs_audit.csv')
    assert len(rows)==8760
    assert all(int(r[k])==0 for r in rows for k in ('linked_cross','order_pixels','footprint_pixels','changed_pixels_8bit'))
    print('geometry',len(rows),len(rows)*192*96,'max diff x 255',max(float(r['rgb_max255']) for r in rows))
def check_outputs(folder,groups2,expected):
    per=read(folder/'move_per_image.csv')
    sums=read(folder/'move_summary.csv')
    assert len(per)==80*expected
    scenes=0
    for group in groups2:
        for path in sorted((folder/'render'/group).glob('*.npz')):
            scenes+=1
            rows=[x for x in per if x['group']==group and x['sid']==path.stem]
            assert len(rows)==expected
            with np.load(path) as data,np.load(folder/'cache'/group/(path.stem+'_label.npz')) as gt:
                methods,order,colors,h,ids=[data[k] for k in ['methods','index','final','height','ids']]
                assert [x['method'] for x in rows]==methods.tolist()
                assert (data['masks'][order[1:]].sum(1)==(int(data['count'])+4)//5).all()
                assert not data['masks'][order[0]].any()
                truth=gt['full'];mask=(truth>=700)&(truth<=850)&gt['validfull']&(ids[order[0]]>=0)
                abs_error=abs(h[:,mask]-truth[mask]);init=abs_error[order[0]]
                mae=abs_error.mean(1)
                psnr=-10*np.log10(((colors.astype(float)-gt['tar'])**2).mean((1,2,3)))
                bad=((abs_error>1.5625)&(init<=1.5625)).sum(1)
                for j,r in zip(order,rows):
                    np.testing.assert_allclose([float(r['mae']),float(r['psnr'])],[mae[j],psnr[j]],atol=1e-8)
                    assert int(r['spoiled'])==bad[j]
    assert scenes==80
    for r in sums:
        rr=[x for x in per if x['method']==r['method'] and (x['group']==r['group'] or r['group']=='both')]
        for k in ['spoiled','correct','moved','valid','better','worse','high_better']:
            assert sum(int(x[k]) for x in rr)==int(r[k])
        for k in ['mae','psnr']:np.testing.assert_allclose(np.mean([float(x[k]) for x in rr]),float(r[k]),atol=1e-9)
    print('reconciled',len(per),'outputs',max(float(r['check']) for r in per))
def exploratory():
    per=read(here/'role/move_per_image.csv')
    def x(method,k):return np.array([float(r[k]) for r in per if r['method']==method])
    draw=bootstrap_images()
    rows=[]
    for m in 'ARQUNL':
        ref='risk_'+m
        for metric in ['spoiled','mae']:
            l=x('risk_L',metric);z=x(ref,metric)
            if metric=='spoiled':
                delta=1-l[draw].sum(1)/z[draw].sum(1);v=1-l.sum()/z.sum()
            else:
                delta=(l-z)[draw].mean(1);v=(l-z).mean()
            lo,hi=np.quantile(delta,[.025,.975])
            rows.append(dict(control=ref,metric=metric,change=v,low=lo,high=hi,better=int((l<z).sum()),worse=int((l>z).sum())))
    write_csv('role/secondary',rows)
if __name__=='__main__':
    pair_check();exploratory()
    check_outputs(here,groups,16)
    check_outputs(here/'role',['role2','role3'],14)
    print('PASS')
