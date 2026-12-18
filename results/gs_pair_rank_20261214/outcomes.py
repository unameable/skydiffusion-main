"""Recompute metrics from the saved scene arrays and compare methods by image."""
from common import *
from PIL import Image
def evaluate_one(group,sid):
    folder=here/'render'/group
    with np.load(folder/(sid+'.npz')) as data:
        names=data['methods'];index=data['index']
        h=data['height'];ids=data['ids'];colors=data['final'];masks=data['masks']
        n=int(data['count']);peak=float(data['peak'])
    assert np.isfinite(h).all() and np.isfinite(colors).all()
    with np.load(here/'cache'/group/(sid+'_label.npz')) as lab:
        gt=lab['full'].astype(float)
        ok=lab['validfull']&(gt>=700)&(gt<=850)&(ids[index[0]]>=0)
        rgb=lab['tar'].astype(float)
    assert ok.any() and ((ids>=0)==(ids[0]>=0)).all()
    err=np.abs(h-gt)
    e0=err[index[0]]
    correct=ok&(e0<=1.5625);high=ok&((h[index[0]]-gt)>3.125)
    records=[]
    for name,i in zip(names,index):
        moved=int(masks[i].sum())
        assert moved==(0 if name=='fixed' else (n+4)//5)
        image=folder/(sid+'_'+name+'.png')
        if image.exists():
            np.testing.assert_array_equal(np.asarray(Image.open(image)),np.rint(colors[i].clip(0,1)*255).astype(np.uint8).transpose(1,2,0))
        records.append(dict(group=group,sid=sid,method=name,candidates=n,moved=moved,valid=int(ok.sum()),
                correct=int(correct.sum()),spoiled=int((correct&(err[i]>1.5625)).sum()),
                high=int(high.sum()),high_better=int((high&(err[i]<e0-1e-6)).sum()),
                better=int((ok&(err[i]<e0-1e-6)).sum()),worse=int((ok&(err[i]>e0+1e-6)).sum()),
                mae=float(err[i][ok].mean()),psnr=float(-10*np.log10(((colors[i]-rgb)**2).mean())),check=peak))
    return records

def aggregate(rows,tag='move',target='pair_R',comparator='risk_A'):
    write_csv(tag+'_per_image',rows)
    methods=list(dict.fromkeys(r['method'] for r in rows))
    result=[]
    for group in [*groups,'both']:
        subset=[r for r in rows if group=='both' or r['group']==group]
        def col(m,k):return np.array([r[k] for r in subset if r['method']==m])
        n=len(col(target,'mae'))
        assert n==(80 if group=='both' else 40)
        draws=bootstrap_images() if n==80 else np.random.default_rng(20261214).integers(0,n,(2000,n))
        for m in methods:
            row=dict(group=group,method=m,num=n,active=int((col(m,'moved')>0).sum()))
            for k in ['candidates','moved','valid','correct','spoiled','high','high_better','better','worse']:row[k]=int(col(m,k).sum())
            row['spoil_rate']=row['spoiled']/row['correct']
            for k in ['mae','psnr']:
                x=col(m,k);row[k]=x.mean()
                for prefix,diff in [('vs_fixed',x-col('fixed',k)),('target_minus_this',col(target,k)-x)]:
                    for label,val in uncertainty(diff,draws).items():row[prefix+'_'+k+'_'+label]=val
            delta=col(m,'mae')-col('fixed','mae')
            row.update(win=int(sum(delta<0)),tie=int(sum(delta==0)),lose=int(sum(delta>0)))
            result.append(row)
            if group=='both':print(m,row['moved'],row['spoiled'],round(row['mae'],7),round(row['vs_fixed_mae_mean'],7),round(row['vs_fixed_psnr_mean'],7),flush=True)
    write_csv(tag+'_summary',result)
    table={(r['group'],r['method']):r for r in result}
    passed={}
    for control in ['fixed',comparator]:
        passed['lower_both_'+control]=all(table[g,control]['target_minus_this_mae_mean']<0 for g in groups)
        passed['upper_below_zero_'+control]=table['both',control]['target_minus_this_mae_hi']<0
    passed['spoilage']=table['both',target]['spoiled']<=table['both',comparator]['spoiled']
    passed['psnr']=table['both',target]['vs_fixed_psnr_mean']>=-.01
    passed['passes_all']=all(passed.values())
    (here/(tag+'_conditions.json')).write_text(json.dumps(passed,indent=2))
    return result
if __name__=='__main__':
    rows=[]
    for group in groups:
        for sid in sids(group):rows+=evaluate_one(group,sid)
    assert len(rows)==1280
    print('Baseline maximum reconstruction residual',max(r['check'] for r in rows))
    aggregate(rows)
