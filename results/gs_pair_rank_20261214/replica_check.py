"""Compare already frozen selectors. No training, no threshold calibration."""
from replica_run import c,folder,hashes
from common import *
import outcomes
sys.path.insert(0,str(folder.parent))
from verify import check_outputs
assert hashes()==json.loads((folder/'fixed_weights.json').read_text())
def run():
    rows=[]
    for g in groups:
        for sid in sids(g):rows.extend(outcomes.evaluate_one(g,sid))
    assert len(rows)==1120
    summary=outcomes.aggregate(rows,target='risk_L',comparator='risk_A')
    report={(r['group'],r['method']):r for r in summary}
    def col(m,k):
        return np.array([r[k] for r in rows if r['method']==m])
    draw=bootstrap_images()
    comparisons=[];verdict={}
    for a in ['A','U','N','Q','R']:
        method='risk_'+a
        x=col('risk_L','spoiled');y=col(method,'spoiled')
        reduction=1-x[draw].sum(1)/y[draw].sum(1)
        lo,hi=np.quantile(reduction,[.025,.975])
        lower,upper=np.quantile(reduction,[.0125,.9875])
        both=all(report[k,'risk_L']['spoiled']<report[k,method]['spoiled'] for k in groups)
        value=1-x.sum()/y.sum()
        comparisons.append(dict(control=method,both=both,relative_reduction=value,
                                lo=lo,hi=hi,lo975=lower,hi975=upper,less=int((x<y).sum()),
                                equal=int((x==y).sum()),more=int((x>y).sum())))
        verdict['fewer_vs_'+a]=bool(both and (lower if a in 'UN' else lo)>0)
    verdict['linked_support']=all(verdict['fewer_vs_'+a] for a in 'AUN')
    verdict['both_mae']=all(report[g,'risk_A']['target_minus_this_mae_mean']<0 for g in groups)
    verdict['mae_upper_negative']=report['both','risk_A']['target_minus_this_mae_hi']<0
    verdict['psnr']=report['both','risk_L']['vs_fixed_psnr_mean']>=-.01
    verdict['replacement']=all(verdict[k] for k in ['fewer_vs_A','both_mae','mae_upper_negative','psnr'])
    write_csv('paired',comparisons)
    (folder/'decisions.json').write_text(json.dumps(verdict,indent=2))
    check_outputs(folder,groups,14)
    print(verdict,flush=True)
if __name__=='__main__':run()
