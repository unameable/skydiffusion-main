"""Secondary threshold-free check, using scores fixed before evaluation."""
from role_assess import *
from sklearn.metrics import roc_auc_score
def boot_auc(labels,scores,clusters,w):
    # Per-image pair contributions for positive versus negative comparisons.
    mat=np.zeros((40,40));positive=np.bincount(clusters[labels],minlength=40)
    negative=np.bincount(clusters[~labels],minlength=40)
    for q in range(40):
        neg=np.sort(scores[(clusters==q)&~labels])
        pos=scores[labels]
        win=.5*(np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))
        mat[:,q]=np.bincount(clusters[labels],weights=win,minlength=40)
    auc=((w@mat)*w).sum(1)/((w@positive)*(w@negative))
    np.testing.assert_allclose(auc[0],roc_auc_score(labels,scores),atol=1e-12)
    np.testing.assert_allclose(auc[1],roc_auc_score(labels,scores,sample_weight=w[1,clusters]),atol=1e-12)
    return auc

def check():
    tables=[];rng=np.random.default_rng(20261214)
    for g in groups:
        records=[];base=[]
        for sid in sids(g):
            y,margin,ok,uniq=read_query(g,sid)
            with np.load(here/'features'/g/(sid+'.npz')) as f,np.load(here/'scores'/g/(sid+'.npz')) as s:
                base=s['original'].astype(float).mean(1)[:,f['idx']]
                motion=margin.mean(1)
                ii=f['ids'][f['idx']];zncc=f['gain'][ii]
            records.append((y,np.vstack([motion,base,zncc]),ok,uniq))
        w=np.vstack([np.ones(40),rng.multinomial(40,[.025]*40,size=2000)])
        stats=[]
        for j in [2,3]:
            Y=np.concatenate([r[0][r[j]] for r in records])
            score=np.concatenate([r[1][:,r[j]] for r in records],axis=1)
            cluster=np.concatenate([np.full(r[j].sum(),i) for i,r in enumerate(records)])
            auc=np.stack([boot_auc(Y,ss,cluster,w) for ss in score])
            ap=np.array([average_precision_score(Y,ss) for ss in score])
            stats.append(np.column_stack([ap,auc]))
        tables.append(np.stack(stats))
    rows=[];meth=['pair_'+k for k in arms]+['risk_'+k for k in arms]+['ZNCC']
    for group,t in zip([*groups,'macro'],tables+[np.mean(tables,axis=0)]):
        for i,mode in enumerate(['cells','unique']):
            for j,name in enumerate(meth):
                d=t[i,meth.index('pair_L'),1:]-t[i,j,1:]
                lo,hi=np.quantile(d[1:],[.025,.975])
                rows.append(dict(group=group,mode=mode,method=name,AP=t[i,j,0],AUROC=t[i,j,1],L_minus_auc=d[0],lo=lo,hi=hi))
                if group=='macro' and i==0:print(name,t[i,j,:2].round(5),'delta',np.round([d[0],lo,hi],5))
    write_csv('candidate_ranking',rows)
if __name__=='__main__':check()
