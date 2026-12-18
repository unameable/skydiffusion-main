"""Evaluate choice on query cells and distinct primitives. Images are the bootstrap units."""
from role_run import role,configure
configure()
from common import *
import outcomes
from assess import natural,credit,average_precision_score

def read_query(g,sid):
    with np.load(here/'features'/g/(sid+'.npz')) as f,np.load(here/'scores'/g/(sid+'.npz')) as s:
        idx=f['idx'];pixel=f['pix'][idx];ids=f['ids'][idx];w=f['w'][idx]
        margin=s['original'][:,:,idx].astype(float)-s['lower'].astype(float)
    with np.load(here/'cache'/g/(sid+'.npz')) as d,np.load(here/'cache'/g/(sid+'_label.npz')) as l:
        gt=l['full'].ravel()[pixel]
        delta=d['centers'][ids,2].astype(float)-gt
        before=np.abs(delta);after=np.abs(delta-3.125)
        ok=l['validfull'].ravel()[pixel]&(gt>=700)&(gt<=850)&(np.abs(before-after)>1e-6)
    order=np.lexsort((idx,-w,ids));_,j=np.unique(ids[order],return_index=True)
    unique=np.zeros(len(idx),bool);unique[order[j]]=True
    return before>after,margin,ok,ok&unique
def choice():
    rng=np.random.default_rng(20261214)
    table=[];results=[];per=[];seed_report=[];ap=[]
    for group in groups:
        records=[];ys=[];ss=[]
        for sid in sids(group):
            y,score,valid,uniq=read_query(group,sid)
            labels,orig,pref=natural(group,sid)
            assert np.array_equal(pref[0],y[valid])
            np.testing.assert_allclose(pref[1],score.mean(1)[:,valid],atol=1e-9)
            ys.append(labels);ss.append(orig)
            item=[]
            for mode,ok in [('cells',valid),('unique',uniq)]:
                credit_down=credit(score.mean(1));d=ok&y;t=ok&~y
                win=credit_down[:,d].sum(1);keep=(1-credit_down[:,t]).sum(1)
                a=np.column_stack([win,keep,np.full(len(arms),d.sum()),np.full(len(arms),t.sum())])
                item.append(a)
                for i,arm in enumerate(arms):
                    per.append(dict(group=group,sid=sid,mode=mode,arm=arm,down=int(d.sum()),stay=int(t.sum()),down_hits=win[i],stay_hits=keep[i]))
            records.append((np.array(item),score[:,:,valid],y[valid]))
        labels=np.concatenate(ys);s=np.concatenate(ss,axis=2)
        for i,arm in enumerate(arms):
            ap.append(dict(group=group,arm=arm,pos=int(labels.sum()),neg=int((labels==0).sum()),
                           AP=average_precision_score(labels,s[i].mean(0))))
        y=np.concatenate([r[2] for r in records]);margin=np.concatenate([r[1] for r in records],axis=2)
        for i,a in enumerate(arms):
            for j,seed in enumerate(seeds):
                hit=credit(margin[i,j])
                seed_report.append(dict(group=group,arm=a,seed=seed,balanced=.5*(hit[y].mean()+1-hit[~y].mean())))
        # [2001, 2 counting rules, methods, 4 counts].
        draw=np.vstack([np.ones(40),rng.multinomial(40,[.025]*40,size=2000)])
        tot=np.einsum('bi,imak->bmak',draw,np.stack([r[0] for r in records]))
        assert (tot[:,:,:,2:]>0).all()
        down=tot[:,:,:,0]/tot[:,:,:,2];stay=tot[:,:,:,1]/tot[:,:,:,3]
        table.append((tot,down,stay))
    write_csv('candidate_per_image',per);write_csv('candidate_by_seed',seed_report);write_csv('detection',ap)
    # Macro averaging within each replicate gives the two areas equal weight.
    sums=table[0][0]+table[1][0]
    table.append((sums,(table[0][1]+table[1][1])*.5,(table[0][2]+table[1][2])*.5))
    for group,(tot,down,stay) in zip(groups+['macro'],table):
        ba=(down+stay)/2
        for j,mode in enumerate(['cells','unique']):
            for i,name in enumerate(arms):
                d=ba[:,j,arms.index('L')]-ba[:,j,i]
                lo,hi=np.quantile(d[1:],[.025,.975])
                counts=tot[0,j,i]
                results.append(dict(group=group,mode=mode,arm=name,down=int(counts[2]),stay=int(counts[3]),
                  down_hits=counts[0],stay_hits=counts[1],down_acc=down[0,j,i],stay_acc=stay[0,j,i],
                  balanced=ba[0,j,i],L_minus_this=d[0],lo=lo,hi=hi))
                if group=='macro':print(mode,name,'move,keep,BA,diff,lo,hi',np.round([down[0,j,i],stay[0,j,i],ba[0,j,i],d[0],lo,hi],5))
    write_csv('choice',results)
    test={a:bool(all(r['L_minus_this']>0 for r in results if r['arm']==a and r['mode']=='cells' and r['group'] in groups)
          and next(r['lo'] for r in results if r['arm']==a and r['mode']=='cells' and r['group']=='macro')>0) for a in arms if a!='L'}
    test.update(role_gain=test['Q'] and test['R'],linked_gain=test['U'] and test['N'])
    (here/'conditions.json').write_text(json.dumps(test,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='choice':choice()
    elif sys.argv[1]=='move':
        rows=[]
        for g in groups:
            for sid in sids(g):rows.extend(outcomes.evaluate_one(g,sid))
        assert len(rows)==80*14
        outcomes.aggregate(rows,target='pair_L',comparator='risk_A')
    else:raise ValueError(sys.argv[1])
