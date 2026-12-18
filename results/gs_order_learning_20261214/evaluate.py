"""Evaluate fixed scores; AP with ties and an image-cluster paired bootstrap."""
from augment import labels,root,np,output
from sklearn.metrics import average_precision_score,roc_auc_score
import json,csv
arms='ABCD';seeds=[14,114,214,314,414]
def save(name,rows):
    with (output/(name+'.csv')).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

def load(group):
    scenes={}
    for p in sorted((output/'scores'/group).glob('*.npy')):
        scores=np.load(p).astype(float)
        y,v=labels(group,p.stem)
        with np.load(root/'features'/group/(p.stem+'.npz')) as d:
            missing=(d['w']==0)
        scenes[p.stem]=(y,v,scores,missing)
    return scenes
def cells(scenes,hard=True):
    pieces=[]
    for i,(sid,(y,v,s,missing)) in enumerate(scenes.items()):
        keep=(y>=0)&(v if hard else True)
        pieces.append((y[keep],s[:,:,keep],np.full(keep.sum(),i),missing[keep]))
    return tuple(np.concatenate(u,axis=-1) for u in zip(*pieces))

def metrics(y,s,threshold):
    p=y==1;n=y==0;pred=s>=threshold
    both=p.any() and n.any()
    return dict(AP=average_precision_score(y,s) if both else None,
                AUROC=roc_auc_score(y,s) if both else None,
                threshold=threshold,TP=int(sum(pred&p)),FP=int(sum(pred&n)),
                recall=pred[p].mean() if p.any() else None,
                FPR=pred[n].mean() if n.any() else None)
def report(name,scenes,thresholds,hard=True,per_seed=False):
    y,s,cl,missing=cells(scenes,hard)
    result=[]
    for j in range(5) if per_seed else [-1]:
        for a in range(4):
            score=s[a,j] if per_seed else s[a].mean(0)
            m=metrics(y,score,thresholds[a,j] if per_seed else thresholds[a])
            result.append(dict(group=name,arm=arms[a],seed=seeds[j] if per_seed else 'mean',
                               images=len(scenes),pos_images=len(set(cl[y==1])),pos=int(sum(y)),neg=int(sum(y==0)),
                               missing=int(sum(missing)),**m))
    return result

def boot_ap(y,score,cl,counts):
    # At a tied score use end-of-block precision for every positive in that block.
    idx=np.argsort(-score,kind='stable');sv=score[idx];g=cl[idx];p=np.where(y[idx]==1)[0]
    ends=np.searchsorted(-sv,-sv[p],side='right')-1
    last=np.searchsorted(p,ends,side='right')-1
    ans=[]
    for batch in np.array_split(counts,1+len(counts)//64):
        total=np.cumsum(batch[:,g],axis=1,dtype=np.int32)[:,ends]
        add=batch[:,g[p]]
        true=np.cumsum(add,axis=1,dtype=np.int32)[:,last]
        value=(add*true/np.maximum(total,1)).sum(1)
        ans.extend(np.divide(value,add.sum(1),out=np.full(len(value),np.nan),where=add.sum(1)>0))
    return np.array(ans)

def bootstrap(d,rng):
    y,s,g,_=cells(d)
    n=len(d)
    counts=np.vstack([np.ones(n,dtype=int),rng.multinomial(n,[1/n]*n,size=2000)])
    scores=s.mean(1)
    draws=np.array([boot_ap(y,val,g,counts) for val in scores])
    np.testing.assert_allclose(draws[:,0],[average_precision_score(y,v) for v in scores],atol=1e-12)
    for i in [1,100,500,1001]:
        if np.isfinite(draws[0,i]):
            np.testing.assert_allclose(draws[0,i],average_precision_score(y,scores[0],sample_weight=counts[i,g]),atol=1e-11)
    return draws

if __name__=='__main__':
    data={k:load(k) for k in ['holdout','area2','area3','new2','new3']}
    h,t,_,_=cells(data['holdout'])
    limits=np.quantile(t[:,:,h==0].mean(1),.95,axis=-1)
    seedlimits=np.quantile(t[:,:,h==0],.95,axis=-1)
    main=data['new2']|data['new3'];old=data['area2']|data['area3']
    a=json.loads((root/'ids_audit.json').read_text())['new_vs_old_target_footprints']
    unique={r['new']:main[r['new']] for k in a for r in a[k]['details'] if r['overlap_count']==0}
    assert len(unique)==48
    groups={**data,'primary_pooled':main,'history':old,'history_minus3':{k:v for k,v in old.items() if k not in ['area2_2679','area2_2671','area3_2686']},
            'nonoverlap':unique,**{'nonoverlap_'+k:{s:v for s,v in unique.items() if s.startswith(k)} for k in ['area2','area3']}}
    table=[];byseed=[];per=[]
    for k,d in groups.items():
        rows=report(k,d,limits)
        table+=rows
        byseed+=report(k,d,seedlimits,per_seed=True)
        if k in data:
            for sid,v in d.items():
                per.extend([dict(split=k,**r) for r in report(sid,{sid:v},limits)])
        if k in ['primary_pooled','history','new2','new3']:
            table+=report(k+'_all_vis',d,limits,hard=False)
        print(k,len(d),rows[0]['pos'],rows[0]['neg'],rows[0]['pos_images'],[round(r['AP'],5) if r['AP']!=None else '-' for r in rows],flush=True)
    save('metrics',table);save('seeds',byseed);save('per_image',per)
    rng=np.random.default_rng(20261214)
    ar2=bootstrap(data['new2'],rng);ar3=bootstrap(data['new3'],rng)
    avg=(ar2+ar3)/2
    np.savez(output/'paired_bootstrap.npz',area2=ar2,area3=ar3,mean=avg)
    fp=[r['FPR'] for r in table if r['group']=='primary_pooled']
    out=[]
    for i in range(3):
        diff=avg[3]-avg[i]
        lo,hi=np.nanquantile(diff[1:],[.025,.975])
        direction=ar2[3,0]>ar2[i,0] and ar3[3,0]>ar3[i,0]
        accept=bool(direction and lo>0 and fp[3]-fp[i]<=.01)
        out.append(dict(contrast='D-'+arms[i],AP_D=avg[3,0],AP_control=avg[i,0],delta=diff[0],
                        lower95=lo,upper95=hi,valid=int(np.isfinite(diff[1:]).sum()),
                        both_higher=bool(direction),FPR_delta=fp[3]-fp[i],passes=accept))
    save('primary',out)
    print('passes all',all(x['passes'] for x in out),flush=True)
