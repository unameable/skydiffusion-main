"""Never imported by training or scoring. Labels used here for retrospective evaluation."""
from common import *
from evaluate import boot_ap,metrics
from sklearn.metrics import average_precision_score
from augment import labels as historical_labels

def credit(d):return (d>0).astype(float)+.5*(d==0)
def synthetic():
    parts=[]
    for p in sorted((here/'pairs/holdout').glob('*.npz')):
        with np.load(p) as f,np.load(here/'scores/synthetic'/p.name) as scores:
            ref=f['base'];fake=f['fake'][:,2]
            margin=scores['fake'].astype(float).mean(1)-scores['reference'].astype(float).mean(1)[:,None,:]
            common=f['common3']
            avail0=(ref[:,-3:]>-1.05).sum(-1)
            avail1=(fake[:,:,-3:]>-1.05).sum(-1)
            texture=(avail0==3)&(avail1==3)
            baseline=np.stack([fake[:,:,8]-ref[:,8],avail0-avail1,ref[:,-1]-fake[:,:,-1],np.zeros_like(common)])
            parts.append((np.concatenate([margin,baseline]),common,texture))
    delta,in3,valid3=[np.concatenate(v,axis=-1) for v in zip(*parts)]
    rows=[]
    for i,m in enumerate([*arms,'target_gap','valid_count','max_zncc','BEV_RGB']):
        for split,valid in [('all',np.ones_like(in3)),('common3',in3),('texture3',valid3)]:
            for j,way in enumerate(['up','down','both']):
                mask=valid.copy()
                if j<2: mask[1-j]=False
                d=delta[i][mask]
                rows.append(dict(method=m,subset=split,direction=way,pairs=len(d),wins=int((d>0).sum()),
                                 ties=int((d==0).sum()),accuracy=credit(d).mean()))
    write_csv('synthetic',rows)
    print('synthetic',[(r['method'],round(r['accuracy'],4)) for r in rows if r['direction']=='both' and r['subset']=='all'])

def natural(group,sid):
    with np.load(here/'scores'/group/(sid+'.npz')) as s:
        original=s['original'].astype(float)
        if group=='holdout':
            y,v=historical_labels(group,sid);use=(y>=0)&v
            return y[use],original[:,:,use],None
        lower=s['lower'].astype(float)
    with np.load(here/'cache'/group/(sid+'.npz')) as d,np.load(here/'cache'/group/(sid+'_label.npz')) as l,np.load(here/'features'/group/(sid+'.npz')) as f:
        h=d['h'];gt=l['gt'];err=h-gt[None]
        ok=d['inside']&l['valid']&(gt>=700)&(gt<=850)&(np.ptp(h[:3],0)<=1.5625)&(l['vis']>=2)
        y=np.where(err.min(0)>3.125,1,np.where(np.abs(err).max(0)<=1.5625,0,-1)).ravel()
        use=ok.ravel()&(y>=0)
        assert original.shape==(len(arms),5,4608)
        idx=f['idx'];ids=f['ids'][idx];pix=f['pix'][idx]
        ref=l['full'].ravel()[pix]
        dif=d['centers'][ids,2].astype(float)-ref
        before=np.abs(dif);after=np.abs(dif-3.125)
        good=l['validfull'].ravel()[pix]&(ref>=700)&(ref<=850)&(np.abs(before-after)>1e-6)
        preferred=(before>after)[good]
        margin=(original[:,:,idx]-lower).mean(1)[:,good]
        return y[use],original[:,:,use],(preferred,margin,dif[good])
def candidate_stats(records):
    rows=[]
    for key,parts in records.items():
        y,margin,dif=[np.concatenate(v,axis=-1) for v in zip(*parts)]
        for j,name in enumerate(arms):
            m=margin[j]
            lower=credit(m)[y].mean();stay=credit(-m)[~y].mean()
            rows.append(dict(group=key,method=name,cells=len(y),better_down=int(y.sum()),better_stay=int((~y).sum()),
                             vote_down=int((m>0).sum()),ties=int((m==0).sum()),down_acc=lower,stay_acc=stay,
                             balanced=(lower+stay)*.5,accuracy=credit(np.where(y,m,-m)).mean(),
                             high_down=credit(m[dif>3.125]).mean(),correct_stay=credit(-m[np.abs(dif)<=1.5625]).mean(),
                             AP=average_precision_score(y,m)))
    write_csv('real_choice',rows)
    print('natural preference',[(r['method'],round(r['down_acc'],3),round(r['stay_acc'],3)) for r in rows if r['group']=='both'])
def main():
    synthetic()
    all_records={};aps={};fp={};rows=[];seedrows=[];per=[];pairs={}
    rng=np.random.default_rng(20261214)
    for group in ['holdout',*groups,'both']:
        if group!='both':
            items=sids(group);data=[natural(group,sid) for sid in items]
            all_records[group]=data
        else:data=all_records[groups[0]]+all_records[groups[1]]
        if group!='holdout':pairs[group]=[p[2] for p in data]
        y=np.concatenate([p[0] for p in data]);s=np.concatenate([p[1] for p in data],axis=2)
        cl=np.concatenate([np.full(len(p[0]),j) for j,p in enumerate(data)])
        if group=='holdout':
            cut=np.quantile(s[:,:,y==0].mean(1),.95,axis=-1)
            single=np.quantile(s[:,:,y==0],.95,axis=-1)
        if group in groups:
            counts=np.vstack([np.ones(40,int),rng.multinomial(40,[1/40]*40,size=2000)])
            draws=np.array([boot_ap(y,v,cl,counts) for v in s.mean(1)])
            np.testing.assert_allclose(draws[:,0],[average_precision_score(y,v) for v in s.mean(1)],atol=1e-12)
            aps[group]=draws
        for i,name in enumerate(arms):
            meta=dict(group=group,arm=name,images=len(data),pos_images=len(set(cl[y==1])),pos=int(sum(y)),neg=int(sum(y==0)))
            row=dict(**meta,**metrics(y,s[i].mean(0),cut[i]));rows.append(row)
            if group=='both':fp[name]=row['FPR']
            for j,seed in enumerate(seeds):
                seedrows.append(dict(**meta,seed=seed,**metrics(y,s[i,j],single[i,j])))
            if group!='both':
                for sid,(yy,ss,_) in zip(items,data):
                    per.append(dict(group=group,sid=sid,arm=name,pos=int(sum(yy)),neg=int(sum(yy==0)),
                                    **metrics(yy,ss[i].mean(0),cut[i])))
        print(group,sum(y),sum(y==0),np.round([r['AP'] for r in rows[-len(arms):]],5),flush=True)
    candidate_stats(pairs)
    write_csv('detection',rows);write_csv('detection_by_seed',seedrows);write_csv('detection_per_image',per)
    avg=(aps[groups[0]]+aps[groups[1]])/2
    np.savez(here/'detection_draws.npz',**aps,mean=avg)
    main=[];r=arms.index('R')
    for i,name in enumerate(arms):
        diff=avg[r]-avg[i]
        lo,hi=np.nanquantile(diff[1:],[.025,.975])
        both=all(aps[g][r,0]>aps[g][i,0] for g in groups)
        main.append(dict(method=name,AP=avg[i,0],R_minus_this=diff[0],lo=lo,hi=hi,
                         draws=np.isfinite(diff[1:]).sum(),R_both_better=both,FPR_delta=fp['R']-fp[name],
                         R_beats_AP=bool(both and lo>0)))
    write_csv('primary',main)
    print('primary',np.round(avg[:,0],6))
if __name__=='__main__':main()
