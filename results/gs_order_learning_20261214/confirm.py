"""Same number of changed Gaussians per image. Uses only frozen models."""
import os
os.environ['ORDER_PRECISION']='union'
from blind import blind,t
from rays import features,representatives,np
import trial as tr
from trial import root,output,model,device,torch,Image
import time,json
tr.folder=output/'confirm'
tr.names=['orig','zncc','height','margin','E','A','D']
tr.folder.mkdir(exist_ok=True)
def getheads(arm):
    models=[]
    for seed in t.seeds:
        state=torch.load(output/'models'/f'{arm}_{seed}.pt',map_location='cpu')
        assert state['arm']==arm and state['seed']==seed
        m=t.model();m.load_state_dict(state['state'])
        models.append((m.eval(),state['mu'],state['sigma']))
    return models
def apply(x,heads):
    return np.mean([m(torch.from_numpy(np.clip((x-mu)/sigma,-6,6))).flatten().sigmoid().numpy().astype(float) for m,mu,sigma in heads],axis=0)
def rank_and_select(d):
    ids,pix,w=representatives(d)
    x=features(d,ids,pix)
    x[w==0]=0
    use,ids,gain,lam=tr.choose(d,dict(ids=ids,w=w),None,None,detail=True)
    logits=d['cost'].astype(float).reshape(49,-1)
    prob=np.exp(logits-logits.max(0))
    prob/=prob.sum(0)
    top=np.sort(prob,axis=0)
    rankings=[gain[ids],d['centers'][ids,2],top[-2]-top[-1],apply(blind(x),H['E']),apply(x,H['A']),apply(x,H['D'])]
    pool=np.unique(ids[use])
    k=(len(pool)+4)//5
    masks=np.zeros((7,len(lam)),bool)
    for row,s in enumerate(rankings,1):
        values=np.full(len(lam),-np.inf)
        np.maximum.at(values,ids[use],s[use])
        desc=pool[np.argsort(-values[pool],kind='stable')]
        masks[row,desc[:k]]=True
    assert (masks[1:].sum(1)==k).all() and not masks[0].any()
    return masks,lam,len(pool)
def render(group,sid,example):
    with np.load(root/'cache'/group/(sid+'.npz')) as f:
        d={k:f[k] for k in ['centers','target_c2w','K','c2w','images','inside','h','z','pixel','splat','alpha','rgb','bg','orig','curve','signals','params','scales','weights','cost']}
    masks,lam,count=rank_and_select(d)
    rgb,h,ids=map(np.stack,zip(*[tr.compose(d,m,lam) for m in masks]))
    maxdiff=float(np.abs(d['orig']-rgb[0]).max())
    assert maxdiff<1e-5
    curve,signals=[torch.from_numpy(d[k]).to(device)[None].expand(len(masks),-1,-1,-1) for k in ['curve','signals']]
    fusion=model.fuse_candidate(curve,torch.from_numpy(rgb).to(device),signals)['rgb'].cpu().numpy()
    np.savez_compressed(tr.folder/(sid+'.npz'),height=h,ids=ids,final=fusion,masks=masks)
    if example:
        for j,n in enumerate(tr.names):
            arr=np.rint(np.clip(fusion[j],0,1)*255).astype(np.uint8)
            Image.fromarray(arr.transpose(1,2,0)).save(tr.folder/(sid+'_'+n+'.png'))
    return (fusion,h,ids,masks,maxdiff),count
def report(rows):
    out=[];rng=np.random.default_rng(2468)
    for key in ['extra2','extra3','both']:
        records=[r for r in rows if key=='both' or r['area']==key]
        def col(m,k):return np.array([r[k] for r in records if r['method']==m])
        n=len(records)//7
        draw=np.hstack([rng.integers(j,j+40,size=(2000,40)) for j in range(0,n,40)])
        for method in tr.names:
            row=dict(area=key,method=method,images=n)
            for k in ['candidates','moved','valid','correct','spoiled','high','high_better','better','worse','changed_top']:
                row[k]=int(col(method,k).sum())
            row['spoil_rate']=row['spoiled']/row['correct']
            for k in ['height_mae','psnr']:
                x=col(method,k)
                row[k]=x.mean()
                for tag,delta in [('vs_orig',x-col('orig',k)),('A_minus_this',col('A',k)-x)]:
                    prefix=tag+'_'+k
                    row[prefix]=delta.mean()
                    row['lo_'+prefix],row['hi_'+prefix]=np.quantile(delta[draw].mean(1),[.025,.975])
            out.append(row)
            print(key,method,row['moved'],row['vs_orig_height_mae'],row['vs_orig_psnr'],row['spoiled'],flush=True)
    tr.save('summary',out)
    group={(r['area'],r['method']):r for r in out}
    tests={}
    for m in ['orig','zncc','E']:
        tests['lower_both_vs_'+m]=all(group[k,m]['A_minus_this_height_mae']<0 for k in ['extra2','extra3'])
        tests['upper_CI_negative_vs_'+m]=group['both',m]['hi_A_minus_this_height_mae']<0
    for m in ['zncc','E']:tests['no_more_spoiled_than_'+m]=group['both','A']['spoiled']<=group['both',m]['spoiled']
    tests['psnr']=group['both','A']['vs_orig_psnr']>=-.01
    tests['passes_all']=all(tests.values())
    (tr.folder/'checks.json').write_text(json.dumps({k:bool(v) for k,v in tests.items()},indent=2))
    print(tests,flush=True)
if __name__=='__main__':
    H={arm:getheads(arm) for arm in ['E','A','D']}
    start=time.time();records=[]
    for group in ['extra2','extra3']:
        samples=json.loads((root/(group+'.json')).read_text())['samples']
        for j,s in enumerate(samples):
            sid=s['sample_id']
            prediction,num=render(group,sid,j==0)
            rows=tr.assess(group,sid,prediction)
            records.extend([dict(candidates=num,**row) for row in rows])
            if j%5==4:print(group,j+1,time.time()-start,flush=True)
    assert len(records)==560
    tr.save('per_image',records);report(records)
