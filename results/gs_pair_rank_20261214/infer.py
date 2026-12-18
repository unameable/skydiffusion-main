"""Score without ground truth. Select and render a matched budget of actual changes."""
from common import *
from learn import load_heads,score
from trial import model,torch,device,compose
from PIL import Image
import time

def score_synthetic(bank):
    scores=here/'scores/synthetic';scores.mkdir(parents=True,exist_ok=True)
    for p in sorted((here/'pairs/holdout').glob('*.npz')):
        with np.load(p) as d:
            reference=score(d['base'],bank)
            fake=score(d['fake'][:,2],bank)
            np.savez(scores/p.name,reference=reference,fake=fake)
def natural(group,bank):
    scores=here/'scores'/group;scores.mkdir(exist_ok=True,parents=True)
    for sid in sids(group):
        with np.load(here/'features'/group/(sid+'.npz')) as f:
            original=score(f['x'],bank)
            lower=score(f['y'],bank)
            np.savez(scores/(sid+'.npz'),original=original,lower=lower)

def policies(data,s):
    idx=data['idx'];ids=data['ids'][idx];pool=np.unique(ids)
    budget=(len(pool)+4)//5
    orig=s['original'].astype(float).mean(1)[:,idx]
    lower=s['lower'].astype(float).mean(1)
    methods=['fixed','ZNCC']+['risk_'+a for a in arms]+['pair_'+a for a in arms]
    ranks=[data['gain'][ids],*orig,*(orig-lower)]
    masks=np.zeros((len(methods),len(data['lam'])),bool)
    for i,value in enumerate(ranks,1):
        assert np.isfinite(value).all()
        scores=np.full(len(data['lam']),-np.inf)
        np.maximum.at(scores,ids,value)
        chosen=pool[np.argsort(-scores[pool],kind='stable')[:budget]]
        masks[i,chosen]=True
    assert (masks[1:].sum(1)==budget).all() and not masks[0].any()
    return methods,masks,len(pool)

def render(group,sid,sample):
    with np.load(here/'features'/group/(sid+'.npz')) as f,np.load(here/'scores'/group/(sid+'.npz')) as s:
        methods,masks,count=policies(f,s);lam=f['lam']
    with np.load(here/'cache'/group/(sid+'.npz')) as f:
        d={k:f[k] for k in ['z','centers','pixel','splat','alpha','rgb','bg','orig','curve','signals']}
    # Identical masks re-use the same output.
    unique,index=np.unique(masks,axis=0,return_inverse=True)
    rgb,height,ids=map(np.stack,zip(*[compose(d,m,lam) for m in unique]))
    peak=np.abs(d['orig']-rgb[index[0]]).max()
    assert peak<1e-5
    curve,signals=[torch.from_numpy(d[k]).to(device)[None].expand(len(unique),-1,-1,-1) for k in ['curve','signals']]
    final=model.fuse_candidate(curve,torch.from_numpy(rgb).to(device),signals)['rgb'].cpu().numpy()
    assert np.isfinite(final).all() and (ids.max()<len(lam))
    folder=here/'render'/group;folder.mkdir(parents=True,exist_ok=True)
    # One set of arrays per distinct choice in this scene; index recovers method order.
    np.savez_compressed(folder/(sid+'.npz'),methods=methods,index=index,height=height,
                        ids=ids.astype(np.int32),final=final,masks=unique,count=count,peak=peak)
    if sample:
        for j,name in enumerate(methods):
            pixels=(np.rint(final[index[j]].clip(0,1)*255).astype('uint8')).transpose(1,2,0)
            Image.fromarray(pixels).save(folder/(sid+'_'+name+'.png'))

if __name__=='__main__':
    start=time.time()
    bank=load_heads();score_synthetic(bank)
    for group in groups:
        natural(group,bank)
        print('scored',group,round(time.time()-start,1),flush=True)
    for group in groups:
        for i,sid in enumerate(sids(group)):
            render(group,sid,i==0)
            if i%5==4: print(group,i+1,round(time.time()-start,1),flush=True)
