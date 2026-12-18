"""Joint natural binary supervision and a matched auxiliary objective."""
from common import *
import train as previous
import torch,time
import torch.nn.functional as F

def pair_data(split):
    rows=[];base=[];changed=[]
    for p in sorted((here/'pairs'/split).glob('*.npz')):
        with np.load(p) as f:
            refs=f['base'];fake=f['fake'];ids=f['seed'];idx=f['idx']
            assert fake.shape==(2,3,len(ids),52) and refs.shape==(len(ids),52)
            assert len(np.unique(ids))==len(ids) and np.isfinite(fake).all()
            if split=='train':
                with np.load(old/'union/pairs'/p.name) as orig:
                    np.testing.assert_array_equal(orig['seed'],ids)
                    np.testing.assert_allclose(orig['base'],refs,atol=1e-6)
                    np.testing.assert_allclose(orig['fake'][2],fake[0,2],atol=1e-6)
            base.append(refs);changed.append(fake)
            rows.extend([(p.stem,int(i),int(s)) for i,s in zip(idx,ids)])
    return np.concatenate(base),np.concatenate(changed,axis=2),rows

def norm(x,mu,sigma):
    return torch.from_numpy(np.clip((x-mu)/sigma,-6,6))

def fit(arm,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed);order=np.random.default_rng(seed+8712)
    net=previous.model()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    target=torch.tensor([1.]*64+[0.]*64)
    history=[]
    which={'B':0,'C':1,'D':2,'R':2,'S':2,'T':2}[arm]
    # A uses exactly the same natural draws. Paired arms differ only in
    # the perturbation type, the loss, or the matching among references.
    for step in range(300):
        p=rng.integers(len(pos),size=128);n=rng.integers(len(neg),size=128)
        sel=rng.integers(len(base),size=64)
        direction=order.permutation(np.arange(64)%2)
        swap=torch.as_tensor(order.random(64)<.5)
        # A nonzero cyclic shift breaks correspondence without changing the batch.
        offset=int(order.integers(1,64))
        ref=base[sel];bad=fake[direction,which,sel]
        if arm=='S':ref=ref.roll(offset,0)
        left=torch.where(swap[:,None],ref,bad)
        right=torch.where(swap[:,None],bad,ref)
        bx=torch.cat([pos[p[:64]],neg[n[:64]],left,right])
        if arm=='T':bx[:,:10]=0
        logits=net(bx).flatten()
        natural=F.binary_cross_entropy_with_logits(logits[:128],target)
        a,b=logits[128:192],logits[192:]
        if arm=='D':
            aux=F.binary_cross_entropy_with_logits(logits[128:],torch.cat([~swap,swap]).float())
        else:
            aux=F.softplus(torch.where(swap,a-b,b-a)).mean()
        loss=.5*(natural+aux)
        optimizer.zero_grad(set_to_none=True)
        loss.backward();optimizer.step()
        history.append([float(natural.detach()),float(aux.detach())])
    assert np.isfinite(history).all()
    torch.save(dict(state=net.state_dict(),mu=mu,sigma=sigma,arm=arm,seed=seed),model_file(arm,seed))
    print(arm,seed,'natural + auxiliary end',np.mean(history[-20:],0).round(4),flush=True)
    return history

def load_heads():
    bank=[]
    for a in arms:
        models=[]
        for seed in seeds:
            state=torch.load(model_file(a,seed),map_location='cpu')
            assert state['arm']==a and state['seed']==seed
            if bank or models:
                np.testing.assert_array_equal(mu,state['mu'])
                np.testing.assert_array_equal(scale,state['sigma'])
            mu,scale=state['mu'],state['sigma']
            net=previous.model();net.load_state_dict(state['state'])
            models.append(net.eval())
        bank.append(models)
    return bank,mu,scale

@torch.no_grad()
def score(x,heads):
    bank,mu,sigma=heads
    X=norm(x,mu,sigma)
    source_only=X.clone()
    source_only[...,:10]=0
    result=torch.stack([torch.stack([m(source_only if a=='T' else X).squeeze(-1).sigmoid() for m in ms]) for a,ms in zip(arms,bank)]).numpy()
    assert np.isfinite(result).all()
    return result

if __name__=='__main__':
    (here/'models').mkdir(exist_ok=True)
    X,y,_,_=previous.read_train()
    refs,pert,rows=pair_data('train')
    assert len(refs)==2347 and len(set(r[0] for r in rows))==42
    mu=X.mean(0,dtype=np.float64).astype(np.float32)
    sigma=np.maximum(X.std(0,dtype=np.float64).astype(np.float32),.001)
    pos=norm(X[y==1],mu,sigma);neg=norm(X[y==0],mu,sigma)
    base=norm(refs,mu,sigma);fake=norm(pert,mu,sigma)
    print(len(pos),len(neg),base.shape,fake.shape,flush=True)
    assert len(pos)==179 and len(neg)==15948
    hist=np.array([[fit(arm,s) for s in seeds] for arm in arms[1:]])
    np.save(here/'loss.npy',hist)
    bank=load_heads()
    for sid in sids('holdout'):
        with np.load(old/'features/holdout'/(sid+'.npz')) as f: sc=score(f['x'],bank)
        np.testing.assert_allclose(sc[0],np.load(old/'union/scores/holdout'/(sid+'.npy'))[0],atol=1e-7)
        folder=here/'scores/holdout';folder.mkdir(parents=True,exist_ok=True)
        np.savez(folder/(sid+'.npz'),original=sc)
    print('All 16 calibration scenes scored. Frozen A matches archive.',flush=True)
