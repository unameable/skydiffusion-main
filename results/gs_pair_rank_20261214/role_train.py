"""Counterexample supervision. Both members can be the preferred height."""
from role_run import role,file_for
from common import *
from learn import norm,previous,torch,F
def dataset():
    files=sorted((role/'train').glob('*.npz'))
    assert len(files)==48
    xs=[];ys=[];choice=[]
    for p in files:
        with np.load(p) as data:
            assert len(np.unique(data['seed']))==len(data['idx'])
            assert np.array_equal(data['better'],data['exact_delta']>0)
            xs.append(data['base']);ys.append(data['fake']);choice.append(data['better'])
    return np.concatenate(xs),np.concatenate(ys,axis=1),np.concatenate(choice)

def fit(a,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed);pairs=np.random.default_rng(4801+seed)
    net=previous.model()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    labels=torch.tensor([1.]*64+[0.]*64)
    history=[]
    policy={'Q':2,'U':0,'N':1,'L':2}[a]
    for step in range(300):
        p=rng.integers(len(pos),size=128);n=rng.integers(len(neg),size=128)
        rng.integers(2347,size=64) # match random number stream of the frozen baseline
        indices=np.r_[pairs.choice(stay,32),pairs.choice(stay if a=='Q' else move,32)]
        swap=torch.as_tensor(pairs.random(64)<.5)
        left=torch.where(swap[:,None],candidate[policy,indices],base[indices])
        right=torch.where(swap[:,None],base[indices],candidate[policy,indices])
        prefer_left=swap==torch.as_tensor(prefer_moved[indices])
        sample=torch.cat([pos[p[:64]],neg[n[:64]],left,right])
        logits=net(sample).flatten()
        nat=F.binary_cross_entropy_with_logits(logits[:128],labels)
        gap=logits[128:192]-logits[192:]
        aux=F.softplus(torch.where(prefer_left,gap,-gap)).mean()
        loss=.5*(nat+aux)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        history.append([float(nat.detach()),float(aux.detach())])
    assert np.isfinite(history).all()
    torch.save(dict(state=net.state_dict(),mu=mu,sigma=sigma,arm=a,seed=seed),file_for(a,seed))
    print(a,seed,'terminal losses',np.mean(history[-20:],axis=0).round(5),flush=True)
    return history
if __name__=='__main__':
    (role/'models').mkdir(exist_ok=True)
    X,y,_,_=previous.read_train()
    mu=X.mean(0,dtype=np.float64).astype(np.float32)
    sigma=np.maximum(X.std(0,dtype=np.float64).astype(np.float32),.001)
    pos=norm(X[y==1],mu,sigma);neg=norm(X[y==0],mu,sigma)
    orig,after,prefer_moved=dataset()
    base=norm(orig,mu,sigma);candidate=norm(after,mu,sigma)
    move=np.flatnonzero(prefer_moved);stay=np.flatnonzero(~prefer_moved)
    print(len(pos),len(neg),len(move),len(stay))
    assert len(move)==704 and len(stay)==2440
    history=np.array([[fit(a,seed) for seed in seeds] for a in 'QUNL'])
    np.save(role/'loss.npy',history)
