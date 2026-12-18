"""Training-only ablation, same 105-32-16-1 architecture, physical-frequency weighted loss."""
from common import *
from heads import SEED
from fit import gain_data
from torch.nn import functional as F
ALT=HERE/'frequency_gain.npz'

def train():
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    _=Head(52)
    net=Head(105)
    x,valid,y,best=gain_data()
    net.stats(x[:,1:][valid[:,1:]])
    groups=[np.flatnonzero(best==s) for s in (0,1,-1)]
    fractions=np.array(list(map(len,groups)))/len(x)
    with np.load(BASE/'risk_train/risk.npz') as f:
        sign,action=f['sign'],f['action']
    # Advance the same random draw stream as the original risk head.
    rng=np.random.default_rng(SEED)
    for _ in range(400):
        for k in [0,1,-1]: rng.integers(int((sign==k).sum()),size=64 if not k else 32)
        for k in [0,1,-1]: rng.integers(int((action==k).sum()),size=32 if not k else 16)
        rng.random(64)
    weight=torch.tensor(np.repeat(3*fractions,64),dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1200):
        i=np.concatenate([rng.choice(pool,64) for pool in groups])
        e=F.smooth_l1_loss(net(x[i,1:]),y[i,1:],beta=.1,reduction='none')
        v=valid[i,1:]
        loss=((e*v).sum(1)*weight/v.sum(1)).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with ALT.open('xb') as f:
        np.savez(f,**{k:v.numpy() for k,v in net.state_dict().items()})
    print('class weights stay,up,down',3*fractions,'parameters',sum(p.numel() for p in net.parameters()))
    np.testing.assert_array_equal(net.predict(x[:12]),load_gain().predict(x[:12]))

def load_gain():
    model=Head(105)
    with np.load(ALT) as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return model.eval()

def calibrate_check():
    net=load_gain()
    up=[];down=[]
    for path in files('holdout'):
        with np.load(HERE/'calibration'/path.name) as a:
            pred=net.predict(a['x']);pred[:,0]=0.
            ids=a['ids'][a['chosen']]
            delta=accept(scene(path),ids,pred,a['valid'],threshold())[ids]
            act=(delta[:,None]==SHIFTS).argmax(1)
            for j in np.flatnonzero(delta):
                (up if delta[j]>0 else down).append([float(pred[j,act[j]]),float(a['gain'][j,act[j]])])
    for k,data in [('up',up),('down',down)]:
        arr=np.array(data).reshape(-1,2)
        print(k,len(arr),(arr[:,1]>0).sum(),arr.mean(0) if len(arr) else '-')

if __name__=='__main__':
    if not ALT.exists():train()
    calibrate_check()
