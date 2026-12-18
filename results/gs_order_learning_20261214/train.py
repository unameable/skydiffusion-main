"""Fit four fixed classifiers. Evaluation labels are not loaded here."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from augment import root,labels,np,output
import torch,time,csv,json,hashlib
from torch import nn
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
arms='ABCD';seeds=[14,114,214,314,414]
start=time.time()
assert hashlib.sha256((root/'protocol.md').read_bytes()).hexdigest()=='b87c7f96032075e62c61901dcc894570c910e4cba49f541c93c5430285126e25'
def read_train():
    row=[];truth=[];pos=[];neg=[];missing=0
    for f in sorted((root/'features/train').glob('*.npz')):
        y,v=labels('train',f.stem)
        keep=(y>=0)&v
        with np.load(f) as d:
            row.append(d['x'][keep]);truth.append(y[keep]);missing+=int((d['w'][keep]==0).sum())
        pair=output/'pairs'/f.name
        if pair.exists():
            with np.load(pair) as d:
                neg.append(d['base']);pos.append(d['fake'])
    print('training cells without representative',missing,flush=True)
    return np.concatenate(row),np.concatenate(truth),np.concatenate(neg),np.concatenate(pos,axis=1)

def model():
    return nn.Sequential(nn.Linear(52,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
def build(seed,arm):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    m=model()
    optim=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    loss_fn=nn.BCEWithLogitsLoss()
    ys=torch.tensor(([1.]*64+[0.]*64)*2)
    loss_record=[]
    for step in range(300):
        p=rng.integers(len(pos),size=128)
        n=rng.integers(len(neg),size=128)
        pair=rng.integers(len(real),size=64)
        x1,x0=(pos[p[64:]],neg[n[64:]]) if arm==0 else (fake[arm-1,pair],real[pair])
        bx=torch.cat([pos[p[:64]],neg[n[:64]],x1,x0])
        optim.zero_grad(set_to_none=True)
        loss=loss_fn(m(bx).flatten(),ys)
        loss.backward()
        optim.step()
        loss_record.append(float(loss.detach()))
    assert np.isfinite(loss_record).all()
    m.eval()
    paths=output/'models'
    torch.save(dict(state=m.state_dict(),mu=mu,sigma=sigma,arm=arms[arm],seed=seed),paths/f'{arms[arm]}_{seed}.pt')
    print(arms[arm],seed,'BCE first/last 20',round(np.mean(loss_record[:20]),5),round(np.mean(loss_record[-20:]),5),flush=True)
    with (paths/f'{arms[arm]}_{seed}.json').open('w') as f:json.dump(loss_record,f)
    return m

if __name__=='__main__':
    (output/'models').mkdir(exist_ok=True)
    X,y,r,pert=read_train()
    mu=X.mean(0,dtype=np.float64).astype(np.float32)
    sigma=np.maximum(X.std(0,dtype=np.float64).astype(np.float32),.001)
    standardize=lambda x:torch.from_numpy(np.clip((x-mu)/sigma,-6,6))
    pos=standardize(X[y==1]);neg=standardize(X[y==0]);real=standardize(r);fake=standardize(pert)
    print('positive negative pair',len(pos),len(neg),len(real),flush=True)
    assert len(pos)==179 and len(neg)==15948
    models=[[build(seed,arm) for seed in seeds] for arm in range(4)]
    with torch.no_grad():
        for group,count in zip(['holdout','area2','area3','new2','new3'],[16,20,20,40,40]):
            folder=output/'scores'/group;folder.mkdir(exist_ok=True,parents=True)
            files=sorted((root/'features'/group).glob('*.npz'))
            assert len(files)==count
            for p in files:
                with np.load(p) as data:cells=standardize(data['x'])
                scores=torch.stack([torch.stack([clf(cells).flatten().sigmoid() for clf in ms]) for ms in models]).numpy()
                assert np.isfinite(scores).all()
                np.save(folder/(p.stem+'.npy'),scores)
            print('all cells scored',group,count,round(time.time()-start,2),flush=True)
