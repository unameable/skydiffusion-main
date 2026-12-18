"""Remove neighbor-aware rendering features before fitting a matched score head."""
import os
os.environ['ORDER_PRECISION']='union'
import train as t
from train import torch,np
import hashlib
assert hashlib.sha256((t.root/'confirm.md').read_bytes()).hexdigest()=='36d20ec47e4431178a55f81f49512868a12f4d000a3b4bb90befba48a50306b8'
keep=np.zeros(52,bool)
keep[[10,21,23,34,36,47,49,50,51]]=True
def blind(x):return np.where(keep,x,np.float32(0))
if __name__=='__main__':
    x,y,r,_=t.read_train()
    x=blind(x)
    t.mu=x.mean(0,dtype=np.float64).astype(np.float32)
    t.sigma=np.maximum(x.std(0,dtype=np.float64).astype(np.float32),.001)
    normalized=torch.from_numpy(np.clip((x-t.mu)/t.sigma,-6,6))
    t.pos=normalized[y==1];t.neg=normalized[y==0];t.real=r
    t.arms='E'
    for s in t.seeds:t.build(s,0)
