"""Two small shared networks. The model file contains their weights and input statistics."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from geometry import HERE, SHIFTS

MODEL = HERE/'trained'/'bidirectional.npz'
SEED = 14


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('std', torch.ones(width))
        self.layers = nn.Sequential(nn.Linear(width,32), nn.ReLU(), nn.Linear(32,16),
                                    nn.ReLU(), nn.Linear(16,1))

    def forward(self, x):
        return self.layers(((x-self.mean)/self.std).clamp(-6,6)).squeeze(-1)

    def stats(self, x):
        self.mean.copy_(x.double().mean(0).float())
        self.std.copy_(x.double().std(0, unbiased=False).float().clamp_min(.001))

    @torch.no_grad()
    def predict(self, x):
        return self(torch.as_tensor(x,dtype=torch.float32)).numpy()


def load_heads(path=MODEL):
    heads = [Head(52),Head(105)]
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['shifts'],SHIFTS)
        for prefix,net in zip(['risk','gain'], heads):
            net.load_state_dict({k: torch.from_numpy(arrays[prefix+'_'+k]) for k in net.state_dict()})
            net.eval()
    return heads


def save_heads(heads):
    params = {prefix+'_'+k: value.numpy() for prefix,net in zip(['risk','gain'],heads)
              for k,value in net.state_dict().items()}
    MODEL.parent.mkdir(exist_ok=True)
    with MODEL.open('xb') as fp:
        np.savez(fp, shifts=SHIFTS, seed=SEED, **params)


def fingerprint(path=MODEL):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def risk_loss(net,x,y,good,bad,swap):
    left, right = torch.where(swap[:,None],good,bad), torch.where(swap[:,None],bad,good)
    logits = net(torch.cat([x,left,right]))
    n=len(x)
    bce = F.binary_cross_entropy_with_logits(logits[:n], y)
    a,b = logits[n:].chunk(2)
    rank = F.softplus(torch.where(swap, a-b, b-a)).mean()
    return .5*(bce+rank)


def gain_loss(net,x,valid,gain):
    # The zero action is fixed at zero. Each Gaussian contributes equally.
    mask = valid[:,1:]
    pred = net(x[:,1:])
    value = F.smooth_l1_loss(pred, gain[:,1:], beta=.1, reduction='none')
    return ((value * mask).sum(1)/mask.sum(1).clamp_min(1)).mean()


def smoke():
    torch.manual_seed(SEED)
    risk, gain = Head(52),Head(105)
    assert [sum(p.numel() for p in h.parameters()) for h in (risk,gain)]==[2241,3937]
    raw=torch.randn(12,52)
    labels=torch.arange(6)%2
    swap=torch.tensor([True,False,True])
    r1=risk_loss(risk,raw[:6],labels.float(),raw[6:9],raw[9:],swap)
    r2=risk_loss(risk,raw[:6],labels.float(),raw[6:9],raw[9:],~swap)
    torch.testing.assert_close(r1,r2)
    x=torch.randn(6,7,105)
    valid=torch.ones(6,7,dtype=torch.bool)
    valid[:,5:]=False
    target=torch.randn(6,7)
    a=gain_loss(gain,x,valid,target)
    target[:,0]=1e5
    target[:,5:]=1e5
    torch.testing.assert_close(a,gain_loss(gain,x,valid,target))
    assert torch.isfinite(r1+a)
    print('PASS head shapes, swap symmetry, invalid and zero actions masked')


if __name__=='__main__':
    smoke()
