"""Select the predicted-gain cutoff on 16 reserved calibration tiles only."""
import json
import numpy as np
import torch
from geometry import files,scene
from heads import load_heads,fingerprint
from labels import truth,local_mae
from predict import propose,decide,render,SHIFTS,POLICY

def calibrate():
    torch.set_num_threads(1)
    bank=load_heads()
    thresholds=[0.,.01,.025,.05,.1,.2,.4]
    changed=np.zeros(len(thresholds),int)
    results=[]
    for path in files('holdout'):
        d=scene(path)
        trials=propose(d,bank)
        ids=trials['ids'][trials['chosen']]
        vectors=[decide(d,trials,'seven',t) for t in thresholds]
        before=render(d,np.zeros(len(d['z'])))
        gt,ok=truth(path)
        ok &= before['ids'].ravel()>=0
        e0=abs(before['height'].ravel()[ok]-gt[ok]).mean()
        E,count=local_mae(d,ids,gt,ok)
        errors=[]
        for i,delta in enumerate(vectors):
            # No shared target hits, so total change is additive. Cross-check extremes.
            act=(delta[ids,None]==SHIFTS).argmax(1)
            gain=np.sum(count*(E[:,0]-E[np.arange(len(ids)),act]))/ok.sum()
            if i in (0,len(thresholds)-1):
                after=render(d,delta)
                np.testing.assert_allclose(abs(after['height'].ravel()[ok]-gt[ok]).mean(),
                                           e0-gain,atol=1e-8,rtol=0)
            changed[i]+=np.count_nonzero(delta)
            errors.append(float(e0-gain))
        results.append(dict(scene=path.stem,stay=float(e0),mae=errors))
    mean=np.mean([r['mae'] for r in results],axis=0)
    info=dict(sha256=fingerprint(),tau=thresholds[np.argmin(mean)],grid=thresholds,
              mean=mean.tolist(),stay=float(np.mean([r['stay'] for r in results])),
              moved=changed.tolist())
    print(info)
    with POLICY.open('x',encoding='utf-8') as f:
        json.dump(dict(**info,scenes=results),f,indent=2)

if __name__=='__main__':
    calibrate()
