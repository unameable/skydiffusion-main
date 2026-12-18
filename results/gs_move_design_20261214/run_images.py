"""Freeze every scene's policy and fused RGB before evaluation accesses any GT."""
import time,json
import numpy as np
import torch
from geometry import HERE, files, scene, render, SHIFTS
from heads import load_heads, fingerprint
from predict import threshold, propose, decide, POLICY
from frozen_bev import fuse

OUT = HERE/'comparison'
METHODS = ('stay','down','seven')

def run():
    torch.set_num_threads(1)
    tau=threshold()
    heads=load_heads()
    start=time.time()
    out=OUT/'predictions'
    out.mkdir(exist_ok=True,parents=True)
    config=dict(model=fingerprint(),policy=fingerprint(POLICY),
                protocol=fingerprint(HERE/'protocol.md'),tau=tau,methods=list(METHODS))
    lock=OUT/'frozen.json'
    if lock.exists():
        assert json.loads(lock.read_bytes())==config
    else:
        lock.write_text(json.dumps(config,indent=2),encoding='utf8')
    for group in ('replica2','replica3'):
        for i,path in enumerate(files(group)):
            target=out/path.name
            d=scene(path)
            trials=propose(d,heads)
            shifts=np.stack([decide(d,trials,m,tau) for m in METHODS])
            rows=[render(d,delta) for delta in shifts]
            np.testing.assert_allclose(rows[0]['rgb'],d['orig'],atol=1e-5,rtol=0.)
            final=np.stack([fuse(d,r['rgb']) for r in rows])
            # Compare against the stored untouched result from the old experiment.
            with np.load(path.parents[2]/'render'/group/path.name) as old:
                idx=old['index'][list(old['methods']).index('fixed')]
                diff=float(np.max(np.abs(final[0]-old['final'][idx])))
                assert diff<1e-5
            np.savez_compressed(target, **trials, methods=METHODS, shifts=SHIFTS,delta=shifts,
                  height=np.stack([r['height'] for r in rows]), dominant=np.stack([r['ids'] for r in rows]),
                  final=final,check=diff)
            if i%5==0 or i==39:
                print(group,i+1,path.stem,len(trials['chosen']),np.count_nonzero(shifts,axis=1),
                      round(time.time()-start,2),flush=True)
    assert config['model']==fingerprint() and config['policy']==fingerprint(POLICY)

if __name__=='__main__':
    run()
