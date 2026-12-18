"""Train only two MLPs. Refuse to overwrite any previous checkpoint."""
import json, csv
import numpy as np
import torch
from geometry import HERE, OLD, SHIFTS, files
from heads import Head, SEED, MODEL, save_heads, load_heads, gain_loss, risk_loss, fingerprint, smoke


def audit_ids():
    pools = {}
    for group in ['train','holdout','replica2','replica3']:
        names = files(group)
        if group in ('train','holdout'):
            items = json.loads((OLD/(group+'_ids.json')).read_bytes())
        else:
            items = json.loads((names[0].parents[2]/(group+'.json')).read_bytes())['samples']
        assert sorted(x['sample_id'] for x in items) == [p.stem for p in names]
        frames = {(x['area'],r['id']) for x in items for r in [x['target'],*x['sources']]}
        for other in pools:
            if frames & pools[other]:
                raise RuntimeError('Reused frames: '+str((other,group,frames & pools[other])))
        pools[group]=frames
    print('No training/holdout/evaluation frame overlap', {k:len(v) for k,v in pools.items()})


def gain_data():
    rows=[]
    for path in files('train'):
        with np.load(HERE/'gain_train'/path.name) as f:
            rows.append(tuple(f[k] for k in ('x','valid','gain','best')))
    x,valid,gain,best = [np.concatenate(seq) for seq in zip(*rows)]
    assert x.shape == (15749,7,105) and valid[:,1:].any(1).all()
    assert np.isfinite(x).all() and np.isfinite(gain).all()
    assert np.all(gain[:,0]==0) and np.all(valid[:,0])
    assert np.array_equal(best, np.where(valid,gain,-np.inf).argmax(1))
    return torch.from_numpy(x),torch.from_numpy(valid),torch.from_numpy(gain),np.sign(SHIFTS[best])


def run():
    from risk_data import load_risk_train
    if MODEL.exists():
        raise FileExistsError(MODEL)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    smoke()
    audit_ids()
    x,valid,gain,act = gain_data()
    data = load_risk_train()
    raw,y,good,bad = [torch.as_tensor(data[k],dtype=torch.float32) for k in ('x','y','good','bad')]
    y=y.flatten()
    signs = np.asarray(data['sign']).ravel()
    action = np.asarray(data['action']).ravel()
    assert raw.shape==(len(y),52) and good.shape==bad.shape==(len(action),52)
    assert np.array_equal(signs!=0,y.numpy()==1)
    assert all(torch.isfinite(t).all() for t in (raw,good,bad,y))
    def classes(vec):
        groups=[np.flatnonzero(vec==c) for c in (0,1,-1)]
        assert all(len(q) for q in groups)
        return groups
    real,pairs,acts = classes(signs),classes(action),classes(act)
    seed=SEED
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    risk,move=Head(52),Head(105)
    risk.stats(raw)
    move.stats(x[:,1:][valid[:,1:]])
    history=[]
    def draw(groups,counts):
        return np.concatenate([rng.choice(pool,n) for pool,n in zip(groups,counts)])
    for net,steps in [(risk,400),(move,1200)]:
        optimizer = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        for step in range(steps):
            if net is risk:
                i=draw(real,[64,32,32])
                j=draw(pairs,[32,16,16])
                swap=torch.from_numpy(rng.random(len(j))<.5)
                value = risk_loss(net,raw[i],y[i],good[j],bad[j],swap)
            else:
                i=draw(acts,[64,64,64])
                value = gain_loss(net,x[i],valid[i],gain[i])
            if not torch.isfinite(value):
                raise RuntimeError('Training loss diverged')
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
            history.append(['risk' if net is risk else 'gain',step+1,float(value.detach())])
        print(history[-1][0],steps,'first 50 vs last 50',*[np.mean([z[-1] for z in seq]) for seq in
              (history[-steps:-steps+50], history[-50:])],flush=True)
    save_heads([risk,move])
    a,b=load_heads()
    np.testing.assert_array_equal(a.predict(raw[:16]),risk.predict(raw[:16]))
    np.testing.assert_array_equal(b.predict(x[:16]),move.predict(x[:16]))
    with (MODEL.parent/'loss.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f)
        wr.writerow(['head','step','loss'])
        wr.writerows(history)
    info = {'seed':seed,'sha256':fingerprint(),'params':[sum(p.numel() for p in m.parameters()) for m in (risk,move)],
            'real_stay_high_low':list(map(len,real)), 'pair_stay_up_down':list(map(len,pairs)),
            'gain_stay_up_down':list(map(len,acts)), 'protocol_sha256':fingerprint(HERE/'protocol.md')}
    (MODEL.parent/'fit.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(info)
if __name__=='__main__':
    run()
