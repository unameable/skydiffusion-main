"""Image-only path. Does not import labels, training scripts or test metrics."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from geometry import HERE, SHIFTS, D, select, scene, render, accept
from move_features import extract
from heads import load_heads, MODEL, fingerprint

POLICY = MODEL.parent/'policy.json'


def propose(d, heads):
    ids,pixels = select(d)
    risk, gain = heads
    prior,_ = extract(d,ids,pixels,SHIFTS[:1])
    logits = risk.predict(prior[:,0])
    if not np.isfinite(logits).all():
        raise ValueError('Invalid risk')
    chosen = np.argsort(-logits,kind='stable')[:(len(ids)+4)//5]
    raw,valid,x = extract(d,ids[chosen],pixels[chosen],SHIFTS,paired=True)
    np.testing.assert_allclose(raw[:,0],prior[chosen,0],atol=1e-6)
    scores = gain.predict(x)
    if not np.isfinite(scores).all():
        raise ValueError('Invalid gain')
    scores[:,0] = 0.
    return dict(ids=ids,pixels=pixels,risk=1./(1+np.exp(-np.clip(logits,-60,60))),
                chosen=chosen,valid=valid,scores=scores)


def decide(d, trials, method, tau):
    ids = trials['ids'][trials['chosen']]
    if method=='stay':
        return np.zeros(len(d['z']))
    if method=='down':
        scores = np.zeros_like(trials['scores'])
        scores[:,3] = np.arange(len(ids),0,-1)
        return accept(d,ids,scores,trials['valid'])
    if method=='seven':
        return accept(d,ids,trials['scores'],trials['valid'],tau)
    raise ValueError(method)


def overlay(d,trials,delta):
    # Only the strongest pixel used for each unique representative is marked.
    risk = np.full(d['bg'].shape[-2:], np.nan, dtype=np.float32)
    risk.ravel()[trials['pixels']] = trials['risk']
    return risk


def threshold():
    config=json.loads(POLICY.read_bytes())
    if config['sha256']!=fingerprint():
        raise RuntimeError('Calibration and weights do not match')
    return config['tau']


def png(path,rgb):
    data = (np.clip(rgb,0,1)*255).round().astype('uint8').transpose(1,2,0)
    Image.fromarray(data).save(path)


def infer(d, out):
    from frozen_bev import fuse
    trials = propose(d,load_heads())
    delta = decide(d,trials,'seven',threshold())
    start = render(d,np.zeros_like(delta))
    after = render(d,delta)
    initial = fuse(d,start['rgb'])
    final = fuse(d,after['rgb'])
    out.mkdir(parents=True,exist_ok=False)
    png(out/'original.png',initial)
    png(out/'corrected.png',final)
    np.savez_compressed(out/'gaussians.npz', **trials, shifts=SHIFTS, delta=delta,
                        original_height=start['height'], height=after['height'],
                        risk_map=overlay(d,trials,delta), original=initial, final=final,
                        original_centers=d['centers'], centers=after['centers'], scales=after['scales'],
                        z=after['z'],dominant=after['ids'])
    print(out, 'checked',len(trials['chosen']),'moved',np.count_nonzero(delta))
    return delta, after, final


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--scene',type=Path,help='precomputed unlabeled scene NPZ')
    g.add_argument('--inputs',type=Path,help='NPZ: images, K, c2w, target_K, target_c2w, target_hw')
    g.add_argument('--index',type=int,help='WHU replica2 sample number, default 0')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.scene:
        d=scene(args.scene)
    else:
        from frozen_bev import export_scene,load_inputs
        if args.inputs:
            with np.load(args.inputs,allow_pickle=False) as f:
                inputs={k:f[k] for k in ['images','K','c2w','target_K','target_c2w','target_hw']}
        else:
            inputs=load_inputs(index=args.index or 0)
        d=export_scene(inputs)
    infer(d,args.out)
