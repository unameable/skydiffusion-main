"""Recompute the three policies from saved logits, replay all decisions, audit per-pixel metrics."""
from pathlib import Path
import hashlib,csv,json
import numpy as np
from PIL import Image
from fit import audit_ids
from geometry import HERE,SHIFTS,files
from heads import MODEL,load_heads,fingerprint
from predict import threshold
from run_images import METHODS,OUT

def replay(d,a,method):
    v=np.zeros(len(d['centers']))
    if method=='stay':
        return v
    ids=a['ids'][a['chosen']]
    scores,mask=a['scores'],a['valid']
    proposals=[]
    for j,i in enumerate(ids):
        if method=='down':
            if mask[j,3]:
                proposals.append((j,i,3))
            continue
        choices=[k for k in range(1,7) if mask[j,k] and scores[j,k]>TAU]
        if not choices:
            continue
        k=min(choices,key=lambda q:(-scores[j,q],abs(SHIFTS[q])))
        if any(SHIFTS[l]==-SHIFTS[k] and scores[j,l]==scores[j,k] for l in choices):
            continue
        proposals.append((-float(scores[j,k]),i,k))
    busy=set()
    g,p=d['splat'],d['pixel']
    for _,i,k in sorted(proposals,key=lambda t:t[0]):
        hits=set(p[g==i])
        if hits and not (busy & hits):
            v[i]=SHIFTS[k]
            busy.update(hits)
    return v

def run():
    audit_ids()
    model=json.loads((MODEL.parent/'fit.json').read_bytes())
    assert model['sha256']==fingerprint()
    assert model['protocol_sha256']==fingerprint(HERE/'protocol.md')
    load_heads()
    with (OUT/'per_image.csv').open(encoding='utf-8') as f:
        tab={(x['sid'],x['method']):x for x in csv.DictReader(f)}
    count=0
    for group in ('replica2','replica3'):
        for path in files(group):
            with np.load(path) as src:
                d={k:src[k] for k in ('pixel','splat','centers')}
            with np.load(OUT/'predictions'/path.name) as pred:
                a={k:pred[k] for k in pred.files}
            with np.load(path.with_name(path.stem+'_label.npz')) as lab:
                gt,tar=lab['full'].astype(float),lab['tar'].astype(float)
                ok=lab['validfull'] & (gt>=700) & (gt<=850) & (a['dominant'][0]>=0)
            e=np.abs(a['height'][:,ok]-gt[ok])
            for j,m in enumerate(METHODS):
                r=tab[path.stem,m]
                v=replay(d,a,m)
                np.testing.assert_array_equal(v,a['delta'][j])
                assert int(r['moved'])==np.count_nonzero(v)
                assert int(r['spoiled'])==int(((e[0]<=1.5625)&(e[j]>1.5625)).sum())
                assert int(r['better'])==int((e[j]<e[0]-1e-6).sum())
                assert int(r['worse'])==int((e[j]>e[0]+1e-6).sum())
                np.testing.assert_allclose(float(r['mae']),e[j].mean(),rtol=0,atol=1e-10)
                psnr=-10*np.log10(np.mean((a['final'][j]-tar)**2))
                np.testing.assert_allclose(float(r['psnr']),psnr,rtol=0,atol=1e-10)
                png=OUT/'cases'/(path.stem+'_'+m+'.png')
                if png.exists():
                    np.testing.assert_array_equal(np.array(Image.open(png)),np.round(
                        a['final'][j].clip(0,1)*255).astype(np.uint8).transpose(1,2,0))
                count+=1
    assert count==len(tab)==240
    with np.load(HERE/'example/gaussians.npz') as live,np.load(OUT/'predictions/area2_1898.npz') as old:
        np.testing.assert_array_equal(live['delta'],old['delta'][2])
        delta=np.abs(live['final']-old['final'][2])
        print('fresh vs cache max, mean',float(delta.max()),float(delta.mean()))
    print('PASS',count,'independent decision checks, image metrics and all case PNGs')

if __name__=='__main__':
    TAU=threshold()
    run()
