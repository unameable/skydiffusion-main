"""Run from the isolated experiment folder. The prior run is imported read-only."""
import os,sys,hashlib,csv,json
from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parent/'gs_order_learning_20261214'
sys.path.insert(0,str(old))
os.environ.update(ORDER_PRECISION='union',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL')
import numpy as np
arms='ABCDRST'
seeds=[14,114,214,314,414]
groups=['rank2','rank3']
assert hashlib.sha256((here/'protocol.md').read_bytes()).hexdigest()=='3fb165e32c3a63692d9f39015e0e8776b04f90f55c45eef4a7d60d2a08b2a5e8'
def write_csv(name,rows):
    with (here/(name+'.csv')).open('w',encoding='utf-8',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=rows[0].keys())
        wr.writeheader();wr.writerows(rows)
def read_rows(name):
    with (here/(name+'.csv')).open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def sids(group):
    manifest=(here/(group+'.json')) if group in groups else (old/(group+'_ids.json'))
    items=json.loads(manifest.read_text(encoding='utf8'))
    if group in groups:items=items['samples']
    return [item['sample_id'] for item in items]
def model_file(a,seed):
    return (old/'union' if a=='A' else here)/'models'/f'{a}_{seed}.pt'
def bootstrap_images(n=40,seed=20261214):
    rng=np.random.default_rng(seed)
    return np.hstack([rng.integers(j,j+n,size=(2000,n)) for j in [0,n]])
def uncertainty(x,draw):
    lo,hi=np.quantile(x[draw].mean(1),[.025,.975])
    return dict(mean=float(x.mean()),lo=float(lo),hi=float(hi))
