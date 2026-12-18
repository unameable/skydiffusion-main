"""Unchanged first-pass networks, scene geometry and policy."""
import os, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'gs_move_design_20261214'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name,'1')
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
sys.path.insert(1,str(BASE))
import numpy as np
import torch
import json,csv
from geometry import files,scene,SHIFTS,accept,select,render
from heads import load_heads,MODEL,fingerprint,Head
from move_features import extract
from predict import decide,threshold,POLICY
torch.set_num_threads(1)
def write_csv(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def score(d,heads):
    ids,pix=select(d)
    raw,_=extract(d,ids,pix,SHIFTS[:1])
    logits=heads[0].predict(raw[:,0])
    take=np.argsort(-logits,kind='stable')[:(len(ids)+4)//5]
    _,valid,x=extract(d,ids[take],pix[take],SHIFTS,paired=True)
    pred=heads[1].predict(x)
    pred[:,0]=0.
    return dict(ids=ids,pixels=pix,chosen=take,risk=1./(1+np.exp(-np.clip(logits,-60,60))),
                scores=pred,valid=valid),x
