"""Decompose the existing height sweep logit on the same pair of bins per roof cell."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from compare_bev_height import digest
from bev.multiview import candidate_statistics, project_heights
from bev.output_blend_model import OutputBlendModel
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES
from diagnose_guided_height_modes import add_statistics
from evaluate_shared_volume import load_split
from run_area3_final import RUNS
import numpy as np
import torch
from torch.utils.data import default_collate


TERMS = ('height_prior','matching_cost_term','learned_residual')


def reconstruct(guided, inputs):
    sweep = guided.sweep
    z = sweep.height_values
    stats = candidate_statistics(inputs, z, sweep.config['match_stride'])
    heights = z[None,:,None,None].expand_as(stats['count'])
    _, valid, camera_z = project_heights(inputs, heights)
    bins = guided.depth.depth_values
    available = (valid & (camera_z >= bins[0]) & (camera_z <= bins[-1])).any(1)
    def select(learned):
        return sweep.select(stats, learned=learned, single_supported=available, return_logits=True)[3]
    base, unlearned = select(True), select(False)
    prior = (-.5*((heights-sweep.config['plane_z'])/25.).square()).double()
    terms = [prior, unlearned.double()-prior, base.double()-unlearned.double()]
    return (base[0].cpu().numpy(), np.stack([x[0].cpu().numpy() for x in terms]),
            stats['count'][0].cpu().numpy())


def analyze(z, base, terms, count):
    vals = z['values']
    gt = z['gt_height']
    allow = z['eligible']
    hard = (z['band'] & z['gt_valid'] & z['supported'] & allow.any(0)
            & (gt >= vals[0]) & (gt <= vals[-1]) & (np.abs(z['expected']-gt) > vals[1]-vals[0]))
    dy, dx = np.where(hard)
    distance = np.abs(vals[:,None] - gt[dy,dx])
    allowed = allow[:,dy,dx]
    before = z['logits'][:,dy,dx]
    after = z['prob'][:,dy,dx]
    nearest = np.argmin(np.where(allowed,distance,np.inf),axis=0)
    top = np.argmax(np.where(allowed,before,-np.inf),axis=0)
    newtop = np.argmax(np.where(allowed,after,-np.inf),axis=0)
    cells = np.arange(dx.size)
    near = distance <= vals[1]-vals[0]
    total = before[nearest,cells].astype(float)-before[top,cells].astype(float)
    deltas = terms[:,nearest,dy,dx]-terms[:,top,dy,dx]
    candidate_ok = near[nearest,cells]
    neg = deltas.min(axis=0)
    ties = np.sum(np.abs(deltas-neg) <= 1e-6,axis=0) > 1
    nonnegative = neg >= -1e-6
    groups = {}
    for name,mask in [('hard_all',np.ones(dx.size,bool)),
                      ('hard_both_maps_far', ~near[top,cells] & ~near[newtop,cells])]:
        used = mask & candidate_ok
        worst = deltas.argmin(axis=0)
        groups[name] = dict(cells=int(mask.sum()), scored=int(used.sum()),
            no_near_eligible=int((mask & ~candidate_ok).sum()), same_bins=int((used & (nearest==top)).sum()),
            margin_sums={k:float(deltas[j,used].sum()) for j,k in enumerate(TERMS)},
            total_margin_sum=float(total[used].sum()),
            strongest_adverse={**{k:int((used & ~ties & ~nonnegative & (worst==j)).sum())
                                  for j,k in enumerate(TERMS)},'tie':int((used & ties & ~nonnegative).sum()),
                               'no_negative':int((used & nonnegative).sum())},
            comparable_at_both=int((used & (count[nearest,dy,dx]>=2) & (count[top,dy,dx]>=2)).sum()))
    mask_match = np.array_equal(base != -1e4,allow)
    if not mask_match:
        raise ValueError('Reconstructed eligible mask differs from the original')
    max_difference = float(np.max(np.abs(base[allow]-z['logits'][allow])))
    margin_error = float(np.max(np.abs(deltas.sum(axis=0)-total))) if cells.size else 0.
    if max_difference > .001 or margin_error > .002:
        raise ValueError(f'Reconstruction error {max_difference}, margin error {margin_error}')
    return groups, max_difference, margin_error


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes',type=Path,default=RUNS/'guided_height_modes_area2_20261129_130427_381499')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    ds, sha = load_split('area2')
    ref = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf-8'))
    old = json.loads((args.modes/'comparison.json').read_text(encoding='utf-8'))
    ckpt = REFERENCE/ref['fused_checkpoint']
    if sha != old['manifest_sha256'] or digest(ckpt)!=old['weights']['base_sha256']:
        raise ValueError('Frozen protocol changed')
    guided = OutputBlendModel.from_state(torch.load(ckpt,map_location='cpu')).guided.to(args.device)
    rows = []
    for i,rec in enumerate(ds.samples):
        sid = rec['sample_id']
        if sid not in ROOF_LINES:
            continue
        inputs = {k:v.to(args.device) for k,v in default_collate([ds[i]])['inputs'].items()}
        base, terms, count = reconstruct(guided,inputs)
        path = args.modes/(sid+'.npz')
        with np.load(path) as z:
            groups, max_difference, margin_error = analyze(z,base,terms,count)
        rows.append(dict(sample_id=sid,cached_npz_sha256=digest(path),groups=groups,
                         max_base_difference=max_difference,max_margin_error=margin_error))
    summary = add_statistics([r['groups'] for r in rows])
    result = dict(manifest_sha256=sha,weights=old['weights'], modes=str(args.modes.resolve()), device=args.device,
                  protocol='Truth bin is the nearest eligible bin within +/- one height interval, base competitor '
                           'is the factual base MAP. A margin is truth minus competitor in additive logit units. '
                           'Only bins with at least two source projections have a direct multi-view comparison. '
                           'The matching term includes neutral fill or reopening per production policy. '
                           'Base computation uses source-only inputs; target labels only define diagnostics. '
                           'Groups conditioned on factual height error. Strongest adverse is observational.',
                  summary=summary,samples=rows)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
