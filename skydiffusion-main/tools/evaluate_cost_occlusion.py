"""Fit a two-feature source occlusion predictor and evaluate the frozen RGB pipeline."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from compare_bev_height import digest, preview, scores, to_image
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from diagnose_guided_roof import RESIDUAL_RUN, rgb_numpy
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from roof_contour_metrics import measure_contours, summarize_profiles
from roof_projection_summary import _paired_contours
from run_area3_final import RUNS
from run_local_reliability import dataset, SHA
from train_guided_voxel_gaussian import camera_inputs
from bev.baseline import pixel_rays, scaled_intrinsics
from bev.dataset import load_frame
from bev.depth_boundary_metrics import depth_boundary_mask
from bev.depth_feature_inference import install_depth_feature_residual
from bev.guided_voxel_gaussian import GuidedVoxelGaussian
from bev.matching_occlusion import CoarseVisibilityGate, prepare_visibility_volume, sample_visibility_features
from bev.output_blend_model import OutputBlendModel
from bev.source_depth_data import sample_native_depth
from bev.visibility_inference import coarse_model_fingerprint, install_visibility_gate
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


GAUSSIAN_RUN = RUNS / 'guided_voxel_gaussian_20261203_231110_498147'
STAGES = {'mean_guided': 'guided_base', 'gaussian_guided': 'guided', 'final': 'rgb'}


def load_model(device):
    base = REFERENCE / 'support_output_blend.pt'
    residual = RESIDUAL_RUN / 'dav2.pt'
    gaussian = GAUSSIAN_RUN / 'gaussian.pt'
    state = torch.load(gaussian, map_location='cpu')
    hashes = dict(base_sha256=digest(base), depth_feature_sha256=digest(residual),
                  gaussian_sha256=digest(gaussian))
    if any(hashes[k] != state[k] for k in ('base_sha256','depth_feature_sha256')):
        raise ValueError('Gaussian checkpoint dependencies changed')
    model = OutputBlendModel.from_state(torch.load(base, map_location='cpu')).to(device)
    install_depth_feature_residual(model.guided, residual, base)
    head = GuidedVoxelGaussian(**state['config'])
    head.load_state_dict(state['model'])
    return model.with_guided_voxel_gaussian(head).to(device).requires_grad_(False).eval(), hashes


@torch.no_grad()
def surface_pairs(net, inputs, ds, rec, tolerance):
    """Six directed source-source comparisons at measured reference surfaces, batch size one."""
    coarse = net.coarse_posteriors(inputs)
    cdf, certainty = prepare_visibility_volume(coarse)
    device = coarse.device
    bins = net.depth_values
    image_hw = inputs['images'].shape[-2:]
    h, w = [v // net.config['feature_stride'] for v in image_hw]
    K = scaled_intrinsics(inputs['K'], image_hw, (h, w))
    poses = inputs['c2w']
    native, depth, valid = [], [], []
    for source in rec['sources'][:3]:
        frame = load_frame(ds.root / rec['area'], source, True)
        z, ok = sample_native_depth(frame['depth'], frame['depth_valid'], (h, w))
        depth.append(torch.as_tensor(z, device=device))
        valid.append(torch.as_tensor(ok, device=device))
        native.append(torch.as_tensor(frame['depth'], device=device))
    depth, valid = torch.stack(depth), torch.stack(valid)
    features, labels, counts = [], [], Counter()
    for ref in range(3):
        xyz = pixel_rays(K[:, ref], h, w) * depth[ref].flatten()
        world = poses[:,ref,:3,:3] @ xyz + poses[:,ref,:3,3,None]
        for src in range(3):
            if ref == src:
                continue
            T = poses[:,src]
            camera = torch.linalg.solve(T[:,:3,:3], world - T[:,:3,3,None])
            q = K[:,src] @ camera
            z = camera[:,2].reshape(1,1,h,w)
            denom = torch.where(z.abs() > 1e-7, z, torch.ones_like(z))
            x, y = [q[:,a].reshape_as(z) / denom for a in (0,1)]
            grid = torch.stack([2*(x+.5)/w-1, 2*(y+.5)/h-1], -1)
            overlap = (z > 1e-7) & (x >= -1e-4) & (x <= w-1+1e-4) & (y >= -1e-4) & (y <= h-1+1e-4)
            feats, known = sample_visibility_features(cdf[:,src], certainty[:,src], bins, grid, z)
            nh, nw = native[src].shape
            # Nearest native EXR centre at the projected image location. Zero depth is invalid.
            ix = ((x+.5)*nw/w).floor().long().clamp(0,nw-1)
            iy = ((y+.5)*nh/h).floor().long().clamp(0,nh-1)
            measured = native[src][iy,ix]
            reference_valid = valid[ref].view(1,1,h,w)
            reference_in = (depth[ref] >= bins[0]) & (depth[ref] <= bins[-1])
            observable = reference_valid & overlap
            supported = observable & reference_in & known
            comparable = supported & (measured > 0)
            delta = z - measured
            visible = comparable & (delta.abs() <= tolerance)
            occluded = comparable & (delta > tolerance)
            use = visible | occluded
            groups = dict(invalid_reference=~reference_valid, no_overlap=reference_valid & ~overlap,
                          outside_model_range=observable & ~supported,
                          invalid_source=supported & (measured <= 0),
                          free_space=comparable & (delta < -tolerance), visible=visible, occluded=occluded)
            counts.update({k:int(v.sum()) for k,v in groups.items()})
            features.append(feats[use].cpu())
            labels.append(occluded[use].cpu())
    if sum(counts.values()) != 6*h*w:
        raise ValueError('Visibility label partition differs from fine grid')
    return torch.cat(features), torch.cat(labels), counts, depth.cpu(), valid.cpu()


def fit_gate(features, labels, device):
    """Fit on the natural class frequency to preserve probabilities used as soft weights."""
    gate = CoarseVisibilityGate().to(device)
    x, y = features.to(device), labels.float().to(device)
    optimizer = torch.optim.LBFGS(gate.parameters(), lr=1, max_iter=80,
                                  tolerance_grad=1e-7, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(gate.occlusion_logits(x), y)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite visibility training loss')
        loss.backward()
        return loss
    optimizer.step(closure)
    return gate.eval()


@torch.no_grad()
def visibility_scores(gate, features, labels, train_prior):
    p = gate.occlusion_logits(features.to(next(gate.parameters()).device)).sigmoid().cpu().numpy()
    y = labels.numpy()
    result = {}
    for name, prob in [('all_visible',np.zeros_like(p)),('train_prevalence',np.full_like(p,train_prior)),
                       ('raw_nearer_mass',features[:,0].numpy()),('calibrated',p)]:
        occluded = prob >= .5
        tp, fp = int(sum(y & occluded)), int(sum(~y & occluded))
        fn, tn = int(sum(y & ~occluded)), int(sum(~y & ~occluded))
        result[name] = dict(tp=tp,fp=fp,tn=tn,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                            recall=tp/(tp+fn) if tp+fn else None, brier=float(np.mean((prob-y)**2)),
                            auroc=float(roc_auc_score(y,prob)), ap=float(average_precision_score(y,prob)))
    return result


@torch.no_grad()
def prediction(model, inputs):
    # Reuse the exact posterior that the deployment model sends into height scoring.
    source_depth = []
    def capture(module, args, result):
        source_depth.append(result['depth'].cpu()[0])
    hook = model.guided.depth.register_forward_hook(capture)
    try:
        pred = model(inputs, return_candidates=True)
    finally:
        hook.remove()
    if len(source_depth) != 1:
        raise ValueError('Expected one depth prediction per render')
    return {s:pred[k].cpu() for s,k in STAGES.items()}, source_depth[0]


def summarize(rows, contours):
    result = dict(images=len(rows))
    for region in ('full','roof'):
        available = [r[region] for r in rows if region in r]
        if available:
            stage_metrics = {}
            for key in STAGES:
                b, g = [[r[name+'_'+key]['psnr'] for r in available] for name in ('base','gate')]
                delta = [u-v for u,v in zip(g,b)]
                stage_metrics[key] = dict(n=len(delta), base=mean(b), gate=mean(g), delta=mean(delta),
                                          wins=sum(d>1e-5 for d in delta),ties=sum(abs(d)<=1e-5 for d in delta))
            result[region] = stage_metrics
    result['depth'] = {}
    for region in ('all','boundary'):
        pixels = sum(r['depth'][region]['pixels'] for r in rows)
        result['depth'][region] = {k:sum(r['depth'][region][k]*r['depth'][region]['pixels']
                                         for r in rows if r['depth'][region]['pixels'])/pixels
                                   if pixels else None for k in ('base','gate')}
        result['depth'][region]['pixels'] = pixels
    if contours:
        result['contours'] = {s:_paired_contours(contours,('base_'+s,'gate_'+s)) for s in STAGES}
        result['contour_coverage'] = {k:summarize_profiles(p for r in contours for p in r['contours'][k]['profiles'])
                                      for k in contours[0]['contours']}
    return result


def evaluate(ds, model, gate, prior, historical, directory, device, tolerance):
    directory.mkdir()
    net = model.guided.depth.original
    rows, contours, features, labels, counts = [], [], [], [], Counter()
    full = torch.ones(1,*ds.image_hw,dtype=torch.bool)
    for i, record in enumerate(ds.samples):
        sid = record['sample_id']
        inputs = camera_inputs(ds,i,device)
        net.visibility_gate = None
        base, base_depth = prediction(model,inputs)
        net.visibility_gate = gate
        gated, gated_depth = prediction(model,inputs)
        feat, lab, tally, truth, valid = surface_pairs(net,inputs,ds,record,tolerance)
        features.append(feat)
        labels.append(lab)
        counts.update(tally)
        images = {prefix+'_'+s:im for prefix,preds in [('base',base),('gate',gated)] for s,im in preds.items()}
        target = target_rgb(ds,record)
        row = dict(sample_id=sid, source_ids=[s['id'] for s in record['sources'][:3]], depth={},
                   labels=dict(tally), history_delta_db={})
        boundary = torch.from_numpy(np.stack([depth_boundary_mask(z.numpy(),v.numpy()) for z,v in zip(truth,valid)]))
        for region,mask in [('all',valid),('boundary',boundary)]:
            row['depth'][region] = {name:float((z-truth).abs()[mask].mean()) if mask.any() else None
                                    for name,z in [('base',base_depth),('gate',gated_depth)]}
            row['depth'][region]['pixels'] = int(mask.sum())
        masks = {'full': full}
        if sid in ROOF_LINES:
            masks['roof'] = roof_mask(sid,ds.image_hw)
            contours.append(dict(sample_id=sid, contours={k:measure_contours(rgb_numpy(target), rgb_numpy(im), ROOF_LINES[sid])
                                                          for k,im in images.items()}))
        for region,mask in masks.items():
            row[region] = {k:scores(im,target,mask) for k,im in images.items()}
            row['history_delta_db'][region] = {}
            for stage,k in STAGES.items():
                delta = row[region]['base_'+stage]['psnr'] - historical[sid][region][k]['psnr']
                row['history_delta_db'][region][stage] = delta
                # Archived predictions were generated on CUDA. CPU and CUDA also
                # differ slightly at discrete height/visibility boundaries.
                if device.type == 'cuda' and stage == 'mean_guided' and abs(delta) > .001:
                    raise ValueError(f'{sid}: historical mean-guided geometry differs by {delta} dB')
        panel = []
        for s in STAGES:
            panel.append((sid+' '+s, {k:to_image(v) for k,v in [('target',target),('base',base[s]),('gate',gated[s])]}))
        preview(directory/(sid+'.png'),panel,['target','base','gate'],ds.image_hw)
        rows.append(row)
        print(f'{directory.name} {i+1}/{len(ds)} {sid}',flush=True)
    result = summarize(rows,contours)
    result.update(label_counts=dict(counts),visibility=visibility_scores(gate,torch.cat(features),torch.cat(labels),prior))
    save_json(directory/'per_image.json',rows)
    if contours:
        save_json(directory/'contours.json',contours)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu', help='CPU provides reproducible paired voxel reductions')
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == 'cpu':
        torch.use_deterministic_algorithms(True)
    model, weights = load_model(device)
    net = model.guided.depth.original
    train = dataset('train')
    splits = {s:load_split(s) for s in ('area2','area3')}
    if any({r['area'] for r in train.samples} & {r['area'] for r in ds.samples} for ds,_ in splits.values()):
        raise ValueError('Train and evaluation areas overlap')
    out = args.output or RUNS/('cost_occlusion_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    print(out.resolve(),flush=True)
    tolerance = 2.
    features, labels, counts = [], [], Counter()
    for i,record in enumerate(train.samples):
        feat, lab, tally, _, _ = surface_pairs(net,camera_inputs(train,i,device),train,record,tolerance)
        features.append(feat)
        labels.append(lab)
        counts.update(tally)
        if (i+1)%8 == 0:
            print(f'Training labels {i+1}/{len(train)}',flush=True)
    x, y = torch.cat(features),torch.cat(labels)
    gate = fit_gate(x,y,device)
    checkpoint = out/'visibility.pt'
    meta = dict(kind='coarse_visibility_gate_v1',config=getattr(gate,'config',{}),
                coarse_sha256=coarse_model_fingerprint(net),**weights)
    torch.save(dict(**meta,model=gate.state_dict()),checkpoint)
    info = install_visibility_gate(model.guided.depth,checkpoint)
    prior = float(y.float().mean())
    report = dict(checkpoint=info,weights=weights,checkpoint_sha256=digest(checkpoint),train_manifest_sha256=SHA['train'],
                  device=str(device), deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  train_ids=[r['sample_id'] for r in train.samples],train_occluded_fraction=prior,
                  train_label_counts=dict(counts),train_visibility=visibility_scores(gate,x,y,prior),
                  train_protocol='Unweighted Bernoulli likelihood on native EXR visible or occluded reference-surface correspondences. '
                  'Positive class occluded means queried source Z exceeds measured Z by more than 2 scene units. '
                  'Within 2 is visible. Invalid, out of frame/range, and free space are counted separately and excluded.',
                  evaluation_protocol='Deployed DAV2+Gaussian frozen. Per-image PSNR. Depth MAE pooled over valid source fine-grid pixels, '
                  'including out-of-range labels. Occlusion classification at cutoff 0.5. AP uses measured natural class prevalence. '
                  'Baseline and variant share the same backend. Historical Gaussian replay differences are logged per image.',
                  splits={})
    save_json(out/'training.json',report)
    for split,(ds,manifest) in splits.items():
        old = json.loads((GAUSSIAN_RUN/split/'per_image.json').read_text())
        report['splits'][split] = evaluate(ds,model,net.visibility_gate,prior,{r['sample_id']:r for r in old},
                                           out/split,device,tolerance)
        report['splits'][split]['manifest_sha256'] = manifest
        save_json(out/'comparison.json',report)
    print('Report:',out/'comparison.json',flush=True)


if __name__ == '__main__':
    main()
