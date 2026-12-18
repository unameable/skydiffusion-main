"""Area2 ablation: source count, RGB projection and frozen guided fusion."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean

# Select MKL's sequential runtime before NumPy initializes it alongside PyTorch.
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
from compare_bev_height import digest, preview, scores, to_image
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from run_area3_final import RUNS
from bev.baseline import pixel_rays
from bev.depth_anything_projection import install_dav2_projection
from bev.geometry import warp_rgb
from bev.local_reliability import extract_signals
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
import torch
from torch.utils.data import default_collate


class PlaneProjection(torch.nn.Module):
    """Fixed-height control using the same source grid, depth range and rasterizer as DAV2."""
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, inputs):
        rgb = inputs['images'][:, 0]
        cameras, poses = inputs['K'][:, 0], inputs['c2w'][:, 0]
        h, w = rgb.shape[-2:]
        rays = poses[:, :3, :3] @ pixel_rays(cameras, h, w)
        depth = (self.config['curve_plane_z'] - poses[:, 2, 3, None]) / rays[:, 2]
        valid = (depth >= self.config['depth_min']) & (depth <= self.config['depth_max'])
        depth = torch.where(valid, depth, 0.).reshape(-1, h, w)
        colors, masks = [], []
        for i in range(len(rgb)):
            color, z = warp_rgb(rgb[i].permute(1, 2, 0).cpu().numpy(), depth[i].cpu().numpy(),
                                cameras[i].cpu().numpy(), poses[i].cpu().numpy(),
                                inputs['target_K'][i].cpu().numpy(), inputs['target_c2w'][i].cpu().numpy(),
                                inputs['target_hw'][i].tolist())
            colors.append(torch.from_numpy(color).permute(2, 0, 1))
            masks.append(torch.from_numpy(np.isfinite(z)))
        return torch.stack(colors).to(rgb), torch.stack(masks).to(rgb.device)


def paired_deltas(metrics, modes):
    psnr = {key:value['psnr'] for key,value in metrics.items()}
    differences = {}
    for stage in ('branch', 'final'):
        for mode in modes:
            differences[f'{mode}_ABC_minus_A_{stage}'] = (
                psnr[f'{mode}_ABC_{stage}'] - psnr[f'{mode}_A_{stage}'])
        for views in ('A', 'ABC'):
            for control in ('off', 'curve', 'plane'):
                differences[f'dav2_minus_{control}_{views}_{stage}'] = (
                    psnr[f'dav2_{views}_{stage}'] - psnr[f'{control}_{views}_{stage}'])
    for mode in modes:
        for views in ('A', 'ABC'):
            differences[f'{mode}_{views}_guided_gain'] = (
                psnr[f'{mode}_{views}_final'] - psnr[f'{mode}_{views}_branch'])
    return differences


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, default=RUNS.parent/'models'/'Depth-Anything-V2-Small-hf')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path, help='New result directory')
    args = p.parse_args()
    torch.set_num_threads(4)
    ref = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf8'))
    ckpt = REFERENCE/ref['fused_checkpoint']
    ds, manifest_sha = load_split('area2')
    reference = ref['splits']['area2']
    if digest(ckpt) != ref['fused_sha256'] or manifest_sha != reference['manifest_sha256']:
        raise ValueError('Frozen checkpoint or Area2 manifest changed')
    if [r['sample_id'] for r in ds.samples] != [r['sample_id'] for r in reference['samples']]:
        raise ValueError('Fixed sample IDs or order changed')
    model = OutputBlendModel.from_state(torch.load(ckpt, map_location='cpu')).to(args.device)
    off = deepcopy(model.single)
    del off.config['curve_rise']
    plane = deepcopy(model.single)
    plane.surface_projector = PlaneProjection(plane.config)
    dav2 = deepcopy(model.single)
    install_dav2_projection(dav2, args.model_dir)
    branches = dict(off=off, curve=model.single, plane=plane, dav2=dav2)
    columns = ['A', 'A + guided', 'ABC', 'ABC + guided', 'target']
    out = args.output or RUNS / ('dav2_ablation_area2_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, rec in enumerate(ds.samples):
        sid = rec['sample_id']
        inputs = {k:v.to(args.device) for k,v in default_collate([ds[i]])['inputs'].items()}
        guided, signals = extract_signals(inputs, model.guided)
        images = {}
        for mode, single in branches.items():
            candidates = support_weighted_predictions(single, inputs)
            for name, key in [('A','A'), ('ABC','support_ABC')]:
                candidate = candidates[key]
                images[f'{mode}_{name}_branch'] = candidate.cpu()
                images[f'{mode}_{name}_final'] = model.fuse_candidate(candidate, guided, signals)['rgb'].cpu()
        target = target_rgb(ds, rec)
        masks = {'full':torch.ones((1,*ds.image_hw), dtype=torch.bool)}
        if sid in ROOF_LINES:
            masks['roof'] = roof_mask(sid, ds.image_hw)
        metrics = {region:{k:scores(rgb,target,mask) for k,rgb in images.items()}
                   for region,mask in masks.items()}
        old = reference['samples'][i]['scores']
        for label, key in [('A','A'),('ABC','support_ABC')]:
            for stage, suffix in [('branch',''),('final','_fused')]:
                actual = metrics['full'][f'curve_{label}_{stage}']['psnr']
                if abs(actual - old[key+suffix]['psnr']) > .001:
                    raise ValueError(f'{sid}: curve baseline mismatch')
        panels = []
        for mode in branches:
            ordered = [images[f'{mode}_{v}_{s}'] for v in ('A','ABC') for s in ('branch','final')]
            panels.append((sid+' '+mode, dict(zip(columns,map(to_image,ordered+[target])))))
        preview(out/(sid+'.png'), panels, columns, ds.image_hw)
        deltas = {region:paired_deltas(values, branches) for region,values in metrics.items()}
        rows.append(dict(sample_id=sid, source_ids=[s['id'] for s in rec['sources'][:3]],
                         scores=metrics, paired_delta_db=deltas))
        print(f'{i+1}/{len(ds)} {sid}', flush=True)
    summary = {}
    for region in ('full', 'roof'):
        selected = [r for r in rows if region in r['scores']]
        means = {k:mean(r['scores'][region][k]['psnr'] for r in selected) for k in images}
        paired = {}
        for k in selected[0]['paired_delta_db'][region]:
            values = [r['paired_delta_db'][region][k] for r in selected]
            paired[k] = dict(mean_db=mean(values), wins=sum(v>0 for v in values),
                             ties=sum(v==0 for v in values), losses=sum(v<0 for v in values))
        summary[region] = dict(count=len(selected), mean_image_psnr=means, paired=paired)
    save_json(out/'comparison.json', dict(summary=summary, samples=rows, manifest_sha256=manifest_sha,
              checkpoint_sha256=ref['fused_sha256'], dav2_sha256=digest(args.model_dir/'model.safetensors'),
              projection_rows=list(branches), columns=columns, plane_z=plane.config['curve_plane_z'],
              protocol='A/ABC changes RGB branch only; all guided outputs use the same original three-source expert.'))
    print('Full-image mean PSNR (ABC + guided):', {m:round(summary['full']['mean_image_psnr'][m+'_ABC_final'],3)
                                                   for m in branches})
    print(out.resolve())


if __name__ == '__main__':
    main()
