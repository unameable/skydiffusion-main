"""Paired Area2 evaluation of replacing curve RGB projection with DAV2 source-depth projection."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from compare_bev_height import digest, preview, scores, to_image
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from run_area3_final import RUNS
from bev.depth_anything_projection import install_dav2_projection
from bev.local_reliability import extract_signals
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
import torch
from torch.utils.data import default_collate


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, default=RUNS.parent/'models'/'Depth-Anything-V2-Small-hf')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    report = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf8'))
    path = REFERENCE/report['fused_checkpoint']
    if digest(path) != report['fused_sha256']:
        raise ValueError('Frozen checkpoint changed')
    ds, manifest_sha = load_split('area2')
    ref = report['splits']['area2']
    if manifest_sha != ref['manifest_sha256'] or len(ds) != len(ref['samples']):
        raise ValueError('Area2 manifest changed')
    state = torch.load(path, map_location='cpu')
    original = OutputBlendModel.from_state(state).to(args.device)
    alternate = OutputBlendModel.from_state(state)
    install_dav2_projection(alternate.single, args.model_dir)
    alternate.to(args.device).eval()
    out = args.output or RUNS / ('curve_dav2_area2_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, rec in enumerate(ds.samples):
        inputs = {k:v.to(args.device) for k,v in default_collate([ds[i]])['inputs'].items()}
        guided, signals = extract_signals(inputs, original.guided)
        images = {}
        for name, model in [('curve', original), ('dav2', alternate)]:
            branch = support_weighted_predictions(model.single, inputs)['support_ABC']
            images[name+'_branch'] = branch.cpu()
            images[name+'_final'] = model.fuse_candidate(branch, guided, signals)['rgb'].cpu()
        target = target_rgb(ds, rec)
        sid = rec['sample_id']
        masks = {'full':torch.ones((1,*ds.image_hw),dtype=torch.bool)}
        if sid in ROOF_LINES:
            masks['roof'] = roof_mask(sid, ds.image_hw)
        metrics = {region:{k:scores(x, target, mask) for k,x in images.items()}
                   for region,mask in masks.items()}
        old = ref['samples'][i]
        if old['sample_id'] != sid or any(abs(metrics['full'][name]['psnr']-old['scores'][key]['psnr']) > .001
                for name,key in [('curve_branch','support_ABC'),('curve_final','support_ABC_fused')]):
            raise ValueError('Frozen baseline mismatch: ' + sid)
        pictures = {k:to_image(x) for k,x in dict(**images,target=target).items()}
        preview(out/(sid+'.png'), [(sid,pictures)], list(pictures), ds.image_hw)
        rows.append(dict(sample_id=sid,scores=metrics))
        print(f'{i+1}/{len(ds)} {sid}',flush=True)
    means = {}
    for region in ('full','roof'):
        data = [r['scores'][region] for r in rows if region in r['scores']]
        means[region] = {k:mean(row[k]['psnr'] for row in data) for k in images}
        means[region]['final_wins'] = sum(row['dav2_final']['psnr'] > row['curve_final']['psnr']
                                         for row in data)
    save_json(out/'comparison.json', dict(samples=rows,mean_image_psnr=means,
              manifest_sha256=manifest_sha,checkpoint_sha256=report['fused_sha256'],
              dav2_sha256=digest(args.model_dir/'model.safetensors'),plane_z=alternate.single.surface_projector.plane_z,
              projection='nearest pixel forward splat with target-camera z-buffer', rgb_hw=ds.image_hw))
    print(means, out)


if __name__ == '__main__':
    main()


