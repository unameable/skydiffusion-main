"""Offline Area2 diagnosis of tile-wise source selection with frozen curve and guided experts."""
import argparse
import json
from pathlib import Path
from statistics import mean

from compare_bev_height import digest, preview, scores, to_image
from evaluate_shared_volume import load_split
from evaluate_height_consistency import save_json, target_rgb
from run_area3_final import RUNS
from bev.height import radial_surface
from bev.local_reliability import signals_from_probabilities
from bev.multiview import project_heights
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate


REFERENCE = RUNS / 'five_panel_curve_20261126_112724'
# Approximate outer roof contours traced on target RGB alone, in 192 x 96 pixel coordinates.
ROOF_LINES = {
    'area2_2025': [(112,20,152,24), (111,24,105,79)],
    'area2_2032': [(94,4,74,59), (2,56,79,67)],
    'area2_2221': [(125,8,120,67), (83,9,78,65)],
    'area2_2235': [(151,9,145,69), (145,70,180,74)],
    'area2_2438': [(2,63,58,71), (59,71,56,93)],
    'area2_2656': [(35,13,41,78), (3,83,41,80)],
    'area2_2671': [(48,13,42,65), (130,12,127,36)],
    'area2_2679': [(28,10,19,81), (20,82,39,86)],
}


def roof_mask(sid, hw):
    mask = Image.new('L', hw[::-1])
    draw = ImageDraw.Draw(mask)
    for segment in ROOF_LINES.get(sid, []):
        draw.line(segment, fill=255, width=5)
    return torch.from_numpy(np.array(mask) > 0)[None]


def oracle_tiles(candidates, target):
    # The reference image wins exact ties. One decision per tile across all RGB channels.
    stack = torch.cat(candidates)
    errors = (stack - target).square().mean(1, keepdim=True)
    labels = F.avg_pool2d(errors, 8).argmin(0)[0]
    pixels = labels.repeat_interleave(8, 0).repeat_interleave(8, 1)
    return stack.gather(0, pixels.expand(1, 3, *pixels.shape)), labels


def visibility_blend(inputs, prob, bins, cfg, views):
    """Soft visibility at the curve projection: P(source depth >= projected Z - one bin)."""
    surface = radial_surface(inputs, views['A'].shape[-2:], cfg['curve_plane_z'], cfg['curve_rise'])
    grid, valid, z = project_heights(inputs, surface[:, None])
    batch, nview, _, h, w = z.shape
    spacing = bins[1] - bins[0]
    index = ((z - bins[0]) / spacing - 1).clamp(0, len(bins) - 1)
    xyz = torch.cat((grid.reshape(batch, nview, 1, h, w, 2),
                     (2 * (index + .5) / len(bins) - 1)[..., None]), dim=-1)
    survival = prob.flip([2]).cumsum(2).flip([2])
    visible = F.grid_sample(survival.flatten(0, 1)[:, None], xyz.flatten(0, 1),
                            padding_mode='border', align_corners=False).reshape_as(z)
    usable = valid & (z >= bins[0]) & (z <= bins[-1])
    factor = torch.where(usable, visible, 1.).transpose(0, 1)
    weights = views['view_support'] * factor
    total = weights.sum(0)
    return torch.where(total > 1e-20, (views['view_rgb'] * weights).sum(0) / total.clamp_min(1e-20),
                       views['support_ABC'])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    ref = json.loads((REFERENCE / 'comparison.json').read_text(encoding='utf-8'))
    ckpt = REFERENCE / ref['fused_checkpoint']
    ds, manifest_sha = load_split('area2')
    old = ref['splits']['area2']
    assert digest(ckpt) == ref['fused_sha256'] and manifest_sha == old['manifest_sha256']
    assert len(ds) == 20 and [r['sample_id'] for r in ds.samples] == [r['sample_id'] for r in old['samples']]
    model = OutputBlendModel.from_state(torch.load(ckpt, map_location='cpu')).to(args.device)
    cfg = model.single.config
    assert model.support_weighted and (cfg['curve_plane_z'], cfg['curve_rise']) == (750, 3)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    methods = ['weighted', 'oracle', 'visibility']
    for i, rec in enumerate(ds.samples):
        sid = rec['sample_id']
        out = args.output / sid
        out.mkdir()
        inputs = {k: v.to(args.device) for k, v in default_collate([ds[i]])['inputs'].items()}
        views = support_weighted_predictions(model.single, inputs, return_views=True)
        prob = model.guided.depth({k: inputs[k] for k in ('images','K','c2w')})['log_probabilities'].exp()
        guided, signals = signals_from_probabilities(inputs, model.guided, prob)
        rgb = dict(zip('ABC', views['view_rgb']))
        rgb['weighted'] = views['support_ABC']
        rgb['visibility'] = visibility_blend(inputs, prob, model.guided.depth.depth_values, cfg, views)
        target = target_rgb(ds, rec)
        order = ['weighted', 'A', 'B', 'C']
        rgb['oracle'], labels = oracle_tiles([rgb[k] for k in order], target.to(args.device))
        for k in methods:
            rgb[k + '_fused'] = model.fuse_candidate(rgb[k], guided, signals)['rgb']
        rgb = {k:v.cpu() for k,v in rgb.items()}
        rgb['target'] = target
        pictures = {k:to_image(v) for k,v in rgb.items()}
        for k, im in pictures.items():
            im.save(out / (k + '.png'))
        masks = {'all': torch.ones((1, *ds.image_hw), dtype=torch.bool)}
        if sid in ROOF_LINES:
            masks['roof'] = roof_mask(sid, ds.image_hw)
            overlay = pictures['target'].copy()
            for line in ROOF_LINES[sid]:
                ImageDraw.Draw(overlay).line(line, fill='yellow', width=1)
            pictures['roof trace'] = overlay
        preview(out / 'comparison.png', [(sid,pictures)], ['weighted','oracle','weighted_fused',
                'oracle_fused','visibility_fused','target'] + (['roof trace'] if sid in ROOF_LINES else []), ds.image_hw)
        metrics = {r:{k:scores(v,target,m) for k,v in rgb.items() if k != 'target'} for r,m in masks.items()}
        for name, alias in [('weighted','support_ABC'),('weighted_fused','support_ABC_fused')]:
            assert abs(metrics['all'][name]['psnr'] - old['samples'][i]['scores'][alias]['psnr']) < .001
        label_grid = labels.cpu().numpy().astype('uint8')
        np.savez_compressed(out / 'candidates.npz', **{k:rgb[k][0].numpy() for k in order},
                            tile_choice=label_grid, support=views['view_support'][:,0,0].cpu().numpy())
        rows.append(dict(sample_id=sid, source_ids=[s['id'] for s in rec['sources'][:3]],
                         tile_counts=dict(zip(order, np.bincount(label_grid.ravel(),minlength=4).tolist())),
                         scores=metrics))
    summary = {}
    for region in ('all','roof'):
        selected = [r['scores'][region] for r in rows if region in r['scores']]
        summary[region] = {k:dict(psnr=mean(r[k]['psnr'] for r in selected),
                                   gradient_cosine=mean(r[k]['gradient_cosine'] for r in selected))
                           for k in selected[0]}
    report = dict(checkpoint=str(ckpt), sha256=ref['fused_sha256'], manifest_sha256=manifest_sha,
                  tile_size=8, tile_choice_order=order, roof_lines=ROOF_LINES, roof_band_width_px=5,
                  summary=summary, samples=rows)
    save_json(args.output / 'comparison.json', report)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
