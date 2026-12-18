"""Paired offline roof-edge diagnostics for the frozen DAV2-refined Area2 model."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from compare_bev_height import digest
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from evaluate_height_consistency import save_json
from evaluate_shared_volume import load_split
from roof_contour_metrics import CONTOUR_PROTOCOL, measure_contours
from roof_projection_controls import roof_projection_controls
from roof_projection_panels import save_roof_panel
from roof_projection_summary import summarize
from run_area3_final import RUNS
from bev.dataset import load_frame
from bev.depth_feature_inference import install_depth_feature_residual
from bev.local_reliability import apply_gate, signals_from_probabilities
from bev.output_blend_model import OutputBlendModel, support_weighted_predictions
import numpy as np
import torch
from torch.utils.data import default_collate


RESIDUAL_RUN = RUNS / 'depth_feature_residual_20261128_115952_011125'


def rgb_numpy(tensor):
    return tensor[0].movedim(-3, -1).cpu().numpy()


def mask_numpy(tensor):
    return tensor[0].cpu().numpy()


def score_group(images, names, target, mask):
    pixels = int(mask.sum())
    psnr = {}
    for name in names:
        mse = np.square(images[name][mask] - target[mask]).mean(dtype=np.float64) if pixels else None
        psnr[name] = float(-10 * np.log10(max(mse, 1e-12))) if pixels else None
    return dict(pixels=pixels, psnr=psnr)


def predictions(model, inputs):
    guided = model.guided
    prob = guided.depth({k: inputs[k] for k in ('images', 'K', 'c2w')})['log_probabilities'].exp()
    rendered = guided.corrected(inputs, guided.prepare(inputs, prob), guided.strength)
    guided_rgb, signals = signals_from_probabilities(inputs, guided, prob)
    torch.testing.assert_close(rendered['rgb'], guided_rgb)
    branch = support_weighted_predictions(model.single, inputs)['support_ABC']
    final = model.fuse_candidate(branch, guided_rgb, signals)
    _, inner, _ = apply_gate(model.local_policy, signals, branch, guided_rgb)

    def replay(rgb):
        # Both gates are held at their predicted per-pixel values for the intervention.
        return torch.lerp(rgb, torch.lerp(branch, rgb, inner), final['local_weight'])

    torch.testing.assert_close(replay(guided_rgb), final['rgb'])
    return rendered, final['rgb'], replay


def evaluate_scene(model, ds, i, device, historic, out, stride, tolerance):
    rec = ds.samples[i]
    sid = rec['sample_id']
    lines = ROOF_LINES[sid]
    inputs = {k:v.to(device) for k,v in default_collate([ds[i]])['inputs'].items()}
    rendered, final, replay = predictions(model, inputs)

    frame = load_frame(ds.root / rec['area'], rec['target'], True, ds.image_hw)
    target = frame['rgb'].astype(np.float32) / 255
    labels = {'target_' + k:torch.as_tensor(frame[k], device=device)[None] for k in ('depth', 'depth_valid')}
    controls = roof_projection_controls(inputs, labels, rendered['height'], dataset=ds, index=i,
                                        stride=stride, tolerance=tolerance)
    p, g, coarse = (controls[k] for k in ('pred', 'gt', 'gt_coarse'))
    torch.testing.assert_close(p['mean'], rendered['rgb'])
    images = {k:rgb_numpy(v) for k,v in dict(pred=p['mean'], gt=g['mean'], gt_coarse=coarse['mean'],
              gt_visible=g['visible_mean'], final=final, final_gt=replay(g['mean']),
              final_visible=replay(g['visible_mean'])).items()}
    band = roof_mask(sid, ds.image_hw)[0].numpy()
    natural = score_group(images, ('pred', 'final'), target, band)['psnr']
    for name, stage in [('pred','guided'), ('final','final')]:
        if abs(natural[name] - historic['rgb']['roof']['dav2'][stage]['psnr']) > .001:
            raise ValueError(f'{sid} {name} diverged from frozen DAV2 run')
    valid = {name:mask_numpy(v) for name,v in dict(pred=p['mean_valid'], gt=g['mean_valid'],
             gt_coarse=coarse['mean_valid'], gt_visible=g['visible_valid'], final=p['mean_valid'],
             final_gt=g['mean_valid'], final_visible=g['visible_valid']).items()}
    common = mask_numpy(controls['common'])
    paired_visible = mask_numpy(controls['common_visible'])
    groups = {'geometry':score_group(images, ('pred','gt_coarse','gt'), target, band & common),
              'visibility':score_group(images, ('gt','gt_visible'), target, band & paired_visible),
              'final':score_group(images, ('final','final_gt','final_visible'), target, band & paired_visible)}
    for j, view in enumerate('ABC'):
        names = ['pred_' + view, 'gt_' + view]
        for key, arm in zip(names, (p,g)):
            images[key] = rgb_numpy(arm['views'][:,j])
            valid[key] = mask_numpy(arm['view_valid'][:,j])
        mask = band & valid[names[0]] & valid[names[1]]
        groups['single_' + view] = score_group(images, names, target, mask)
    known, visible, occluded = (mask_numpy(g[k]) for k in ('known','visible','occluded'))
    mixed = visible.any(0) & occluded.any(0)
    groups['mixed_visibility'] = score_group(images, ('gt','gt_visible'), target, band & paired_visible & mixed)

    contours = {k:measure_contours(target, image, lines, valid[k], mask_numpy(g['height_valid']))
                for k,image in images.items()}
    save_roof_panel(out / (sid + '.png'), sid, lines, target, rgb_numpy(p['views']),
                    mask_numpy(p['view_valid']), rgb_numpy(g['views']), mask_numpy(g['view_valid']),
                    visible, known, images['pred'], images['gt'], images['gt_visible'])
    heights = {k:mask_numpy(v['height']) for k,v in [('pred',p),('gt',g),('gt_coarse',coarse)]}
    delta_mask = band & common
    height_mae = {k:float(np.abs(heights[k] - heights['gt'])[delta_mask].mean(dtype=np.float64))
                  if delta_mask.any() else None for k in ('pred','gt_coarse')}
    limits = model.guided.sweep.height_values
    outside = (heights['gt'] < float(limits[0])) | (heights['gt'] > float(limits[-1]))
    np.savez_compressed(out / (sid + '.npz'), target=target, band=band, **images,
                        **{'valid_' + k:v for k,v in valid.items()}, **{'height_' + k:v for k,v in heights.items()},
                        visible=visible, known=known, occluded=occluded, common=common, common_visible=paired_visible)
    return dict(sample_id=sid, source_ids=[s['id'] for s in rec['sources'][:3]],
                band_pixels=int(band.sum()), gt_height_mae=height_mae,
                outside_candidate_height_range_pixels=int((outside & delta_mask).sum()),
                full_band_reproduction=natural,
                mixed_visible_occluded_pixels=int((band & mixed).sum()), psnr_groups=groups, contours=contours)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    ref = json.loads((REFERENCE / 'comparison.json').read_text(encoding='utf-8'))
    previous = json.loads((RESIDUAL_RUN / 'comparison.json').read_text(encoding='utf-8'))
    ds, sha = load_split('area2')
    history = {s['sample_id']:s for s in previous['samples']}
    ids = [r['sample_id'] for r in ds.samples]
    if len(ids) != 20 or ids != list(history) or not ROOF_LINES.keys() <= history.keys():
        raise ValueError('Area2 reference or annotations changed')
    ckpt = REFERENCE / ref['fused_checkpoint']
    if sha != previous['manifest_sha256'] or digest(ckpt) != previous['baseline_checkpoint_sha256']:
        raise ValueError('Manifest or baseline checkpoint differs')
    model = OutputBlendModel.from_state(torch.load(ckpt, map_location='cpu')).to(args.device)
    residual = RESIDUAL_RUN / 'dav2.pt'
    info = install_depth_feature_residual(model.guided, residual, ckpt)
    stride = model.guided.sweep.config['match_stride']
    tolerance = 2.
    out = args.output or RUNS / ('guided_roof_area2_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i,sid in enumerate(ids):
        if sid in ROOF_LINES:
            row = evaluate_scene(model, ds, i, args.device, history[sid], out, stride, tolerance)
            rows.append(row)
            print(f"{sid} ({len(rows)}/{len(ROOF_LINES)}) {row['psnr_groups']['geometry']}", flush=True)
    result = dict(manifest_sha256=sha, weights=dict(**info, residual_sha256=digest(residual)),
                  image_hw=ds.image_hw, height_stride=stride, visibility_tolerance=tolerance,
                  height_candidates=model.guided.sweep.height_values.cpu().tolist(),
                  lines=ROOF_LINES, contour_protocol=CONTOUR_PROTOCOL, roof_band_width_px=5,
                  score_protocol='Per-image PSNR on the same supported band pixels in each group. '
                                 'Final RGB controls replay both predicted pixel-weight maps and the original curve branch. '
                                 'Native EXR labels only enter diagnostic interventions after frozen inference.',
                  summary=summarize(rows), samples=rows)
    save_json(out / 'comparison.json', result)
    print('Report:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
