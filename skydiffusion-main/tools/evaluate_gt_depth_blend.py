"""Compare frozen guided and fused RGB with predicted versus measured source-camera Z."""
import argparse
from datetime import datetime
import os
from pathlib import Path
from statistics import mean
import sys

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import default_collate
from bev.dataset import WHUOMVSDataset, load_frame
from bev.local_reliability import apply_gate, signals_from_probabilities
from bev.output_blend import apply_output_blend
from bev.source_depth_oracle import oracle_source_probabilities
from compare_bev_height import digest, preview, scores, to_image
from compare_bev_multiview import first_view
from evaluate_area3_output_blend import CHECKPOINT_SHA, load_fixed_model
from evaluate_height_consistency import save_json, target_rgb
from run_area3_final import MANIFEST, MANIFEST_SHA, ROOT, RUNS
from run_local_reliability import SHA, dataset


def source_measurements(ds, record, grid_hw, device):
    # Sample original EXRs straight onto the depth network's pixel centres.
    # The normal inference dataset loads only source RGB and camera geometry.
    frames = [load_frame(ds.root / record['area'], view, True, grid_hw)
              for view in record['sources'][:ds.num_views]]
    return tuple(default_collate([f[key] for f in frames]).unsqueeze(0).to(device)
                 for key in ('depth', 'depth_valid'))


def guided_and_fused(model, inputs, single, probabilities):
    guided, signals = signals_from_probabilities(inputs, model.guided, probabilities)
    local, _, _ = apply_gate(model.local_policy, signals, single, guided)
    fused, _ = apply_output_blend(model.output_policy, signals, guided, local)
    return guided.cpu(), fused.cpu()


@torch.inference_mode()
def evaluate(ds, model, device, out, count):
    rows = []
    mask = torch.ones((1, *ds.image_hw), dtype=torch.bool)
    centres = model.guided.depth.depth_values
    for i, rec in enumerate(ds.samples[:count]):
        inputs = {k: v.to(device) for k, v in default_collate([ds[i]])['inputs'].items()}
        single = model.single(first_view(inputs))['rgb']
        depth_inputs = {k: inputs[k] for k in ('images', 'K', 'c2w')}
        predicted = model.guided.depth(depth_inputs)['log_probabilities'].exp()
        source_z, valid = source_measurements(ds, rec, predicted.shape[-2:], device)
        measured, used = oracle_source_probabilities(predicted, centres, source_z, valid)
        pred_guided, pred_fused = guided_and_fused(model, inputs, single, predicted)
        gt_guided, gt_fused = guided_and_fused(model, inputs, single, measured)

        target = target_rgb(ds, rec)
        images = dict(single=single.cpu(), predicted_guided=pred_guided, gt_guided=gt_guided,
                      predicted_fused=pred_fused, gt_fused=gt_fused)
        metrics = {name: scores(rgb, target, mask) for name, rgb in images.items()}
        sid = rec['sample_id']
        folder = out / sid
        folder.mkdir()
        panels = {name: to_image(rgb) for name, rgb in dict(**images, target=target).items()}
        for name, panel in panels.items():
            panel.save(folder / (name + '.png'))
        preview(folder / 'comparison.png', [(sid, panels)], list(panels), ds.image_hw)
        delta = metrics['gt_fused']['psnr'] - metrics['predicted_fused']['psnr']
        rows.append(dict(sample_id=sid, scores=metrics, fused_delta_db=delta,
                         gt_used_fraction=used.float().mean().item(),
                         gt_invalid_fraction=(~valid).float().mean().item(),
                         gt_out_of_range_fraction=(valid & ~used).float().mean().item()))
        print(f'{i+1}/{count} {sid}   fused {delta:+.3f} dB', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('area2', 'holdout', 'area3'), default='area2')
    parser.add_argument('--limit', type=int, help='Evaluate the first N samples of the fixed manifest')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, help='New output directory (default: timestamped training_runs folder)')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    torch.set_num_threads(4)
    if args.split == 'area3':
        if digest(MANIFEST) != MANIFEST_SHA:
            raise ValueError('Area3 manifest has changed')
        ds = WHUOMVSDataset(ROOT, MANIFEST, 'test', False, (96, 192), 3)
        manifest_sha = MANIFEST_SHA
    else:
        ds = dataset(args.split)
        manifest_sha = SHA[args.split]
    model = load_fixed_model(args.device)
    out = args.output or RUNS / f'gt_source_depth_blend_{args.split}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True, exist_ok=False)
    print(f'Output: {out.resolve()}', flush=True)
    count = len(ds) if args.limit is None else min(args.limit, len(ds))
    rows = evaluate(ds, model, args.device, out, count)
    means = {name: {key: mean(r['scores'][name][key] for r in rows)
                    for key in ('psnr', 'rgb_l1', 'gradient_cosine')}
             for name in rows[0]['scores']}
    summary = dict(split=args.split, count=count, manifest_sha256=manifest_sha,
                   checkpoint_sha256=CHECKPOINT_SHA, device=args.device,
                   rgb_hw=ds.image_hw, strength=model.guided.strength,
                   camera_z_bins=model.guided.depth.depth_values.cpu().tolist(),
                   protocol='Frozen single, depth-guided renderer and gate parameters; source EXR camera-Z on the prediction grid, predicted probabilities at missing/out-of-range pixels; target RGB for scoring only.',
                   mean_image_metrics=means, fused_delta_db=mean(r['fused_delta_db'] for r in rows),
                   gt_fused_wins=sum(r['fused_delta_db'] > 0 for r in rows),
                   mean_gt_used_fraction=mean(r['gt_used_fraction'] for r in rows))
    save_json(out / 'summary.json', summary)
    save_json(out / 'comparison.json', dict(**summary, samples=rows))
    print(f"Mean fused PSNR: predicted {means['predicted_fused']['psnr']:.3f}, "
          f"GT {means['gt_fused']['psnr']:.3f}, delta {summary['fused_delta_db']:+.3f} dB\n{out.resolve()}")


if __name__ == '__main__':
    main()
