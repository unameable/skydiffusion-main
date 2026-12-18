"""Train the Gaussian RGB renderer on frozen WHU surfaces and evaluate paired renders."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import random
from statistics import mean

from compare_bev_height import digest, preview, scores, to_image
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from evaluate_height_consistency import save_json, target_rgb
from evaluate_shared_volume import load_split
from roof_contour_metrics import measure_contours
from roof_projection_summary import _paired_contours
from run_area3_final import RUNS
from run_local_reliability import dataset, SHA

import torch
from torch.utils.data import default_collate
from bev.depth_feature_inference import install_depth_feature_residual
from bev.guided_voxel_gaussian import GuidedVoxelGaussian
from bev.output_blend_model import OutputBlendModel


def camera_inputs(ds, index, device):
    return {k: v.to(device) for k, v in default_collate([ds[index]])['inputs'].items()}


@torch.no_grad()
def cache_surfaces(model, train, device):
    """Cache source evidence and target-ray intersections once; RGB labels enter only the loss."""
    samples = []
    for i, record in enumerate(train.samples):
        inputs = camera_inputs(train, i, device)
        prob = model.source_probabilities(inputs)
        surface = model.corrected(inputs, model.prepare(inputs, prob), model.strength)
        samples.append(({k: v.cpu() for k, v in inputs.items()}, surface['height'].cpu(),
                        prob.cpu(), surface['rgb'].cpu(), surface['in_bounds'].cpu(), target_rgb(train, record)))
    return samples


def fit(head, samples, bins, epochs, lr, seed):
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    order = list(range(len(samples)))
    rng = random.Random(seed)
    history = []
    for epoch in range(epochs):
        rng.shuffle(order)
        losses = []
        for i in order:
            inputs, height, prob, base, valid, target = samples[i]
            inputs = {k: v.to(bins.device) for k, v in inputs.items()}
            out = head(inputs, height.to(bins.device), prob.to(bins.device), bins,
                       base.to(bins.device), support=valid.to(bins.device))
            loss = (out['rgb'] - target.to(bins.device)).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite Gaussian RGB loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        history.append(mean(losses))
        print(f'Epoch {epoch + 1}/{epochs} RGB MSE {history[-1]:.6f}', flush=True)
    return history


@torch.inference_mode()
def evaluate(model, ds, directory, device):
    directory.mkdir()
    rows, roofs = [], []
    full = torch.ones(1, *ds.image_hw, dtype=torch.bool)
    for i, record in enumerate(ds.samples):
        sid = record['sample_id']
        pred = model(camera_inputs(ds, i, device), return_candidates=True)
        target = target_rgb(ds, record)
        images = {name: pred[name].cpu() for name in
                  ('guided_base', 'unordered_guided', 'guided', 'baseline_final', 'rgb')}
        row = dict(sample_id=sid, full={k: scores(v, target, full) for k, v in images.items()},
                   voxels=int(pred['voxel_count'].item()), mean_alpha=float(pred['gaussian_alpha'].mean()),
                   uncovered_fraction=float((pred['gaussian_alpha'] == 0).float().mean()))
        if sid in ROOF_LINES:
            mask = roof_mask(sid, ds.image_hw)
            row['roof'] = {k: scores(v, target, mask) for k, v in images.items()}
            contours = {k: measure_contours(target[0].permute(1, 2, 0).numpy(),
                        images[k][0].permute(1, 2, 0).numpy(), ROOF_LINES[sid])
                        for k in ('guided_base', 'guided')}
            roofs.append(dict(sample_id=sid, contours=contours))
        panels = {'target': to_image(target), **{k: to_image(v) for k, v in images.items()}}
        preview(directory / (sid + '.png'), [(sid, panels)], list(panels), ds.image_hw)
        rows.append(row)
    summary = {}
    for region in ('full', 'roof'):
        available = [row[region] for row in rows if region in row]
        if available:
            summary[region] = {k: mean(r[k]['psnr'] for r in available) for k in available[0]}
    if roofs:
        summary['roof_contours'] = _paired_contours(roofs, ('guided_base', 'guided'))
        save_json(directory / 'contours.json', roofs)
    save_json(directory / 'per_image.json', rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=REFERENCE / 'support_output_blend.pt')
    parser.add_argument('--depth-feature-checkpoint', type=Path)
    parser.add_argument('--depth-feature-model-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--voxel-size', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Expected positive epochs and learning rate')
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    model = OutputBlendModel.from_state(torch.load(args.checkpoint, map_location='cpu')).to(args.device)
    if args.depth_feature_checkpoint:
        install_depth_feature_residual(model.guided, args.depth_feature_checkpoint, args.checkpoint,
                                       args.depth_feature_model_dir)
    head = GuidedVoxelGaussian(voxel_size=args.voxel_size).to(args.device)
    train = dataset('train')
    splits = {name: load_split(name) for name in ('area2', 'area3')}
    train_areas = {r['area'] for r in train.samples}
    if any(train_areas.intersection(r['area'] for r in ds.samples) for ds, _ in splits.values()):
        raise ValueError('Training and evaluation areas overlap')
    out = args.output or RUNS / ('guided_voxel_gaussian_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('Output:', out.resolve(), flush=True)
    meta = dict(kind='guided_voxel_gaussian_v1', config=head.config, base_sha256=digest(args.checkpoint),
                depth_feature_sha256=digest(args.depth_feature_checkpoint) if args.depth_feature_checkpoint else None)
    save_json(out / 'run_config.json', dict(**meta, args={k: str(v) for k, v in vars(args).items()},
              train_manifest_sha256=SHA['train'], eval_manifests={k: sha for k, (_, sha) in splits.items()},
              train_ids=[r['sample_id'] for r in train.samples]))
    samples = cache_surfaces(model.guided, train, args.device)
    history = fit(head, samples, model.guided.depth.depth_values, args.epochs, args.lr, args.seed)
    torch.save(dict(**meta, model=head.state_dict()), out / 'gaussian.pt')
    save_json(out / 'training.json', dict(epoch_mse=history))
    model.with_guided_voxel_gaussian(head).eval()
    summary = {name: evaluate(model, ds, out / name, args.device) for name, (ds, _) in splits.items()}
    save_json(out / 'comparison.json', summary)
    print(json.dumps({k: v['full'] for k, v in summary.items()}), flush=True)


if __name__ == '__main__':
    main()
