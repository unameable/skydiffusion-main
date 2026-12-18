"""Frozen source-depth fusion versus the published area2 RGB baselines."""
import argparse
import json
from pathlib import Path

from compare_bev_height import digest, preview, scores, to_image
import torch
from torch.utils.data import default_collate
from bev.dataset import WHUOMVSDataset, load_frame
from bev.depth_fusion import SourceDepthFusion


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--source-depth-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    history = json.loads(args.comparison.read_text(encoding='utf-8'))
    record = history['checkpoints']['sweep 3-view learned']
    checkpoint = Path(record['path'])
    if digest(checkpoint) != record['sha256']:
        raise ValueError('Historical RGB checkpoint changed')
    sweep = torch.load(checkpoint, map_location='cpu')
    depth = torch.load(args.source_depth_checkpoint, map_location='cpu')
    model = SourceDepthFusion.from_states(sweep, depth).to(args.device).eval()
    contract = sweep['contract']
    run = json.loads((checkpoint.parent / 'run_config.json').read_text(encoding='utf-8'))
    manifest = run['args']['val_manifest']
    if digest(manifest) != record['contract']['val_manifest_sha256']:
        raise ValueError('Historical validation manifest changed')
    hw = tuple(contract['image_hw'])
    dataset = WHUOMVSDataset(contract['val_root'], manifest, 'val', False, hw, 3)
    ref = history['splits']['val']
    if [s['sample_id'] for s in dataset.samples] != ref['sample_ids']:
        raise ValueError('Validation IDs differ')
    args.output.mkdir(parents=True, exist_ok=False)
    rows, previews = [], []
    for i, entry in enumerate(dataset.samples):
        batch = default_collate([dataset[i]])
        inputs = {k: v.to(args.device) for k, v in batch['inputs'].items()}
        result = model(inputs)
        # The target RGB is opened only after prediction; no EXR is needed.
        target = load_frame(dataset.root / entry['area'], entry['target'], False, hw)['rgb']
        target = torch.from_numpy(target.copy()).permute(2, 0, 1)[None].float() / 255
        mask = torch.ones((1, *hw), dtype=torch.bool)
        rgb, old = result['rgb'].cpu(), result['unweighted_rgb'].cpu()
        old_scores = scores(old, target, mask)
        def historical(name):
            row = ref['methods'][name]['samples'][i]
            if row['sample_id'] != entry['sample_id']:
                raise ValueError('Baseline row differs')
            return row['scores']['full']['psnr']
        original = historical('sweep 3-view learned')
        if abs(old_scores['psnr'] - original) > 0.01:
            raise ValueError('Unweighted control differs from historical result')
        filename = f'{i:04d}.png'
        prediction = to_image(rgb)
        prediction.save(args.output / filename)
        rows.append(dict(sample_id=entry['sample_id'], file=filename, fusion=scores(rgb, target, mask),
                         unweighted=old_scores, single_psnr=historical('BEV 1-view')))
        if i < 4:
            previews.append((entry['sample_id'], {'unweighted': to_image(old),
                             'depth weighted': prediction, 'target': to_image(target)}))
    means = {k: sum(r[k]['psnr'] for r in rows) / len(rows) for k in ('fusion', 'unweighted')}
    means['single'] = sum(r['single_psnr'] for r in rows) / len(rows)
    report = dict(mean_image_psnr=means, samples=rows, source_depth_sha256=digest(args.source_depth_checkpoint),
                  sweep_sha256=record['sha256'], manifest_sha256=digest(manifest),
                  source_depth_checkpoint=str(args.source_depth_checkpoint.resolve()), sweep_checkpoint=str(checkpoint),
                  sigma_in_bins=2, weight_floor=0.05)
    (args.output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    preview(args.output / 'preview.png', previews, ['unweighted', 'depth weighted', 'target'], hw)
    print(means)


if __name__ == '__main__':
    main()
