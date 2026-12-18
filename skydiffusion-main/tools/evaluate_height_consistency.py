"""Calibrate candidate height scoring on training images, then compare fixed area2 predictions."""
import argparse
import json
from pathlib import Path

from compare_bev_height import digest, preview, scores, to_image
import torch
from torch.utils.data import default_collate
from bev.dataset import WHUOMVSDataset, load_frame
from bev.height_consistency import DepthGuidedHeight


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def target_rgb(ds, record):
    array = load_frame(ds.root / record['area'], record['target'], False, ds.image_hw)['rgb']
    return torch.from_numpy(array.copy()).permute(2, 0, 1)[None].float() / 255


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--depth', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(4)
    history = json.loads(args.comparison.read_text(encoding='utf-8'))
    ref = history['checkpoints']['sweep 3-view learned']
    path = Path(ref['path'])
    if digest(path) != ref['sha256']:
        raise ValueError('Historical checkpoint differs')
    sweep = torch.load(path, map_location='cpu')
    depth = torch.load(args.depth, map_location='cpu')
    run = json.loads((path.parent / 'run_config.json').read_text(encoding='utf-8'))
    depth_run = json.loads((args.depth.parent / 'run_config.json').read_text(encoding='utf-8'))
    if depth_run['contract'] != depth['contract']:
        raise ValueError('Source-depth training contract differs')
    model = DepthGuidedHeight.from_states(sweep, depth).to(args.device).eval()
    contract = sweep['contract']
    hw = tuple(contract['image_hw'])
    mask = torch.ones((1, *hw), dtype=torch.bool)

    def dataset(split):
        manifest = run['args'][split + '_manifest']
        if digest(manifest) != contract[split + '_manifest_sha256']:
            raise ValueError('Changed ' + split + ' manifest')
        return WHUOMVSDataset(contract[split + '_root'], manifest, split, False, hw, 3)

    def inputs_at(ds, i):
        return {k: v.to(args.device) for k, v in default_collate([ds[i]])['inputs'].items()}

    train = dataset('train')
    training_ids = set(depth_run['sample_ids'])
    indices = [i for i in contract['train_indices'] if train.samples[i]['sample_id'] in training_ids]
    if len(indices) != len(training_ids) or not indices:
        raise ValueError('Cannot align depth training samples to sweep training manifest')
    args.output.mkdir(parents=True, exist_ok=False)
    calibration = {s: [] for s in (0., .5, 1., 2., 4., 8.)}
    for i in indices:
        inputs = inputs_at(train, i)
        prepared = model.prepare(inputs)
        target = target_rgb(train, train.samples[i])
        for strength, values in calibration.items():
            rgb = model.corrected(inputs, prepared, strength)['rgb'].cpu()
            values.append(scores(rgb, target, mask)['psnr'])
    means = {s: sum(v) / len(v) for s, v in calibration.items()}
    strength = max(means, key=means.get)
    model.strength = strength
    save_json(args.output / 'calibration.json', dict(strength=strength, train_mean_psnr=means,
              sample_ids=[train.samples[i]['sample_id'] for i in indices],
              depth_sha256=digest(args.depth), sweep_sha256=ref['sha256']))
    # Only inference weights and construction settings are needed by bev_predict.
    torch.save(dict(kind='depth_guided_height_v1', strength=strength, step=sweep['step'],
                    contract=contract,
                    sweep={k:sweep[k] for k in ('kind','contract','model')},
                    depth={k:depth[k] for k in ('kind','contract','model_config','model')}),
               args.output / 'calibrated.pt')
    print('Training means', means, 'selected', strength, flush=True)
    val = dataset('val')
    old = history['splits']['val']
    if [s['sample_id'] for s in val.samples] != old['sample_ids']:
        raise ValueError('Development sample IDs differ')
    rows, pictures = [], []
    for i, record in enumerate(val.samples):
        inputs = inputs_at(val, i)
        prepared = model.prepare(inputs)
        base = model.render(inputs, prepared[0])['rgb'].cpu()
        relaxed = model.corrected(inputs, prepared, 0.)['rgb'].cpu()
        final = model.corrected(inputs, prepared, strength)['rgb'].cpu()
        target = target_rgb(val, record)
        row = {k:scores(value, target, mask) for k,value in
               [('original',base),('single_view_candidates_allowed',relaxed),('corrected',final)]}
        published = old['methods']['sweep 3-view learned']['samples'][i]
        if abs(row['original']['psnr'] - published['scores']['full']['psnr']) > .01:
            raise ValueError('Historical unweighted control differs')
        row['single_bev_psnr'] = old['methods']['BEV 1-view']['samples'][i]['scores']['full']['psnr']
        name = f'{i:04d}.png'
        row.update(sample_id=record['sample_id'], file=name)
        rows.append(row)
        to_image(final).save(args.output / name)
        if i < 4 or record['sample_id'] in ('area2_1830','area2_2671'):
            pictures.append((record['sample_id'], {k:to_image(v) for k,v in
                             [('original',base),('depth guided',final),('target',target)]}))
    mean_psnr = {k:sum(r[k]['psnr'] for r in rows)/len(rows)
                 for k in ('original','single_view_candidates_allowed','corrected')}
    mean_psnr['single_bev'] = sum(r['single_bev_psnr'] for r in rows)/len(rows)
    save_json(args.output / 'comparison.json', dict(strength=strength, mean_image_psnr=mean_psnr,
              validation_manifest_sha256=contract['val_manifest_sha256'], samples=rows))
    preview(args.output/'preview.png', pictures, ['original','depth guided','target'], hw)
    print('Area2', mean_psnr)


if __name__ == '__main__':
    main()
