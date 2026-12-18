"""Paired evaluation of the frozen old and new RGB blends on the existing area3 set."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from run_area3_final import MANIFEST, MANIFEST_SHA, ROOT, RUNS
from compare_bev_height import digest, preview, scores, to_image
from evaluate_height_consistency import save_json, target_rgb
from bev.dataset import WHUOMVSDataset
from bev.output_blend_model import OutputBlendModel
import torch
from torch.utils.data import default_collate


CHECKPOINT = RUNS / 'output_blend_20261121_192400_090022' / 'output_blend.pt'
CHECKPOINT_SHA = 'cd147b9a1cc8f6ea8376d42b0c4375ef758e0d32b25f066845481a659628d509'
REFERENCE = RUNS / 'area3_final_20261120_231841_365628' / 'comparison.json'


def load_fixed_model(device):
    if digest(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError(f'Expected the frozen development checkpoint at {CHECKPOINT}')
    state = torch.load(CHECKPOINT, map_location='cpu')
    return OutputBlendModel.from_state(state).to(device)


@torch.inference_mode()
def evaluate(ds, model, device, out):
    out.mkdir(parents=True, exist_ok=False)
    mask = torch.ones((1, *ds.image_hw), dtype=torch.bool)
    rows = []
    for index, record in enumerate(ds.samples):
        sid = record['sample_id']
        inputs = {key: value.to(device) for key, value in default_collate([ds[index]])['inputs'].items()}
        pred = model(inputs, return_candidates=True)
        rgb = {key: pred[key].cpu() for key in ('single', 'guided', 'previous_local')}
        rgb['output_blend'] = pred['rgb'].cpu()
        weight = pred['local_weight'].cpu()
        target = target_rgb(ds, record)
        metrics = {key: scores(image, target, mask) for key, image in rgb.items()}
        delta = metrics['output_blend']['psnr'] - metrics['previous_local']['psnr']
        rows.append(dict(sample_id=sid, scores=metrics, delta_vs_previous_db=delta,
                         mean_previous_local_weight=weight.mean().item()))
        panels = {key: to_image(image) for key, image in rgb.items()}
        panels['output_blend'].save(out / f'{sid}.png')
        panels['target'] = to_image(target)
        panels['previous_local_weight'] = to_image(weight.expand_as(target))
        preview(out / f'{sid}_comparison.png', [(sid, panels)], list(panels), ds.image_hw)
        print(f'{index + 1}/{len(ds)} {sid}: {delta:+.3f} dB vs previous', flush=True)
    return rows


def summarize(rows):
    means = {key: mean(row['scores'][key]['psnr'] for row in rows) for key in rows[0]['scores']}
    deltas = [row['delta_vs_previous_db'] for row in rows]
    return dict(sample_count=len(rows), mean_image_psnr=means, output_minus_previous_db=mean(deltas),
                output_minus_single_db=means['output_blend'] - means['single'],
                wins_vs_previous=sum(d > 0 for d in deltas), losses_vs_previous=sum(d < 0 for d in deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if digest(MANIFEST) != MANIFEST_SHA:
        raise ValueError('The fixed area3 manifest has changed')
    ds = WHUOMVSDataset(ROOT, MANIFEST, 'test', include_supervision=False, image_hw=(96, 192), num_views=3)
    model = load_fixed_model(args.device)
    previous = json.loads(REFERENCE.read_text(encoding='utf-8'))
    if previous['manifest_sha256'] != MANIFEST_SHA or (
        [r['sample_id'] for r in previous['samples']] != [r['sample_id'] for r in ds.samples]
    ):
        raise ValueError('The historical report uses a different evaluation set')
    out = args.output or RUNS / ('area3_output_blend_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    rows = evaluate(ds, model, args.device, out)
    summary = summarize(rows)
    # Expose any numerical drift from the earlier single/guided evaluation.
    baseline_drift = {key: max(abs(row['scores'][key]['psnr'] - ref['scores'][key]['psnr'])
                               for row, ref in zip(rows, previous['samples'])) for key in ('single', 'guided')}
    summary.update(device=args.device, manifest_sha256=MANIFEST_SHA, checkpoint_sha256=CHECKPOINT_SHA,
                   historical_baseline_max_abs_delta_db=baseline_drift)
    save_json(out / 'comparison.json', dict(**summary, samples=rows))
    save_json(out / 'summary.json', summary)
    print('Mean full-image PSNR:', summary['mean_image_psnr'])
    print(f"Output minus previous: {summary['output_minus_previous_db']:+.4f} dB")
    print('Results saved to:', out)


if __name__ == '__main__':
    main()
