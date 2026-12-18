"""Evaluate the three frozen models on the preselected area3 sample manifest."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from compare_bev_height import digest, preview, scores, to_image
from compare_bev_multiview import first_view
from evaluate_height_consistency import target_rgb
from bev.baseline import SingleViewBEV
from bev.dataset import WHUOMVSDataset
from bev.height_consistency import DepthGuidedHeight
from bev.multiview import MultiViewHeightWarp
import torch
from torch.utils.data import default_collate


PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / 'training_runs'
ROOT = Path(r'G:\datasets\WHU_OMVS\test\test')
MANIFEST = PROJECT / 'data_splits/area3_final_20/manifest.json'
MANIFEST_SHA = '7258e8d95712d7e4693ec0e3d2d3c895c0a436bfaeb50d75fe2d17a3a5d79f12'
WEIGHTS = {
    'single': ('bev_train64_2000_20261105/last.pt', '9d4767817adbf45846468905710af8fec2fd4baf9d07b6598e81137df2e94b16'),
    'three': ('bev_mv3_20261105/last.pt', 'effec07c20c0f6354ec0b95375dbacea3aef4a4db440b698c3ddc564885095bb'),
    'guided': ('height_consistency_area2_20261120/calibrated.pt', '4457728083485ea93f47a369d3a4b086884448f30642ec5f1b9389a09970c9ed'),
}


def load_models(device):
    models = {}
    for name, (relative, expected) in WEIGHTS.items():
        path = RUNS / relative
        if digest(path) != expected:
            raise ValueError(f'Frozen checkpoint changed: {path}')
        state = torch.load(path, map_location='cpu')
        if name == 'guided':
            model = DepthGuidedHeight.from_states(state['sweep'], state['depth'])
            model.strength = state['strength']
            if model.strength != 8:
                raise ValueError('Expected frozen strength 8')
        else:
            cls = SingleViewBEV if name == 'single' else MultiViewHeightWarp
            model = cls(**state['contract']['model'])
            model.load_state_dict(state['model'])
        models[name] = model.eval().to(device)
    return models


@torch.inference_mode()
def evaluate(dataset, models, device, out):
    out.mkdir(parents=True, exist_ok=False)
    mask = torch.ones((1, *dataset.image_hw), dtype=torch.bool)
    rows = []
    for i, record in enumerate(dataset.samples):
        inputs = {k: v.to(device) for k, v in default_collate([dataset[i]])['inputs'].items()}
        pred = {name: model(first_view(inputs) if name == 'single' else inputs)['rgb'].cpu()
                for name, model in models.items()}
        target = target_rgb(dataset, record)
        metrics = {name: scores(rgb, target, mask) for name, rgb in pred.items()}
        sid = record['sample_id']
        folder = out / sid
        folder.mkdir()
        images = {k: to_image(rgb) for k, rgb in dict(**pred, target=target).items()}
        for name, im in images.items():
            im.save(folder / (name + '.png'))
        preview(folder / 'comparison.png', [(sid, images)], list(images), dataset.image_hw)
        rows.append(dict(sample_id=sid, scores=metrics, comparison=f'{sid}/comparison.png'))
        print(f'{i+1}/{len(dataset)} {sid}', flush=True)
    means = {k: mean(r['scores'][k]['psnr'] for r in rows) for k in models}
    wins = {k: sum(r['scores']['guided']['psnr'] > r['scores'][k]['psnr'] for r in rows)
            for k in ('single', 'three')}
    return dict(mean_image_psnr=means, guided_wins=wins, sample_count=len(rows), samples=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    torch.set_num_threads(4)
    if digest(MANIFEST) != MANIFEST_SHA:
        raise ValueError('Final test manifest changed')
    dataset = WHUOMVSDataset(ROOT, MANIFEST, 'test', False, (96, 192), 3)
    models = load_models(args.device)
    out = RUNS / ('area3_final_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    print(f'Device: {args.device}; results: {out}', flush=True)
    report = evaluate(dataset, models, args.device, out)
    report.update(manifest_sha256=MANIFEST_SHA, checkpoints=WEIGHTS, strength=8, device=args.device)
    (out/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('Mean full-image PSNR:', report['mean_image_psnr'])
    print('Guided wins:', report['guided_wins'])
    print('Results saved to:', out)


if __name__ == '__main__':
    main()
