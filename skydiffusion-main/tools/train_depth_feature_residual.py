"""Train matched residual depth heads on source EXRs and evaluate the frozen WHU RGB pipeline."""
import argparse
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from compare_bev_height import digest
from depth_feature_metrics import evaluate
from diagnose_curve_tile_oracle import REFERENCE
from evaluate_height_consistency import save_json
from run_area3_final import RUNS
from run_local_reliability import SHA, SPLITS, TRAIN_ROOT
import torch
from torch.utils.data import default_collate
from bev.depth_feature_residual import DAV2Features, ResidualDepthHead
from bev.output_blend_model import OutputBlendModel
from bev.source_depth import source_depth_loss
from bev.source_depth_data import SourceDepthDataset


@torch.no_grad()
def cache_training_samples(ds, depth_model, extractor, folder, device):
    """Cache frozen matching evidence and ViT features once, in full precision on disk."""
    samples = []
    for i in range(len(ds)):
        batch = default_collate([ds[i]])
        inputs = {k:v.to(device) for k,v in batch['inputs'].items()}
        result = depth_model(inputs, return_matching=True)
        base = {k:result[k].cpu() for k in
                ('log_probabilities', 'matching_cost', 'coarse_log_prior', 'depth_values')}
        mono = extractor(inputs['images'], result['depth'].shape[-2:])
        path = folder / f'{i:04d}.pt'
        torch.save(dict(base=base, mono=mono.cpu(), labels=batch['supervision']), path)
        samples.append(path)
        if (i+1) % 8 == 0 or i+1 == len(ds):
            print(f'Cached {i+1}/{len(ds)} training scenes', flush=True)
    return samples


def train_heads(heads, samples, epochs, lr, seed, device):
    order = list(range(len(samples)))
    generator = random.Random(seed)
    optimizers = {k:torch.optim.AdamW(head.train().parameters(), lr=lr) for k,head in heads.items()}
    history = []
    for epoch in range(1, epochs+1):
        generator.shuffle(order)
        losses = {name:[] for name in heads}
        for i in order:
            data = torch.load(samples[i], map_location=device)
            for name, head in heads.items():
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                base = data['base']
                output = head(base, data['mono'] if name == 'dav2' else None)
                loss, _ = source_depth_loss(output, data['labels'], base['depth_values'])
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite {name} loss in epoch {epoch}, sample {i}')
                loss.backward()
                optimizer.step()
                losses[name].append(loss.item())
        row = dict(epoch=epoch, mean_train_loss={name:mean(v) for name,v in losses.items()})
        print(row, flush=True)
        history.append(row)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=RUNS.parent/'models'/'Depth-Anything-V2-Small-hf')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, help='New experiment directory')
    args = parser.parse_args()
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Expected positive --epochs and --lr')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable in this Python environment')
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    ref = json.loads((REFERENCE/'comparison.json').read_text(encoding='utf-8'))
    checkpoint = REFERENCE/ref['fused_checkpoint']
    train_manifest = SPLITS/'train_manifest.json'
    if digest(checkpoint) != ref['fused_sha256'] or digest(train_manifest) != SHA['train']:
        raise ValueError('Frozen baseline checkpoint or source training manifest changed')
    state = torch.load(checkpoint, map_location='cpu')
    model = OutputBlendModel.from_state(state).to(device)
    depth = model.guided.depth
    train = SourceDepthDataset(TRAIN_ROOT, train_manifest, 'train', state['contract']['image_hw'],
                               depth.config['feature_stride'], include_supervision=True)
    extractor = DAV2Features(args.model_dir).to(device).eval()
    bins = depth.depth_values.numel()
    heads = {k:ResidualDepthHead(bins, extractor.out_channels, k=='dav2').to(device)
             for k in ('matching', 'dav2')}
    heads['dav2'].load_state_dict(heads['matching'].state_dict())
    meta = dict(kind='depth_feature_residual_v1', depth_bins=bins, mono_channels=extractor.out_channels,
                base_sha256=ref['fused_sha256'], dav2_sha256=digest(args.model_dir/'model.safetensors'),
                model_dir=str(args.model_dir.resolve()))
    out = args.output or RUNS/('depth_feature_residual_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('Output:', out.resolve(), flush=True)
    save_json(out/'run_config.json', dict(**meta, base_checkpoint=str(checkpoint.resolve()),
              train_manifest_sha256=SHA['train'], train_sample_ids=[r['sample_id'] for r in train.samples],
              epochs=args.epochs, learning_rate=args.lr, seed=args.seed, device=str(device),
              steps_per_head=len(train)*args.epochs, trainable_params=sum(p.numel() for p in heads['dav2'].parameters())))
    evaluate(model, heads, extractor, device, out, verify_initial=True)
    with TemporaryDirectory(dir=out, prefix='train_features_') as tmp:
        samples = cache_training_samples(train, depth, extractor, Path(tmp), device)
        history = train_heads(heads, samples, args.epochs, args.lr, args.seed, device)
    for name, head in heads.items():
        torch.save(dict(**meta, mode=name, model=head.state_dict()), out/(name+'.pt'))
    save_json(out/'training.json', history)
    evaluate(model, heads, extractor, device, out)
    print('Report:', (out/'comparison.json').resolve(), flush=True)


if __name__ == '__main__':
    main()
