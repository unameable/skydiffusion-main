"""Exercise all manifest entries through PyTorch DataLoader, without training."""
import argparse
import json
import os
import sys
from pathlib import Path

# Process-local sequential MKL avoids the duplicate Intel OpenMP runtime in
# the existing Windows NumPy/PyTorch environment; no unsafe duplicate-lib flag.
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    parser.add_argument('--height', type=int, default=192)
    parser.add_argument('--width', type=int, default=384)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = {}
    for supervised in [True, False]:
        dataset = WHUOMVSDataset(args.root, args.manifest, args.split,
                                include_supervision=supervised,
                                image_hw=(args.height, args.width))
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0, shuffle=False)
        seen = 0
        shapes = None
        for batch in loader:
            seen += len(batch['sample_id'])
            if shapes is None:
                shapes = {section: {key: list(value.shape) for key, value in batch[section].items()}
                          for section in ['inputs', 'supervision'] if section in batch}
            if ('supervision' in batch) != supervised:
                raise RuntimeError('Supervision separation failed')
            for section in ['inputs', 'supervision']:
                for name, tensor in batch.get(section, {}).items():
                    if not torch.isfinite(tensor).all():
                        raise RuntimeError('Nonfinite tensor: ' + name)
            images = batch['inputs']['images']
            if images.min() < 0 or images.max() > 1:
                raise RuntimeError('Unexpected image range')
        results['supervised' if supervised else 'inference'] = {'samples': seen, 'first_batch_shapes': shapes}
    payload = json.dumps(results, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload, encoding='utf-8')


if __name__ == '__main__':
    main()
