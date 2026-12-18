"""Export Guided depth on the camera rays of one WHU-OMVS reference image."""

import argparse
import os
from pathlib import Path

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

from bev.dataset import load_frame, read_records
from bev.depth_feature_inference import install_depth_feature_residual
from bev.height import target_directions
from bev.output_blend_model import OutputBlendModel


RUNS = Path(__file__).resolve().parent / 'training_runs'
CHECKPOINT = RUNS / 'five_panel_curve_20261126_112724' / 'support_output_blend.pt'
RESIDUAL = RUNS / 'depth_feature_residual_20261128_115952_011125' / 'dav2.pt'


def reference_views(image_path, view_count):
    images_dir = image_path.parents[1]
    if images_dir.name != 'images':
        raise ValueError('Expected a WHU-OMVS path such as area1/images/1/001_001.png.')
    area = images_dir.parent
    records = read_records(area)
    name = image_path.relative_to(images_dir).as_posix()
    reference = next((record for record in records.values() if record['name'] == name), None)
    if reference is None:
        raise ValueError(f'Image not listed in image_info.txt: {name}')

    with (area / 'info' / 'viewpair.txt').open(encoding='utf-8-sig') as pairs:
        for _ in range(int(next(pairs))):
            reference_id = int(next(pairs))
            row = next(pairs).split()
            if reference_id != reference['id']:
                continue
            if len(row) != 1 + 2 * int(row[0]):
                raise ValueError(f'Invalid view-pair data for {name}.')
            ranked = sorted(zip(row[1::2], row[2::2]), key=lambda pair: float(pair[1]), reverse=True)
            ids = list(dict.fromkeys(int(view) for view, _ in ranked if int(view) != reference_id))
            if len(ids) < view_count - 1:
                break
            return area, [reference] + [records[view] for view in ids[:view_count - 1]]
    raise ValueError(f'Not enough calibrated support views listed for {name}.')


@torch.inference_mode()
def predict_depth(image_path, checkpoint, residual, device, stage='scored', *, cost_visibility_checkpoint=None):
    state = torch.load(checkpoint, map_location='cpu')
    contract = state['contract']
    area, records = reference_views(image_path, contract['num_views'])
    frames = [load_frame(area, record, load_depth=False, image_hw=contract['image_hw'])
              for record in records]
    inputs = {
        'images': torch.from_numpy(np.stack([frame['rgb'] for frame in frames]))
        .permute(0, 3, 1, 2)[None].to(device=device, dtype=torch.float32) / 255,
        'K': torch.as_tensor(np.stack([frame['K'] for frame in frames]),
                             device=device, dtype=torch.float32)[None],
        'c2w': torch.as_tensor(np.stack([frame['c2w'] for frame in frames]),
                               device=device, dtype=torch.float32)[None],
    }
    guided = OutputBlendModel.from_state(state).guided.to(device)
    if residual is not None:
        install_depth_feature_residual(guided, residual, checkpoint)
    if cost_visibility_checkpoint is not None:
        from bev.visibility_inference import install_visibility_gate
        install_visibility_gate(guided.depth, cost_visibility_checkpoint)
    if stage == 'source':
        reference_depth = guided.depth(inputs)['depth'][:, :1]
    elif stage == 'scored':
        # Use the reference camera as the output grid while retaining the same three RGB inputs.
        h, w = contract['image_hw']
        inputs.update(target_K=inputs['K'][:, 0], target_c2w=inputs['c2w'][:, 0],
                      target_hw=torch.tensor([[h, w]], device=device))
        height = guided(inputs)['height']
        ray_z = target_directions(inputs, h, w)[:, 2]
        if (ray_z.abs() <= 1e-7).any():
            raise ValueError('A reference camera ray is parallel to the height planes.')
        reference_depth = ((height - inputs['target_c2w'][:, 2, 3, None, None]) / ray_z)[:, None]
    else:
        raise ValueError(f'Unknown depth stage: {stage}')
    with Image.open(image_path) as image:
        native_hw = (image.height, image.width)
    depth = interpolate(reference_depth, size=native_hw, mode='bilinear', align_corners=False)[0, 0]
    if not torch.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('The Guided branch returned invalid camera depth.')
    return depth.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Absolute path to the WHU-OMVS reference image.')
    parser.add_argument('-o', '--output', type=Path,
                        help='Output grayscale PNG or float32 TIFF in original depth units.')
    parser.add_argument('--base-only', action='store_true', help='Use Guided without the DAV2 feature residual.')
    parser.add_argument('--cost-visibility-checkpoint', type=Path,
                        help='Use calibrated visibility during fine-scale feature matching')
    parser.add_argument('--stage', choices=('scored', 'source'), default='scored',
                        help='Export the scored surface (default) or the intermediate source depth.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    if not args.image.is_absolute() or not args.image.is_file():
        parser.error('Provide an absolute path to an existing WHU-OMVS image.')
    output = args.output or args.image.with_name(f'{args.image.stem}_guided_{args.stage}_depth.png')
    if output.suffix.lower() not in ('.png', '.tiff', '.tif'):
        parser.error('Output must be a PNG or TIFF file.')
    if output.exists() and output.samefile(args.image):
        parser.error('The output path would overwrite the input image.')

    torch.set_num_threads(4)
    try:
        depth = predict_depth(args.image, CHECKPOINT, None if args.base_only else RESIDUAL, args.device,
                              args.stage, cost_visibility_checkpoint=args.cost_visibility_checkpoint)
        if output.suffix.lower() == '.png':
            nearest, farthest = depth.min(), depth.max()
            span = max(farthest - nearest, np.finfo(depth.dtype).eps)
            depth = np.rint((farthest - depth) * (255 / span)).astype(np.uint8)
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(depth).save(output)
    except (ImportError, KeyError, OSError, RuntimeError, StopIteration, ValueError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == '__main__':
    main()
