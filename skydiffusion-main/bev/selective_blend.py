"""Use the previous local blend only where expected single-view error is lower."""
import math

import torch

from .local_reliability import _smooth_tiles


def apply_selective(config, guided, local, advantage, tile_size=8):
    """Advantage is predicted tile MSE(single) minus MSE(guided). No target is required."""
    mode = config['mode']
    if mode == 'guided':
        return guided, torch.zeros_like(guided[:, :1])
    if mode == 'previous_local':
        return local, torch.ones_like(guided[:, :1])
    if mode != 'selective':
        raise ValueError(f'Unknown blend mode: {mode}')
    start, width = config['start'], config['width']
    if not (math.isfinite(start) and start >= 0 and math.isfinite(width) and width > 0):
        raise ValueError('Invalid transition in predicted MSE units')
    confidence = -_smooth_tiles(advantage, tile_size, guided.shape[-2:])
    t = ((confidence - start) / width).clamp(0., 1.)
    activation = t.square() * (3. - 2. * t)
    return torch.lerp(guided, local, activation), activation


def fit_selective(guided, local, advantage, target, tile_size=8):
    """Calibrate on training images by equally weighted per-image PSNR, RGB in [0,1]."""
    if guided.shape != target.shape or guided.shape != local.shape or guided.ndim != 4:
        raise ValueError('Expected aligned B,C,H,W predictions and targets')
    expected = (guided.shape[0], 1, math.ceil(guided.shape[2]/tile_size),
                math.ceil(guided.shape[3]/tile_size))
    if advantage.shape != expected or not guided.shape[0]:
        raise ValueError('Tile predictions do not match training images')
    policies = [{'mode':'guided'}, {'mode':'previous_local'}]
    policies.extend({'mode':'selective', 'start':start, 'width':width}
                    for start in (0., .001, .003) for width in (.002, .006, .015))
    results = []
    for policy in policies:
        rgb, _ = apply_selective(policy, guided, local, advantage, tile_size)
        mse = (rgb-target).square().mean(dim=(1,2,3)).clamp_min(1e-12)
        score = (-10 * mse.log10()).mean().item()
        if not math.isfinite(score):
            raise ValueError('Nonfinite calibration score')
        results.append(dict(policy=policy, mean_image_psnr=score))
    best = lambda rows: max(rows, key=lambda r:r['mean_image_psnr'])['policy']
    return dict(selected=best(results), best_selective=best(results[2:]), candidates=results)
