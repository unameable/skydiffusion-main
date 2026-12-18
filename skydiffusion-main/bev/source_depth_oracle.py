"""Source-depth substitution for offline paired evaluation of the frozen guided model."""
import torch


def oracle_source_probabilities(predicted, depths, source_z, source_valid):
    """Encode measured camera Z on the same feature grid and bins as the prediction.

    predicted is B,V,D,H,W, depths is D, and both source maps are B,V,H,W.
    Return the hybrid distribution and the mask of measured pixels used.
    Where a measurement is invalid or outside the bin range, preserve all
    original probabilities so that both evaluation arms have identical inputs there.
    """
    if predicted.ndim != 5 or not predicted.is_floating_point():
        raise ValueError('Expected floating B,V,D,H,W probabilities')
    b, v, bins, h, w = predicted.shape
    if bins < 2 or depths.shape != (bins,):
        raise ValueError('Expected one camera-Z centre for each depth bin')
    if source_z.shape != (b, v, h, w) or source_valid.shape != source_z.shape:
        raise ValueError('Source depths and mask must match the prediction grid')
    if source_valid.dtype != torch.bool:
        raise ValueError('Source validity must be a boolean mask')
    if not (torch.isfinite(depths).all() and (depths[1:] > depths[:-1]).all()):
        raise ValueError('Depth bin centres must be finite and strictly increasing')

    used = (source_valid & torch.isfinite(source_z) & (source_z > 0)
            & (source_z >= depths[0]) & (source_z <= depths[-1]))
    safe_z = torch.where(used, source_z, depths[0])
    upper = torch.searchsorted(depths, safe_z.contiguous()).clamp(1, bins - 1)
    lower = upper - 1
    fraction = ((safe_z - depths[lower]) / (depths[upper] - depths[lower])).to(predicted.dtype)
    measured = torch.zeros_like(predicted)
    measured.scatter_(2, lower.unsqueeze(2), (1 - fraction).unsqueeze(2))
    measured.scatter_(2, upper.unsqueeze(2), fraction.unsqueeze(2))
    return torch.where(used.unsqueeze(2), measured, predicted), used
