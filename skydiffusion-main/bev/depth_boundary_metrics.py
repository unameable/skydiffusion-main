"""Source camera-Z discontinuities on the evaluation grid, for scoring only."""
import numpy as np


DEPTH_JUMP = 8.0


def depth_boundary_mask(depth, valid):
    """Mark both pixels of each valid horizontal/vertical depth jump >= 8."""
    depth = np.asarray(depth, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if depth.ndim != 2 or valid.shape != depth.shape:
        raise ValueError("Expected one H x W depth map and matching validity mask")
    valid = valid & np.isfinite(depth) & (depth > 0)
    safe = np.where(valid, depth, 0.)
    horizontal = valid[:, 1:] & valid[:, :-1] & (np.abs(np.diff(safe, axis=1)) >= DEPTH_JUMP)
    vertical = valid[1:, :] & valid[:-1, :] & (np.abs(np.diff(safe, axis=0)) >= DEPTH_JUMP)
    boundary = np.zeros_like(valid)
    boundary[:, :-1] |= horizontal
    boundary[:, 1:] |= horizontal
    boundary[:-1, :] |= vertical
    boundary[1:, :] |= vertical
    return boundary


def absolute_error_metrics(errors):
    """Pool pixels before taking the mean, percentile or within-2 fraction."""
    return dict(valid_pixels=int(errors.size),
                mae=float(errors.mean(dtype=np.float64)) if errors.size else None,
                p90=float(np.percentile(errors, 90)) if errors.size else None,
                within_2=float((errors <= 2).mean()) if errors.size else None)


def boundary_breakdown(errors, on_boundary):
    return dict(boundary=absolute_error_metrics(errors[on_boundary]),
                non_boundary=absolute_error_metrics(errors[~on_boundary]))
