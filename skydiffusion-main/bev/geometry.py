"""OpenCV cameras: x right, y down, z forward; depth is camera Z.

This NumPy rasterizer is a diagnostic, not a differentiable training layer.
Units are inherited from the dataset, not assumed to be metres.
"""
import numpy as np


def resize_intrinsics(K, old_hw, new_hw):
    """Match pixel-centre aligned image resizing, including principal point."""
    sy, sx = np.asarray(new_hw, float) / np.asarray(old_hw, float)
    A = np.array([[sx, 0, (sx - 1) / 2],
                  [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return A @ K


def unproject(depth, K, c2w):
    valid = np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(valid)
    rays = np.linalg.solve(K, np.stack([x, y, np.ones(len(x))]))
    xyz = rays * depth[valid]
    return c2w[:3, :3] @ xyz + c2w[:3, 3, None], valid


def project_world(world, K, c2w):
    w2c = np.linalg.inv(c2w)
    xyz = w2c[:3, :3] @ world + w2c[:3, 3, None]
    q = K @ xyz
    uv = np.full((2, xyz.shape[1]), np.nan)
    valid = np.isfinite(xyz).all(axis=0) & (xyz[2] > 1e-8)
    uv[:, valid] = q[:2, valid] / q[2, valid]
    return uv, xyz[2], valid


def warp_rgb(rgb, depth, K, c2w, target_K, target_c2w, target_hw):
    """Nearest-pixel forward splat with z-buffer; no GT target is consulted."""
    world, valid_depth = unproject(depth, K, c2w)
    uv, z, positive = project_world(world, target_K, target_c2w)
    h, w = target_hw
    good = (positive & (uv[0] >= -0.5) & (uv[0] < w - 0.5)
            & (uv[1] >= -0.5) & (uv[1] < h - 0.5))
    xy = np.floor(uv[:, good] + 0.5).astype(np.int64)
    indices = xy[1] * w + xy[0]
    z = z[good]
    colors = rgb[valid_depth][good]
    order = np.argsort(z, kind="stable")
    _, first = np.unique(indices[order], return_index=True)
    pick = order[first]
    result = np.zeros((h * w, 3), dtype=rgb.dtype)
    zbuffer = np.full(h * w, np.inf)
    result[indices[pick]] = colors[pick]
    zbuffer[indices[pick]] = z[pick]
    return result.reshape(h, w, 3), zbuffer.reshape(h, w)


def fuse_projections(projections):
    """Select nearest surface across source projections; ties keep input order."""
    if not projections:
        raise ValueError("At least one projection is required")
    rgb = np.zeros_like(projections[0][0])
    depth = np.full_like(projections[0][1], np.inf)
    for color, z in projections:
        nearer = z < depth
        rgb[nearer], depth[nearer] = color[nearer], z[nearer]
    return rgb, depth


def projection_metrics(rgb, zbuffer, target_rgb, target_depth, tolerance):
    """Coverage is raster support, not visibility; GT only diagnoses results."""
    support = np.isfinite(zbuffer)
    valid = support & np.isfinite(target_depth) & (target_depth > 0)
    error = np.abs(zbuffer[valid] - target_depth[valid])
    agree = valid & (np.abs(zbuffer - target_depth) <= tolerance)
    return {
        "raster_coverage": float(support.mean()),
        "depth_compared_pixels": int(valid.sum()),
        "depth_abs_median": float(np.median(error)) if error.size else None,
        "depth_abs_p90": float(np.percentile(error, 90)) if error.size else None,
        "depth_agreement_fraction": float((error <= tolerance).mean()) if error.size else None,
        "depth_agreeing_coverage": float(agree.mean()),
        "rgb_mae_on_depth_agreeing_pixels": float(
            np.abs(rgb[agree].astype(float) - target_rgb[agree]).mean() / 255
        ) if agree.any() else None,
    }
