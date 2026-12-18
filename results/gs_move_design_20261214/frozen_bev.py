"""Source-only bridge for the frozen WHU front end and Curve output gate.

    d = export_scene(load_inputs())          # three oblique images + cameras
    result = fuse(d, d['orig'])             # or pass the corrected Gaussian RGB

No training scripts or evaluation loaders are imported. The input convention
is OpenCV camera-to-world, with K already resized to the 96 x 192 image grid.
"""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np


HERE = Path(__file__).resolve().parent
REPLICA = HERE.parent / "gs_pair_rank_20261214" / "replica"
PROJECT = HERE.parents[1] / "skydiffusion-main"
DEFAULT_ROOT = Path(r"G:\datasets\WHU_OMVS\test\test")
HW = (96, 192)
SHAPES = {"images": (3, 3, *HW), "K": (3, 3, 3), "c2w": (3, 4, 4),
          "target_K": (3, 3), "target_c2w": (4, 4), "target_hw": (2,)}
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def load_inputs(index=0, manifest=REPLICA / "replica2.json", root=DEFAULT_ROOT):
    """Return only the unbatched input arrays. Never load depth or target RGB."""
    from bev.dataset import WHUOMVSDataset
    split = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))["split"]
    ds = WHUOMVSDataset(root, manifest, split, include_supervision=False,
                        image_hw=HW, num_views=3)
    return ds[index]["inputs"]


def _validate(inputs):
    if set(inputs) != set(SHAPES):
        raise ValueError("Expected just " + ", ".join(SHAPES))
    out = {}
    for k, shape in SHAPES.items():
        a = np.asarray(inputs[k])
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{k} must contain finite values with shape {shape}")
        if k == "target_hw" and tuple(a) != HW:
            raise ValueError("WHU target must be 96 x 192")
        if k == "images" and (a.min() < 0 or a.max() > 1):
            raise ValueError("Expected source RGB in [0, 1]")
        out[k] = np.array(a, dtype=np.int64 if k == "target_hw" else np.float32,
                          order="C", copy=True)
    return out


def _checked_file(name):
    paths = json.loads((REPLICA / "replica_checkpoints.json").read_bytes())
    path, digest = paths[name]
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Frozen {name} no longer matches the replica checkpoint record")
    return path


@lru_cache(maxsize=1)
def _blend(device):
    import torch
    from bev.output_blend_model import OutputBlendModel
    state = torch.load(_checked_file("blend"), map_location="cpu")
    # The constructors initialize weights before loading. Preserve the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        return OutputBlendModel.from_state(state).to(device).requires_grad_(False).eval()


@lru_cache(maxsize=1)
def _front_end(device):
    import torch
    from bev.depth_feature_inference import install_depth_feature_residual
    from bev.guided_voxel_gaussian import GuidedVoxelGaussian
    _checked_file("renderer")
    model = _blend(device)
    with torch.random.fork_rng(devices=[]):
        install_depth_feature_residual(model.guided, _checked_file("depth"), _checked_file("blend"))
        state = torch.load(_checked_file("gauss"), map_location="cpu")
        head = GuidedVoxelGaussian(**state["config"])
        head.load_state_dict(state["model"])
        model.with_guided_voxel_gaussian(head).to(device).requires_grad_(False).eval()
    return model


def _surface(inputs, guided, probabilities):
    """Expose the exact sorted target-kernel table, preserving the frozen renderer."""
    from bev.local_reliability import signals_from_probabilities
    head = guided.voxel_gaussian
    code = head._rasterize.__func__.__code__
    obs = {}

    def capture(frame, event, arg):
        if event == "return" and frame.f_code is code and arg is not None:
            for key in ("centers", "params", "rgb", "scales", "pixel", "splat",
                        "weights", "alpha", "z"):
                obs[key] = frame.f_locals[key].detach().cpu().numpy()

    # Mirrors the original replica cache exporter, restoring any existing profiler.
    previous = sys.getprofile()
    try:
        sys.setprofile(capture)
        sf, signals = signals_from_probabilities(inputs, guided, probabilities, return_surface=True)
    finally:
        sys.setprofile(previous)
    if int(sf["voxel_count"].item()) == 0:
        # The renderer bypasses _rasterize when no target sample is supported.
        obs = {k: np.empty((0, n), np.float32) for k, n in
               (("centers", 3), ("params", 11), ("rgb", 3), ("scales", 3))}
        obs.update({k: np.empty(0, np.int64) for k in ("pixel", "splat")})
        obs.update({k: np.empty(0, np.float32) for k in ("weights", "alpha", "z")})
    if len(obs.get("centers", ())) != int(sf["voxel_count"].item()):
        raise RuntimeError("Gaussian export failed to capture the frozen rasterization")
    return sf, signals, obs


def export_scene(inputs, device=None):
    """Build one unlabelled scene from six WHU-format arrays, with no batch axis."""
    import torch
    from bev.multiview import project_heights
    from bev.output_blend_model import support_weighted_predictions
    scene = _validate(inputs)
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = _front_end(device)
    g = model.guided
    heights, inside = [], []
    axis = g.sweep.height_values
    with torch.no_grad():
        batch = {k: torch.from_numpy(v)[None].to(device) for k, v in scene.items()}
        # Replicate WHU's collated (V,C,H,W) strides. A planar C-contiguous copy
        # changes CUDA kernels and introduces measurable differences in heights.
        batch["images"] = batch["images"][0].contiguous(memory_format=torch.channels_last)[None]
        for ids in ([0, 1], [0, 2], [1, 2], [0, 1, 2]):
            sub = {k: v[:, ids] if k in ("images", "K", "c2w") else v
                   for k, v in batch.items()}
            prob = g.source_probabilities(sub)
            original, logits, evidence, support = g.prepare(sub, prob)
            scores = logits + g.strength * evidence
            h = torch.where(support, (scores.softmax(1) * axis[None, :, None, None]).sum(1),
                            original)
            heights.append(h[0])
            inside.append(project_heights(sub, h[:, None])[1].all(1)[0, 0])
        # The last pass uses ABC. Both the rasterizer and confidence gate use it.
        sf, signals, obs = _surface(batch, g, prob)
        curve = support_weighted_predictions(model.single, batch)["support_ABC"]
        scene.update(obs)
        values = dict(h=torch.stack(heights), inside=torch.stack(inside).all(0),
                      bg=sf["guided_base"][0], orig=sf["rgb"][0], cost=scores[0],
                      axis=axis, prior=prob[0], depth_axis=g.depth.depth_values,
                      curve=curve[0], signals=signals[0])
        scene.update({k: v.cpu().numpy().copy() for k, v in values.items()})
    return scene


def fuse(d, rgb, device=None):
    """Blend one 3 x 96 x 192 Gaussian RGB image with the fixed Curve expert."""
    import torch
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arrays = [np.asarray(v, dtype=np.float32) for v in (d["curve"], rgb, d["signals"])]
    if any(a.shape != (3, *HW) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected finite 3 x 96 x 192 curve, Gaussian RGB and signals")
    model = _blend(device)
    with torch.no_grad():
        args = [torch.from_numpy(np.ascontiguousarray(a))[None].to(device) for a in arrays]
        return model.fuse_candidate(*args)["rgb"][0].cpu().numpy()
