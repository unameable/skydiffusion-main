"""Run a matched V6.4 front end, seven-position heads and upward check.

    python predict_v64.py --run RUN --index 0 --out RUN/prediction
"""
import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent


def digest(path):
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def resolve_run(run):
    front = run / "front.pt"
    weights = run / "heads" / "bidirectional.npz"
    policy = json.loads((weights.parent / "policy.json").read_bytes())
    for path, key in ((front, "front_sha256"), (weights, "sha256")):
        if digest(path) != policy[key]:
            raise ValueError(f"Checkpoint does not match heads/policy.json: {path}")
    tau = float(policy["tau"])
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("Invalid calibrated threshold in heads/policy.json")
    return front, weights, tau


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Training directory containing front.pt and heads/")
    parser.add_argument("--out", type=Path, required=True, help="New directory for stay.png, seven.png, guard.png and output.npz")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index", type=int, default=0, help="Index in the WHU replica2 split (default 0)")
    source.add_argument("--inputs", type=Path, help="NPZ with unbatched images, K, c2w, target_K, target_c2w and target_hw")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Choose a new output path: {args.out}")
    if args.index < 0:
        parser.error("--index must be nonnegative")
    front, weights, tau = resolve_run(args.run)

    sys.path[:0] = [str(ROOT / "results" / "gs_up_refine_20261214"),
                    str(ROOT / "skydiffusion-main")]
    # guard imports common, which sets the numerical environment and locates
    # the archived geometry, head definitions and source-only WHU loader.
    import guard
    import frozen_bev
    import heads
    import numpy as np
    from train_v64 import load_for_inference

    if args.inputs is None:
        inputs = frozen_bev.load_inputs(index=args.index)
    else:
        with np.load(args.inputs, allow_pickle=False) as data:
            inputs = {key: data[key] for key in frozen_bev.SHAPES}
    model = load_for_inference(front, args.device).eval().requires_grad_(False)
    bank = heads.load_heads(weights)

    # Bind the archived inference routine to this run for both geometry and
    # final fusion. Restore all original loaders, including on an exception.
    def current_model(device):
        return model

    with patch.multiple(frozen_bev, _front_end=current_model, _blend=current_model), \
            patch.multiple(guard, load_heads=lambda: bank, threshold=lambda: tau,
                           fuse=partial(frozen_bev.fuse, device=args.device)):
        scene = frozen_bev.export_scene(inputs, args.device)
        guard.infer(scene, args.out)
    print(f"V6.4 prediction: {args.out / 'guard.png'}")


if __name__ == "__main__":
    main()
