"""Retrain V6.4 correction heads on a newly trained front end.

Run from the project root:
    python retrain_heads.py --checkpoint RUN/front.pt --out RUN/heads --device cuda

Only the six camera / image arrays and ground-truth labels are read from
the original WHU cache. No predictions, pair features or old MLP weights
are reused. The discrete order-preserving moves require a separate fit.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT / "skydiffusion-main"),
                str(RESULTS / "gs_move_design_20261214"),
                str(RESULTS / "gs_up_refine_20261214")]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
import frozen_bev
import guard
import heads
import labels
import move_features
import predict
import rays
import risk_data
from geometry import D, OLD, SHIFTS, files, render, select


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def splits():
    parts, used = {}, set()
    for name in ("train", "holdout"):
        paths = files(name)
        records = json.loads((OLD / f"{name}_ids.json").read_bytes())
        if sorted(r["sample_id"] for r in records) != [p.stem for p in paths]:
            raise ValueError(f"Input cache disagrees with {name} manifest")
        ids = {(r["area"], f["id"]) for r in records for f in [r["target"], *r["sources"]]}
        if ids & used:
            raise ValueError("Frame shared by training and calibration")
        used.update(ids)
        for p in paths:
            label = p.with_name(p.stem + "_label.npz")
            if not label.is_file():
                raise FileNotFoundError(label)
        parts[name] = paths
    return parts["train"], parts["holdout"]


def regenerate(path, device):
    with np.load(path, allow_pickle=False) as source:
        inputs = {key: source[key] for key in frozen_bev.SHAPES}
    return frozen_bev.export_scene(inputs, device)


def collect(d, path):
    ids, pix = select(d)
    if not len(ids):
        return None
    raw, valid, x = move_features.extract(d, ids, pix, SHIFTS, paired=True)
    gt, ok = labels.truth(path)
    error, count = labels.local_mae(d, ids, gt, ok)
    keep = (count > 0) & valid[:, 1:].any(1)
    best = np.argmin(np.where(valid, error, np.inf), axis=1)
    # Representatives come from 2x2 blocks, one per native height grid cell.
    y, col = np.divmod(pix, rays.W)
    q = (y // 2, col // 2)
    with np.load(path.with_name(path.stem + "_label.npz")) as lab:
        sign = risk_data.real_labels(d["h"][:, q[0], q[1]], lab["gt"][q], lab["valid"][q])
    labeled = sign != 2
    result = dict(x=x[keep], valid=valid[keep],
                  gain=(error[keep, :1] - error[keep]).astype(np.float32),
                  best=np.sign(SHIFTS[best[keep]]), sign=sign[labeled],
                  real=raw[labeled, 0])

    # Match the archived risk_data.build_scene criterion, always recomputing
    # linked shifts for the new Gaussian centers and visibility order.
    extra = risk_data.double_rays(d)
    height = d["centers"][ids, 2].astype(float)
    origin = float(d["target_c2w"][2, 3])
    before_error = abs(height - gt[pix])
    pairs = []
    for direction in (-1, 1):
        ratio = 1 + direction * D / (750 - origin)
        shifted = origin + ratio * (height - origin)
        gap = before_error - abs(shifted - gt[pix])
        exact = before_error - abs(height + direction * D - gt[pix])
        use = ok[pix] & (abs(gap) >= .5) & (gap * exact > 0) & (shifted >= 700) & (shifted <= 850)
        if not use.any():
            continue
        masks = risk_data.linked(d, extra, ids[use], ratio)
        shifted_x = rays.features(d, ids[use], pix[use], ratio, masks)
        original = raw[use, 0]
        wins = gap[use] > 0
        pairs.append((np.where(wins[:, None], shifted_x, original),
                      np.where(wins[:, None], original, shifted_x),
                      direction * wins))
    if pairs:
        result.update({key: np.concatenate(group)
                       for key, group in zip(("good", "bad", "action"), zip(*pairs))})
    return result


def training_data(paths, device):
    rows = []
    for i, path in enumerate(paths, 1):
        row = collect(regenerate(path, device), path)
        if row is not None:
            rows.append(row)
        print(f"Rebuilt training scene {i}/{len(paths)} {path.stem}", flush=True)
    if not rows or not any("action" in row for row in rows):
        raise RuntimeError("No valid paired training examples on the rebuilt surfaces")
    data = {k: np.concatenate([r[k] for r in rows if k in r])
            for k in set().union(*(r.keys() for r in rows))}
    if any(not len(a) or not np.isfinite(a).all() for a in data.values()):
        raise RuntimeError("Empty or nonfinite inputs for a correction head")
    return data


def fit(data, out, steps):
    torch.manual_seed(heads.SEED)
    rng = np.random.default_rng(heads.SEED)
    risk, move = heads.Head(52), heads.Head(105)
    raw, good, bad, x, valid, gain = (torch.from_numpy(data[k])
                                     for k in ("real", "good", "bad", "x", "valid", "gain"))
    y = torch.from_numpy(data["sign"] != 0).float()
    risk.stats(raw)
    move.stats(x[:, 1:][valid[:, 1:]])
    groups = {k: [np.flatnonzero(data[k] == v) for v in (0, 1, -1)]
              for k in ("sign", "action", "best")}

    def draw(key, counts):
        # New surfaces can have no examples of one direction, especially in smoke tests.
        return np.concatenate([rng.choice(pool, n) for pool, n in zip(groups[key], counts) if len(pool)])

    with (out / "loss.csv").open("x", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(("head", "step", "loss"))
        for name, net, nsteps in zip(("risk", "gain"), (risk, move), steps):
            optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
            initial = [p.detach().clone() for p in net.parameters()]
            for step in range(1, nsteps + 1):
                if net is risk:
                    i, j = draw("sign", (64, 32, 32)), draw("action", (32, 16, 16))
                    swap = torch.from_numpy(rng.random(len(j)) < .5)
                    loss = heads.risk_loss(net, raw[i], y[i], good[j], bad[j], swap)
                else:
                    i = draw("best", (64, 64, 64))
                    loss = heads.gain_loss(net, x[i], valid[i], gain[i])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name} loss diverged")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                writer.writerow((name, step, loss.item()))
            if not all(torch.isfinite(p).all() and not torch.equal(p, old)
                       for p, old in zip(net.parameters(), initial)):
                raise RuntimeError(f"Invalid or unchanged parameter tensor in {name} head")
            print(f"Trained {name} head, {nsteps} updates, last loss {loss.item():.6f}", flush=True)
    # Save in the archived loader's format, never using its default destination.
    model = out / "bidirectional.npz"
    parameters = {f"{prefix}_{k}": v.numpy() for prefix, net in (("risk", risk), ("gain", move))
                  for k, v in net.state_dict().items()}
    with model.open("xb") as f:
        np.savez(f, shifts=SHIFTS, seed=heads.SEED, **parameters)
    bank = heads.load_heads(model)
    np.testing.assert_array_equal(bank[0].predict(raw[:16]), risk.predict(raw[:16]))
    np.testing.assert_array_equal(bank[1].predict(x[:16]), move.predict(x[:16]))
    return bank, {k: list(map(len, g)) for k, g in groups.items()}


def calibrate(paths, bank, device, out):
    grid = [0., .01, .025, .05, .1, .2, .4]
    rows = []
    moved = np.zeros(len(grid), dtype=int)
    for i, path in enumerate(paths, 1):
        d = regenerate(path, device)
        trials = predict.propose(d, bank)
        gt, ok = labels.truth(path)
        before = render(d, np.zeros(len(d["z"])))
        ok &= before["ids"].ravel() >= 0
        if not ok.any():
            raise ValueError(f"No valid calibration pixels at {path.stem}")
        def mae(frame):
            return float(np.abs(frame["height"].ravel()[ok] - gt[ok]).mean())
        errors = []
        for j, t in enumerate(grid):
            delta = predict.decide(d, trials, "seven", t)
            moved[j] += np.count_nonzero(delta)
            errors.append(mae(render(d, delta)))
        rows.append(dict(scene=path.stem, stay=mae(before), mae=errors))
        print(f"Calibrated {i}/{len(paths)} {path.stem}", flush=True)
    means = np.mean([r["mae"] for r in rows], axis=0)
    tau = grid[means.argmin()]
    # Check guard and RGB fusion on the last calibration example. Pass every
    # artifact explicitly to avoid the archived default threshold and weights.
    deltas, _ = guard.policies(d, trials, tau)
    corrected = render(d, deltas[3])
    image = frozen_bev.fuse(d, corrected["rgb"], device)
    if image.shape != (3, 96, 192) or not np.isfinite(image).all():
        raise RuntimeError("Invalid post-correction RGB")
    predict.png(out / "guard.png", image)
    return dict(tau=tau, grid=grid, mean=means.tolist(), moved=moved.tolist(),
                stay=float(np.mean([r["stay"] for r in rows])), scenes=rows,
                preview_scene=rows[-1]["scene"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Use two training scenes and one calibration scene")
    args = parser.parse_args()
    from train_v64 import load_for_inference
    train, holdout = splits()
    if args.smoke:
        train, holdout = train[1:3], holdout[:1]
    steps = (2, 2) if args.smoke else (400, 1200)
    digest = sha256(args.checkpoint)
    front = load_for_inference(args.checkpoint, args.device).eval().requires_grad_(False)
    # This CLI runs as its own process. Redirect both frozen bridge loaders so
    # scene export and fusion use exactly the same new checkpoint.
    frozen_bev._front_end = frozen_bev._blend = lambda device: front
    args.out.mkdir(parents=True, exist_ok=False)
    data = training_data(train, args.device)
    bank, counts = fit(data, args.out, steps)
    stamp = dict(sha256=sha256(args.out / "bidirectional.npz"), front_sha256=digest,
                 smoke=args.smoke)
    info = dict(**stamp, steps=steps, seed=heads.SEED, counts_zero_up_down=counts,
                train_ids=[p.stem for p in train], params=[sum(p.numel() for p in net.parameters()) for net in bank])
    (args.out / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    policy = calibrate(holdout, bank, args.device, args.out)
    (args.out / "policy.json").write_text(json.dumps(dict(**stamp, **policy), indent=2, allow_nan=False), encoding="utf-8")
    print(f"PASS: correction heads, calibrated tau={policy['tau']}, guard and fusion at {args.out}")


if __name__ == "__main__":
    main()
