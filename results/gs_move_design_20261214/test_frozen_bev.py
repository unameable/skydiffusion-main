"""One-scene integration check. Run explicitly with the WHU project Python."""
import json
import sys
from unittest.mock import patch

import frozen_bev as b
import numpy as np


def check():
    import torch
    from bev import dataset
    from geometry import render

    manifest = json.loads((b.REPLICA / "replica2.json").read_bytes())
    item = manifest["samples"][0]
    name = "replica2/" + item["sample_id"] + ".npz"
    # Verify that only A, B and C were decoded and none requested depth.
    with patch.object(dataset, "load_frame", wraps=dataset.load_frame) as reader:
        inputs = b.load_inputs()
    assert [call.args[1]["id"] for call in reader.call_args_list] == [
        record["id"] for record in item["sources"][:3]]
    assert all(call.args[2] is False for call in reader.call_args_list)
    cwd, profile, grads = b.Path.cwd(), sys.getprofile(), torch.is_grad_enabled()
    live = b.export_scene(inputs)
    assert (b.Path.cwd(), sys.getprofile(), torch.is_grad_enabled()) == (cwd, profile, grads)
    result = {"sample": item["sample_id"], "gaussians": len(live["centers"])}
    with np.load(b.REPLICA / "cache" / name, allow_pickle=False) as f:
        original = {k: f[k] for k in f.files}
    assert set(live) == set(original)
    for key in b.SHAPES:
        np.testing.assert_array_equal(live[key], original[key])
    for key in ("prior", "h", "curve", "signals", "orig"):
        result[key + "_max_delta"] = float(np.abs(live[key] - original[key]).max())
    # CUDA reductions in the voxel encoder can perturb kernel boundaries.
    np.testing.assert_allclose(live["h"], original["h"], atol=1e-3, rtol=0.)
    np.testing.assert_allclose(live["prior"], original["prior"], atol=1e-5, rtol=0.)
    assert len(live["centers"]) == len(original["centers"])
    live_rgb = render(live, np.zeros(len(live["centers"])))["rgb"]
    np.testing.assert_allclose(live_rgb, live["orig"], atol=1e-5, rtol=0.)
    fresh = b.fuse(live, live_rgb)
    with np.load(b.REPLICA / "render" / name, allow_pickle=False) as f:
        for method in ("fixed", "risk_L"):
            i = f["index"][list(f["methods"]).index(method)]
            delta = np.where(f["masks"][i], -3.125, 0.)
            rgb = render(original, delta)["rgb"]
            out = b.fuse(original, rgb)
            ref = f["final"][i]
            np.testing.assert_allclose(out, ref, atol=1e-6, rtol=0.)
            result["cached_" + method + "_fusion_max_delta"] = float(np.abs(out - ref).max())
            if method == "fixed":
                result["live_fusion_max_delta"] = float(np.abs(fresh - ref).max())
                result["live_fusion_mean_abs_delta"] = float(np.abs(fresh - ref).mean())
                assert result["live_fusion_mean_abs_delta"] < 1e-4
    return result


if __name__ == "__main__":
    import torch
    torch.set_num_threads(3)
    print(json.dumps(check(), indent=2))
