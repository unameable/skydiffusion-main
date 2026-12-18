"""WHU-OMVS reader. Raw data stay untouched; root is supplied at runtime."""
import json
import os
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

AREA_SPLITS = {"area1": "train", "area4": "train", "area5": "train",
               "area6": "train", "area2": "val", "area3": "test"}


def safe_relative(name):
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or ":" in name:
        raise ValueError("Expected dataset-relative image path: " + name)
    return Path(*p.parts)


def read_camera(path):
    lines = [s.strip() for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if lines[0] != "Twc XrightYup":
        raise ValueError("Unsupported camera convention in " + str(path))
    T = np.array([list(map(float, s.split())) for s in lines[1:5]])
    K = np.array([list(map(float, s.split())) for s in lines[5:8]])
    if T.shape != (4, 4) or K.shape != (3, 3):
        raise ValueError("Invalid camera shape: " + str(path))
    if not np.isfinite(T).all() or not np.isfinite(K).all():
        raise ValueError("Nonfinite camera: " + str(path))
    if not np.allclose(T[3], [0, 0, 0, 1]) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid homogeneous camera or focal length")
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=2e-3):
        raise ValueError("Non-rigid camera rotation")
    if not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=2e-3):
        raise ValueError("Improper camera rotation")
    T[:3, :3] = T[:3, :3] @ np.diag([1, -1, -1])
    return K, T


def read_records(area_root):
    """Use relative names, ignoring author's obsolete absolute image_path.txt."""
    records = {}
    for line in (Path(area_root) / "info/image_info.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        w = line.split()
        image_id = int(w[0])
        if image_id in records:
            raise ValueError("Duplicate image ID")
        name = safe_relative(w[16]).as_posix()
        records[image_id] = {"id": image_id, "camera_id": int(w[1]), "name": name}
    return records


def load_frame(area_root, record, load_depth=True, image_hw=None):
    relative = safe_relative(record["name"])
    base = Path(area_root)
    with Image.open(base / "images" / relative) as im:
        rgb = np.asarray(im.convert("RGB"))
    K, T = read_camera(base / "cams" / relative.with_suffix(".txt"))
    old_hw = rgb.shape[:2]
    depth = None
    if load_depth:
        import cv2
        path = base / "depths" / relative.with_suffix(".exr")
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape != old_hw:
            raise ValueError("Unreadable/mismatched depth: " + str(path))
        depth = depth.astype(np.float32)
    if image_hw is not None and tuple(image_hw) != old_hw:
        from .geometry import resize_intrinsics
        h, w = map(int, image_hw)
        if h <= 0 or w <= 0:
            raise ValueError("Image size must be positive")
        rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
        K = resize_intrinsics(K, old_hw, (h, w))
        if depth is not None:
            # Nearest pixel-centre sampling avoids blending surfaces or NaNs.
            yy = np.minimum(((np.arange(h) + .5) * old_hw[0] / h).astype(int), old_hw[0] - 1)
            xx = np.minimum(((np.arange(w) + .5) * old_hw[1] / w).astype(int), old_hw[1] - 1)
            depth = depth[yy[:, None], xx[None, :]]
    result = {"rgb": rgb, "K": K, "c2w": T}
    if depth is not None:
        mask = np.isfinite(depth) & (depth > 0)
        result.update(depth=np.where(mask, depth, 0), depth_valid=mask)
    return result


class WHUOMVSDataset:
    """Return separate inputs/supervision dictionaries of collatable arrays.

    images: V,3,H,W float32 [0,1]; K: V,3,3; c2w: V,4,4.
    Depth and target RGB are supervision only. include_supervision=False
    performs no target RGB / EXR reads, requiring only target camera geometry.
    Default PyTorch collate supports equal view counts and image sizes.
    """
    def __init__(self, root, manifest, split, include_supervision=True, image_hw=None, num_views=None):
        self.root = Path(root)
        self.spec = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
        if self.spec.get("schema_version") != 1:
            raise ValueError("Unsupported manifest schema")
        if self.spec.get("split") != split:
            raise ValueError("Requested split does not match manifest")
        self.samples = self.spec["samples"]
        if not self.samples:
            raise ValueError("Empty manifest")
        self.include_supervision = include_supervision
        self.image_hw = image_hw
        self.num_views = num_views
        if num_views is not None and num_views < 1:
            raise ValueError('num_views must be positive')
        for sample in self.samples:
            if AREA_SPLITS.get(sample["area"]) != split:
                raise ValueError("Area/split mismatch: " + sample["area"])
            sources, target = sample["sources"], sample["target"]
            if num_views is not None and len(sources) < num_views:
                raise ValueError('Not enough source views in manifest')
            if not sources or target["camera_id"] != 3:
                raise ValueError("Require sources and nadir target camera 3")
            names = [s["name"] for s in sources]
            ids = [s["id"] for s in sources]
            if len(set(names)) != len(names) or len(set(ids)) != len(ids):
                raise ValueError("Duplicate source views")
            if target["name"] in names or target["id"] in ids or any(s["camera_id"] == 3 for s in sources):
                raise ValueError("Target/nadir leakage into source set")
            for rec in sources + [target]:
                safe_relative(rec["name"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        base = self.root / sample["area"]
        sources = sample['sources'] if self.num_views is None else sample['sources'][:self.num_views]
        frames = [load_frame(base, r, self.include_supervision, self.image_hw) for r in sources]
        target_rec = sample["target"]
        target_K, target_T = read_camera(base / "cams" / safe_relative(target_rec["name"]).with_suffix(".txt"))
        target_hw = tuple(sample["target_hw"])
        if self.image_hw is not None:
            from .geometry import resize_intrinsics
            target_K = resize_intrinsics(target_K, target_hw, self.image_hw)
            target_hw = tuple(self.image_hw)
        inputs = {
            "images": np.stack([f["rgb"].transpose(2, 0, 1) for f in frames]).astype(np.float32) / 255,
            "K": np.stack([f["K"] for f in frames]).astype(np.float32),
            "c2w": np.stack([f["c2w"] for f in frames]).astype(np.float32),
            "target_K": target_K.astype(np.float32), "target_c2w": target_T.astype(np.float32),
            "target_hw": np.array(target_hw, dtype=np.int64),
        }
        result = {"sample_id": sample["sample_id"], "inputs": inputs}
        if self.include_supervision:
            target = load_frame(base, target_rec, True, self.image_hw)
            if target["rgb"].shape[:2] != target_hw:
                raise ValueError("Manifest target dimensions do not match image")
            result["supervision"] = {
                "target_rgb": target["rgb"].transpose(2, 0, 1).astype(np.float32) / 255,
                "source_depth": np.stack([f["depth"] for f in frames]),
                "source_depth_valid": np.stack([f["depth_valid"] for f in frames]),
                "target_depth": target["depth"], "target_depth_valid": target["depth_valid"],
            }
        return result
