"""Analytic geometry and data-boundary checks, no downloaded dataset required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.dataset import WHUOMVSDataset, read_camera, safe_relative, load_frame
from bev.geometry import resize_intrinsics, warp_rgb, fuse_projections, projection_metrics


class GeometryTests(unittest.TestCase):
    def test_identity_projection_with_invalid_depth(self):
        rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        d = np.ones((3, 4)) * 2
        d[0, 0], d[0, 1], d[0, 2] = np.nan, 0, -1
        color, z = warp_rgb(rgb, d, np.eye(3), np.eye(4), np.eye(3), np.eye(4), (3, 4))
        valid = np.isfinite(d) & (d > 0)
        np.testing.assert_array_equal(color[valid], rgb[valid])
        np.testing.assert_array_equal(np.isfinite(z), valid)

    def test_translation_known_pixel_shift_and_behind_camera(self):
        rgb = np.full((2, 4, 3), 128, np.uint8)
        K = np.diag([2., 2., 1.])
        target = np.eye(4)
        target[0, 3] = 1  # at z=2, shift one pixel to the left
        _, z = warp_rgb(rgb, np.full((2, 4), 2.), K, np.eye(4), K, target, (2, 4))
        self.assertTrue(np.isfinite(z[:, :3]).all())
        self.assertTrue(np.isinf(z[:, 3]).all())
        target[2, 3] = 3
        _, z = warp_rgb(rgb, np.full((2, 4), 2.), K, np.eye(4), K, target, (2, 4))
        self.assertTrue(np.isinf(z).all())

    def test_nearest_surface_wins_within_and_across_sources(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0]]], np.uint8)
        K = np.diag([100., 100., 1.])
        color, z = warp_rgb(rgb, np.array([[4., 2.]]), K, np.eye(4), np.eye(3), np.eye(4), (1, 1))
        np.testing.assert_array_equal(color[0, 0], [0, 255, 0])
        self.assertEqual(z[0, 0], 2)
        other = (np.full((1, 1, 3), 77, np.uint8), np.array([[1.]]))
        fused, depth = fuse_projections([(color, z), other])
        self.assertEqual(depth[0, 0], 1)
        np.testing.assert_array_equal(fused, other[0])

    def test_resize_preserves_pixel_center_ray(self):
        K = np.array([[100., 0, 10], [0, 80, 8], [0, 0, 1]])
        newK = resize_intrinsics(K, (20, 40), (10, 10))
        old_pixel = np.array([12., 6., 1.])
        new_pixel = np.array([.25 * (12 + .5) - .5, .5 * (6 + .5) - .5, 1])
        np.testing.assert_allclose(np.linalg.solve(K, old_pixel), np.linalg.solve(newK, new_pixel))

    def test_metrics_separate_support_from_depth_agreement(self):
        rgb = np.zeros((1, 3, 3), np.uint8)
        m = projection_metrics(rgb, np.array([[2., 8., np.inf]]), rgb, np.array([[2., 2., 2.]]), .1)
        self.assertAlmostEqual(m["raster_coverage"], 2 / 3)
        self.assertAlmostEqual(m["depth_agreeing_coverage"], 1 / 3)
        self.assertEqual(m["depth_agreement_fraction"], .5)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Original upward-y/backward-z camera produces identity OpenCV c2w.
        text = "Twc XrightYup\n1 0 0 0\n0 -1 0 0\n0 0 -1 0\n0 0 0 1\n\n2 0 1\n0 2 1\n0 0 1\n\n1 10 .1\n"
        for camera in [1, 3]:
            p = self.root / "area2/cams" / str(camera)
            p.mkdir(parents=True)
            (p / "a.txt").write_text(text)
        p = self.root / "area2/images/1"
        p.mkdir(parents=True)
        Image.fromarray(np.full((4, 6, 3), 128, np.uint8)).save(p / "a.png")
        # Intentionally omit ALL EXRs and target RGB: inference must not read them.
        self.spec = {"schema_version": 1, "split": "val", "samples": [{
            "sample_id": "sample", "area": "area2", "target_hw": [4, 6],
            "target": {"id": 3, "camera_id": 3, "name": "3/a.png"},
            "sources": [{"id": 1, "camera_id": 1, "name": "1/a.png"}]}]}
        self.path = self.root / "manifest.json"

    def tearDown(self):
        self.temp.cleanup()

    def dataset(self, **kwargs):
        self.path.write_text(json.dumps(self.spec))
        return WHUOMVSDataset(self.root, self.path, split="val", **kwargs)

    def test_inference_has_no_gt_dependency_and_correct_resize(self):
        sample = self.dataset(include_supervision=False, image_hw=(2, 3))[0]
        self.assertNotIn("supervision", sample)
        inputs = sample["inputs"]
        self.assertEqual(inputs["images"].shape, (1, 3, 2, 3))
        np.testing.assert_allclose(inputs["images"], 128 / 255)
        np.testing.assert_allclose(inputs["c2w"][0], np.eye(4))
        self.assertEqual(inputs["target_K"][0, 2], .25)

    def test_target_leakage_and_split_errors(self):
        self.spec["samples"][0]["sources"].append(self.spec["samples"][0]["target"])
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.dataset()
        self.spec["samples"][0]["sources"].pop()
        self.spec["samples"][0]["area"] = "area3"
        with self.assertRaisesRegex(ValueError, "split"):
            self.dataset()

    def test_duplicate_views_rejected(self):
        sources = self.spec["samples"][0]["sources"]
        sources.append(sources[0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.dataset()

    def test_view_count_must_be_available_and_positive(self):
        for count in [0, 2]:
            with self.assertRaises(ValueError):
                self.dataset(num_views=count)
        sample = self.dataset(include_supervision=False, num_views=1)[0]
        self.assertEqual(sample['inputs']['images'].shape[0], 1)

    def test_invalid_depth_mask_and_nearest_resize(self):
        import cv2
        depth = np.full((4, 6), 7, np.float32)
        depth[1, 1] = np.nan
        with mock.patch.object(cv2, "imread", return_value=depth):
            frame = load_frame(self.root / "area2", self.spec["samples"][0]["sources"][0], True, (2, 3))
        self.assertFalse(frame["depth_valid"][0, 0])
        self.assertEqual(frame["depth"][0, 0], 0)
        self.assertEqual(frame["depth"][1, 1], 7)

    def test_unsupported_camera_and_path_escape_rejected(self):
        for path in ["../outside.png", "C:/old/data.png", "/absolute.png"]:
            with self.assertRaises(ValueError):
                safe_relative(path)
        path = self.root / "bad.txt"
        path.write_text("Tcw XrightYdown\n")
        with self.assertRaisesRegex(ValueError, "convention"):
            read_camera(path)


if __name__ == "__main__":
    unittest.main()
