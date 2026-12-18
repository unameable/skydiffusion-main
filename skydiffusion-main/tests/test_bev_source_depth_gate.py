"""Synthetic oracle-source gate tests with real camera files and guarded I/O."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.bev_source_depth_gate import source_depth_gate


class CameraOnlyDataset(SimpleNamespace):
    def __getitem__(self,index):
        raise AssertionError("Gate must not request dataset target/source supervision")


class SourceDepthGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ds = CameraOnlyDataset(root=self.root,num_views=2,image_hw=(4,4),samples=[{
            "area":"area1","target_hw":[8,8],"target":{"name":"3/target.png"},
            "sources":[{"name":"1/source.png"},{"name":"2/source.png"}]}])
        self.K = np.array([[8.,0,3.5],[0,8.,3.5],[0,0,1.]])
        self.T = np.eye(4)
        self.T[:3,:3] = np.diag([1.,-1.,-1.])
        self.T[2,3] = 10.
        for cam in [1,2,3]:
            self.write_camera(cam,self.K,self.T)
        self.depths = {1:np.full((8,8),8.),2:np.full((8,8),8.)}

    def tearDown(self):
        self.temp.cleanup()

    def write_camera(self,cam,K,T):
        T = T.copy()
        T[:3,:3] = T[:3,:3] @ np.diag([1.,-1.,-1.])
        path = self.root/"area1/cams"/str(cam)/("target.txt" if cam==3 else "source.txt")
        path.parent.mkdir(parents=True,exist_ok=True)
        rows = ["Twc XrightYup"]+[" ".join(map(str,row)) for row in T]+[""]
        rows += [" ".join(map(str,row)) for row in K]+["","1 100 .1"]
        path.write_text("\n".join(rows),encoding="utf-8")

    def source_reader(self,path):
        camera = int(Path(path).parent.name)
        if camera==3:
            raise AssertionError("Target EXR must never be read")
        return self.depths[camera].copy()

    def run_gate(self,height,valid=None,tolerance=.01):
        if valid is None:
            valid = np.ones(np.asarray(height).shape,bool)
        with mock.patch("tools.bev_matching_visibility._read_source_depth",side_effect=self.source_reader), \
             mock.patch("tools.bev_matching_visibility.load_frame",side_effect=AssertionError("RGB/target labels requested")):
            return source_depth_gate(self.ds,0,height,valid,tolerance)

    def test_known_plane_accepts_two_agreements_and_wrong_height_rejects(self):
        good = self.run_gate(np.full((2,2),2.))
        self.assertTrue(good["accepted"].all())
        np.testing.assert_array_equal(good["agreement_count"],np.full((2,2),2))
        np.testing.assert_allclose(good["residual"],0.)
        front = self.run_gate(np.full((2,2),4.))
        self.assertFalse(front["accepted"].any())
        self.assertTrue(front["front_mismatch"].all())
        np.testing.assert_allclose(front["residual"],-2.)
        behind = self.run_gate(np.full((2,2),0.))
        self.assertFalse(behind["accepted"].any())
        self.assertTrue(behind["occluded"].all())
        np.testing.assert_allclose(behind["residual"],2.)

    def test_one_agreement_is_not_acceptance_and_unknown_abstains(self):
        self.depths[2][:] = np.nan
        result = self.run_gate(np.full((2,2),2.))
        np.testing.assert_array_equal(result["in_bounds_count"],np.full((2,2),2))
        np.testing.assert_array_equal(result["comparable_count"],np.ones((2,2)))
        np.testing.assert_array_equal(result["agreement_count"],np.ones((2,2)))
        self.assertFalse(result["accepted"].any())
        self.assertTrue(np.isnan(result["residual"][1]).all())
        for invalid in [0.,-1.,np.inf]:
            self.depths[2][:] = invalid
            result = self.run_gate(np.full((2,2),2.))
            self.assertFalse(result["depth_known"][1].any())
            self.assertFalse(result["agrees"][1].any())

    def test_nonfinite_invalid_and_behind_target_candidates_abstain(self):
        height = np.array([[np.nan,np.inf],[2.,11.]])
        valid = np.array([[True,True],[False,True]])
        result = self.run_gate(height,valid)
        self.assertFalse(result["accepted"].any())
        self.assertFalse(result["in_bounds"].any())
        self.assertTrue(np.isnan(result["residual"]).all())

    def test_source_yaw_rotation_and_native_sizes(self):
        rotated = self.T.copy()
        yaw = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        rotated[:3,:3] = yaw @ rotated[:3,:3]
        self.write_camera(2,self.K,rotated)
        result = self.run_gate(torch.full((2,2),2.),torch.ones((2,2),dtype=torch.bool))
        self.assertTrue(result["accepted"].all())
        np.testing.assert_array_equal(result["source_hw"],[[8,8],[8,8]])
        np.testing.assert_array_equal(result["model_source_hw"],[[4,4],[4,4]])
        self.assertEqual(result["agreement_count"].dtype,np.int64)
        self.assertEqual(result["residual"].dtype,np.float64)

    def test_half_pixel_resized_bounds_reject_native_edge_pixels(self):
        # Predict at all original 8x8 target pixel centres. The model sources
        # are 4x4: original edge pixels project to -0.25 or 3.25 and are excluded.
        result = self.run_gate(np.full((8,8),2.))
        expected = np.zeros((8,8),bool);expected[1:7,1:7] = True
        np.testing.assert_array_equal(result["accepted"],expected)
        self.assertTrue(np.isnan(result["residual"][:,~expected]).all())
        self.ds.image_hw = None
        native = self.run_gate(np.full((8,8),2.))
        self.assertTrue(native["accepted"].all())

    def test_translated_source_outside_model_frame_abstains(self):
        shifted = self.T.copy();shifted[0,3] = 100.
        self.write_camera(2,self.K,shifted)
        result = self.run_gate(np.full((2,2),2.))
        np.testing.assert_array_equal(result["agreement_count"],np.ones((2,2)))
        self.assertFalse(result["in_bounds"][1].any())
        self.assertFalse(result["accepted"].any())

    def test_num_views_honored_and_target_gt_files_not_read(self):
        # Target image/depth do not initially exist; only target camera is used.
        initial = self.run_gate(np.full((2,2),2.))
        image_path = self.root/"area1/images/3/target.png"
        depth_path = self.root/"area1/depths/3/target.exr"
        for path in [image_path,depth_path]:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"not an image or depth")
        changed = self.run_gate(np.full((2,2),2.))
        for key in ("accepted","agreement_count","comparable_count","in_bounds","residual"):
            np.testing.assert_array_equal(initial[key],changed[key])
        # A second arbitrary target-data change still has no influence.
        image_path.write_bytes(b"changed RGB");depth_path.write_bytes(b"changed GT")
        again = self.run_gate(np.full((2,2),2.))
        np.testing.assert_array_equal(initial["accepted"],again["accepted"])
        np.testing.assert_array_equal(initial["residual"],again["residual"])
        self.ds.num_views = 1
        one_view = self.run_gate(np.full((2,2),2.))
        self.assertEqual(one_view["agrees"].shape,(1,2,2))
        self.assertFalse(one_view["accepted"].any())

    def test_tolerance_boundaries_and_invalid_arguments(self):
        exact = self.run_gate(np.full((2,2),2.),tolerance=0.)
        self.assertTrue(exact["accepted"].all())
        equal = self.run_gate(np.full((2,2),3.),tolerance=1.)
        self.assertTrue(equal["accepted"].all())
        for tolerance in [-1.,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                self.run_gate(np.full((2,2),2.),tolerance=tolerance)
        with self.assertRaises(ValueError):
            self.run_gate(np.full((2,2),2.),np.ones((2,2),np.float32))
        with self.assertRaises(ValueError):
            self.run_gate(np.full((2,2),2.),np.ones((1,2),bool))


if __name__ == "__main__":
    unittest.main()
