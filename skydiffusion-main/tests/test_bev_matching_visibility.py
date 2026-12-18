"""Analytic offline visibility checks; no downloaded data or EXR decoder needed."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.bev_matching_visibility import (load_matching_truth,gt_source_visibility,
    _classify_source,_target_world_points)
from bev.geometry import resize_intrinsics


def dataset():
    return SimpleNamespace(root=Path("synthetic"),num_views=1,image_hw=(96,192),samples=[{
        "area":"area1","target_hw":[4,6],"target":{"name":"3/target.png"},
        "sources":[{"name":"1/source.png"},{"name":"2/source.png"}]}])


class MatchingVisibilityTests(unittest.TestCase):
    def test_original_nearest_depth_and_scaled_ray_world_height(self):
        ds = dataset()
        angle = .35
        T = np.eye(4)
        T[:3,:3] = [[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
        T[:3,3] = [5,-3,10]
        K = np.array([[4.,0,2.5],[0,4.,1.5],[0,0,1.]])
        depth = np.arange(24,dtype=float).reshape(4,6)+2
        depth[1,3] = np.nan
        frame = {"rgb":np.full((4,6,3),130,np.uint8),"depth":depth,"K":K,"c2w":T}
        with mock.patch("tools.bev_matching_visibility.load_frame",return_value=frame) as reader:
            gt,valid,rgb = load_matching_truth(ds,0,(2,3))
        reader.assert_called_once_with(Path("synthetic/area1"),ds.samples[0]["target"],load_depth=True,image_hw=None)
        # Pixel centres at original coordinates .5,2.5,4.5 and .5,2.5.
        # Nearest sampled depths use indices [1,3,5] and [1,3], not averaged depths.
        for y in range(2):
            for x in range(3):
                d = depth[2*y+1,2*x+1]
                if np.isfinite(d):
                    ray = np.linalg.solve(K,[2*x+.5,2*y+.5,1])
                    expected = 10+(T[:3,:3]@ray)[2]*d
                    self.assertAlmostEqual(gt[y,x].item(),expected,places=5)
                else:
                    self.assertFalse(valid[y,x])
                    self.assertEqual(gt[y,x].item(),0)
        self.assertEqual(gt.dtype,torch.float32)
        self.assertEqual(valid.dtype,torch.bool)
        self.assertEqual(rgb.shape,(2,3,3))

    def test_depth_agreement_occlusion_front_mismatch_unknown_and_outside(self):
        depth = np.array([[2.,1.,3.,np.nan,0.,2.]])
        z = np.array([2.,2.,2.,2.,2.,2.,2.,-2.])
        u = np.array([0.,1.,2.,3.,4.,5.,6.,0.])
        world = np.stack([u*z,np.zeros(8),z])
        valid = np.ones((1,8),bool)
        valid[0,5] = False
        result = _classify_source(world,valid,depth,np.eye(3),np.eye(4),.1)
        np.testing.assert_array_equal(result["in_bounds"],[[1,1,1,1,1,0,0,0]])
        np.testing.assert_array_equal(result["depth_known"],[[1,1,1,0,0,0,0,0]])
        np.testing.assert_array_equal(result["visible"],[[1,0,0,0,0,0,0,0]])
        np.testing.assert_array_equal(result["occluded"],[[0,1,0,0,0,0,0,0]])
        np.testing.assert_array_equal(result["front_mismatch"],[[0,0,1,0,0,0,0,0]])
        np.testing.assert_allclose(result["residual"][0,:3],[0,1,-1])
        self.assertTrue(np.isnan(result["residual"][0,3:]).all())

    def test_source_camera_rotation_translation_uses_camera_z(self):
        T = np.eye(4)
        T[:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
        T[:3,3] = [10,-5,20]
        camera_point = np.array([[3.],[0.],[3.]])
        world = T[:3,:3]@camera_point+T[:3,3,None]
        depth = np.array([[1.,3.,5.]])
        result = _classify_source(world,np.ones((1,1),bool),depth,np.eye(3),T,.01)
        self.assertTrue(result["visible"][0,0])
        self.assertAlmostEqual(result["residual"][0,0],0)
        # World Z is 17, but source camera Z is 3.
        self.assertAlmostEqual(world[2,0],17)

    def test_nearest_source_pixel_centres_half_open_boundary(self):
        u = np.array([-.5,-.5001,.4999,.5,2.4999,2.5])
        world = np.stack([u*2,np.zeros(6),np.full(6,2.)])
        result = _classify_source(world,np.ones((1,6),bool),np.array([[2.,1.,3.]]),np.eye(3),np.eye(4),.1)
        np.testing.assert_array_equal(result["in_bounds"],[[1,0,1,1,1,0]])
        np.testing.assert_allclose(result["residual"][0,[0,2,3,4]],[0,0,1,-1])

    def test_nonpositive_nonfinite_source_depths_remain_unknown(self):
        x = np.arange(4)
        world = np.stack([x*2,np.zeros(4),np.full(4,2.)])
        result = _classify_source(world,np.ones((1,4),bool),
                                  np.array([[np.nan,np.inf,0.,-2.]]),np.eye(3),np.eye(4),1.)
        self.assertTrue(result["in_bounds"].all())
        for key in ("depth_known","visible","occluded","front_mismatch"):
            self.assertFalse(result[key].any())
        self.assertTrue(np.isnan(result["residual"]).all())

    def test_public_visibility_uses_original_calibration_and_native_source_size(self):
        ds = dataset()
        K = np.array([[2.,0,2.5],[0,2.,1.5],[0,0,1.]])
        T = np.eye(4)
        depth = np.full((4,6),2.)
        with mock.patch("tools.bev_matching_visibility.read_camera",return_value=(K,T)) as cams, \
             mock.patch("tools.bev_matching_visibility._read_source_depth",return_value=depth) as reader:
            result = gt_source_visibility(ds,0,torch.full((2,3),2.),torch.ones((2,3),dtype=torch.bool),.01)
        # dataset.image_hw is deliberately unrelated: resize starts at manifest 4x6.
        self.assertEqual(result["visible"].shape,(1,2,3))
        self.assertTrue(result["visible"].all())
        np.testing.assert_array_equal(result["source_hw"],[[4,6]])
        self.assertEqual(result["source_names"],["1/source.png"])
        self.assertEqual(cams.call_count,2)
        reader.assert_called_once_with(Path("synthetic/area1/depths/1/source.exr"))

    def test_horizontal_behind_and_invalid_target_rays_do_not_classify(self):
        K = np.eye(3)
        T = np.eye(4)
        gt = np.array([[2.,-2.,np.nan]])
        world,valid = _target_world_points(gt,np.ones((1,3),bool),K,T)
        np.testing.assert_array_equal(valid,[[1,0,0]])
        T[:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
        _,valid = _target_world_points(np.array([[2.]]),np.ones((1,1),bool),K,T)
        self.assertFalse(valid.any())

    def test_bad_tolerance_and_gt_shape_raise(self):
        for tol in [-1.,float("nan"),float("inf")]:
            with self.assertRaises(ValueError):
                gt_source_visibility(dataset(),0,np.zeros((2,3)),np.ones((2,3),bool),tol)
        with self.assertRaises(ValueError):
            gt_source_visibility(dataset(),0,np.zeros((2,3)),np.ones((1,3),bool))


if __name__ == "__main__":
    unittest.main()
