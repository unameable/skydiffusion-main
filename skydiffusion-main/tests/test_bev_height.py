"""Analytic geometry and differentiability checks for the height-warp model."""
import io
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.height import PlaneHeightWarp, inverse_warp, target_world_height, height_loss
from tools.check_bev_plane_control import render


def inputs(h=8, w=12, source_x=.5):
    y, x = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    image = torch.stack([x/(w-1), y/(h-1), (x+y)/(h+w-2)])
    T = torch.diag(torch.tensor([1., -1., -1., 1.]))[None]
    T[:, 2, 3] = 10.
    source_T = T.clone()
    source_T[:, 0, 3] = source_x
    K = torch.tensor([[[8., 0, (w-1)/2], [0, 8., (h-1)/2], [0, 0, 1.]]])
    return dict(images=image[None, None], K=K[:, None], c2w=source_T[:, None],
                target_K=K.clone(), target_c2w=T, target_hw=torch.tensor([[h, w]]))


def model():
    return PlaneHeightWarp(plane_z=2., z_min=0., z_max=6., channels=4)


class HeightWarpTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_self_projection_and_half_pixel_translation(self):
        data=inputs(source_x=0.)
        height=torch.full((1,8,12),2.)
        same=inverse_warp(data,height)
        self.assertTrue(same["in_bounds"].all())
        torch.testing.assert_close(same["rgb"],data["images"][:,0],atol=1e-6,rtol=0)
        data["c2w"][0,0,0,3]=.5
        shifted=inverse_warp(data,height)
        # fx=8, camera Z distance=8, dx=.5 -> x_source=x_target-.5.
        source=data["images"][:,0]
        self.assertFalse(shifted["in_bounds"][:,:,0].any())
        self.assertTrue(shifted["in_bounds"][:,:,1:].all())
        torch.testing.assert_close(shifted["rgb"][:,:,:,1:],
                                   .5*(source[:,:,:,1:]+source[:,:,:,:-1]),atol=1e-6,rtol=0)

    def test_matches_numpy_plane_control(self):
        data=inputs(source_x=.37)
        # Slight rotation rounding also checks that source pose is inverted, not transposed.
        data["c2w"][0,0,0,0]=1.0001
        native={key:value[0].numpy() for key,value in data.items()}
        numpy_rgb,numpy_mask=render(native,2.)
        torch_result=inverse_warp(data,torch.full((1,8,12),2.))
        np.testing.assert_array_equal(torch_result["in_bounds"][0].numpy(),numpy_mask)
        np.testing.assert_allclose(torch_result["rgb"][0].permute(1,2,0).numpy(),numpy_rgb,atol=1e-6)

    def test_height_changes_sample_and_receives_rgb_gradient(self):
        data=inputs()
        height=torch.full((1,8,12),2.,requires_grad=True)
        result=inverse_warp(data,height)
        result["rgb"][:,:,2:6,3:9].mean().backward()
        self.assertTrue(torch.isfinite(height.grad).all())
        self.assertGreater(height.grad.abs().sum().item(),1e-5)
        changed=inverse_warp(data,height.detach()+1.)["rgb"]
        self.assertGreater((result["rgb"]-changed).abs().mean().item(),1e-3)
        # Increasing world height reduces distance to cameras, shifting source x left.
        self.assertLess(height.grad[0,3,4].item(),0.)

    def test_target_depth_to_world_height_with_tilt(self):
        data=inputs()
        angle=np.pi/6
        c,s=float(np.cos(angle)),float(np.sin(angle))
        data["target_c2w"][0,:3,:3]=torch.tensor([[c,0.,-s],[0.,-1.,0.],[-s,0.,-c]])
        depth=torch.full((1,8,12),6.)
        actual=target_world_height(data,depth)
        x=torch.arange(12).float()
        expected=10.+6.*(-s*(x-5.5)/8.-c)
        torch.testing.assert_close(actual[0],expected[None].expand(8,-1),atol=1e-6,rtol=0)

    def test_outside_and_behind_camera_fill_source_mean(self):
        data=inputs(source_x=100.)
        result=inverse_warp(data,torch.full((1,8,12),2.))
        self.assertFalse(result["in_bounds"].any())
        expected=data["images"][:,0].mean((2,3),keepdim=True).expand(1,3,8,12)
        torch.testing.assert_close(result["rgb"],expected)
        data=inputs(source_x=0.)
        result=inverse_warp(data,torch.full((1,8,12),12.))
        self.assertFalse(result["in_bounds"].any())
        torch.testing.assert_close(result["rgb"],expected)
        self.assertTrue(torch.isfinite(result["rgb"]).all())

    def test_forward_initializes_to_plane_and_uses_inputs_only(self):
        data=inputs()
        # There are deliberately no target pixels or depths anywhere in the input.
        self.assertEqual(set(data),{"images","K","c2w","target_K","target_c2w","target_hw"})
        net=model()
        result=net(data)
        torch.testing.assert_close(result["height"],torch.full((1,8,12),2.))
        torch.testing.assert_close(result["rgb"],result["plane_rgb"],atol=1e-6,rtol=0)
        self.assertTrue(torch.equal(result["in_bounds"],result["plane_in_bounds"]))
        self.assertTrue((result["height"]>0).all() and (result["height"]<6).all())
        with self.assertRaises(ValueError):
            inverse_warp({**data,"images":data["images"].repeat(1,2,1,1,1)},result["height"])

    def test_training_gradient_and_checkpoint_roundtrip(self):
        net=model()
        data=inputs()
        optimizer=torch.optim.Adam(net.parameters(),lr=.01)
        supervision=dict(target_rgb=torch.zeros(1,3,8,12),target_depth=torch.full((1,8,12),7.),
                         target_depth_valid=torch.ones(1,8,12,dtype=torch.bool))
        # A zero-initialized head blocks encoder gradients on the first update only.
        for _ in range(2):
            optimizer.zero_grad()
            loss,_=height_loss(net(data),data,supervision)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            optimizer.step()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in net.encoder.parameters()),0.)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in net.head.parameters()),0.)
        before=net(data)
        self.assertGreater((before["height"]-2.).abs().mean().item(),1e-3)
        buffer=io.BytesIO()
        torch.save({"kind":"height_warp","contract":{"model":net.config},"model":net.state_dict()},buffer)
        buffer.seek(0)
        state=torch.load(buffer,map_location="cpu")
        restored=PlaneHeightWarp(**state["contract"]["model"])
        restored.load_state_dict(state["model"])
        for key in ("height","rgb","in_bounds"):
            torch.testing.assert_close(restored(data)[key],before[key])

    def test_invalid_depth_has_finite_zero_height_loss(self):
        net=model()
        data=inputs()
        supervision=dict(target_rgb=torch.zeros(1,3,8,12),target_depth=torch.full((1,8,12),float("nan")),
                         target_depth_valid=torch.zeros(1,8,12,dtype=torch.bool))
        loss,parts=height_loss(net(data),data,supervision)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts["height_mae"].item(),0.)
        loss.backward()
        self.assertTrue(torch.isfinite(net.head.weight.grad).all())


if __name__=="__main__":
    unittest.main()
