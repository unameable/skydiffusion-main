"""Analytic RGB round-trip checks with a plane at a known camera-Z depth."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.view_cycle import build_cycle_grid, render_source_views, view_cycle_loss


def plane_scene(positions, batch=1, height=4, width=7):
    views = len(positions)
    intrinsics = torch.tensor([[8., 0., 3.], [0., 8., 1.], [0., 0., 1.]])
    poses = torch.eye(4).repeat(batch, views, 1, 1)
    poses[:, :, 0, 3] = torch.tensor(positions)
    inputs = {
        'images': torch.zeros(batch, views, 3, height, width),
        'K': intrinsics.repeat(batch, views, 1, 1),
        'c2w': poses,
        'target_K': intrinsics.repeat(batch, 1, 1),
        'target_c2w': torch.eye(4).repeat(batch, 1, 1),
        'target_hw': torch.tensor([height, width]).repeat(batch, 1),
    }
    source = torch.full((batch, views, height, width), 8.)
    target = torch.full((batch, height, width), 8.)
    labels = dict(source_depth=source, source_depth_valid=source > 0,
                  target_depth=target, target_depth_valid=target > 0)
    return inputs, labels


class ViewCycleTests(unittest.TestCase):
    def test_source_views_shift_independently_including_subpixel_interpolation(self):
        inputs, labels = plane_scene([-1., .5])
        grid, valid = build_cycle_grid(inputs, labels)
        # For fx = Z = 8, shifting the source camera by t along X shifts
        # its queried target pixel from x to x+t. Give each channel a distinct ramp.
        y, x = torch.meshgrid(torch.arange(4.), torch.arange(7.), indexing='ij')
        rgb = torch.stack((x, y, x + y))[None] / 10
        warped = render_source_views(rgb, grid)
        for view, offset in enumerate((-1., .5)):
            u = x + offset
            expected_valid = (u >= 0) & (u <= 6)
            torch.testing.assert_close(valid[0, view], expected_valid)
            expected_rgb = torch.stack((u, y, u + y)) / 10
            torch.testing.assert_close(warped[0, view, :, expected_valid], expected_rgb[:, expected_valid])

    def test_entire_interpolation_footprint_must_be_observed_on_same_surface(self):
        inputs, labels = plane_scene([.25])
        labels['target_depth'][0, 1, 2] = 4.
        labels['target_depth_valid'][0, 2, 3] = False
        labels['source_depth'][0, 0, 3, 0] = float('nan')
        labels['source_depth_valid'][0, 0, 0, 1] = False
        _, valid = build_cycle_grid(inputs, labels, depth_tolerance=2.)
        # Projecting (1,1) to x=1.25 straddles an occluding surface. Its
        # interpolated depth would be 7 and spuriously pass the tolerance.
        self.assertFalse(valid[0, 0, 1, 1])
        self.assertFalse(valid[0, 0, 2, 2])
        self.assertFalse(valid[0, 0, 3, 0])
        self.assertFalse(valid[0, 0, 0, 1])
        self.assertTrue(valid[0, 0, 1, 3])

    def test_loss_balances_supported_views_and_samples_and_ignores_masked_rgb(self):
        inputs, labels = plane_scene([0., 0., 0.], batch=3)
        mask = labels['source_depth_valid']
        mask.zero_()
        mask[0, 0, 0, 1] = True
        mask[0, 1] = True
        mask[1, 0] = True
        grid, valid = build_cycle_grid(inputs, labels)
        observed = inputs['images']
        observed[0, 0] = 1.
        observed[1, 0] = .5
        observed.masked_fill_(~valid[:, :, None], float('nan'))
        target_rgb = torch.zeros(3, 3, 4, 7, requires_grad=True)
        loss = view_cycle_loss(target_rgb, observed, grid, valid)
        # Sample 0 averages view MSE 1 and 0; sample 1 has MSE .25;
        # the unsupported third sample contributes neither loss nor weight.
        self.assertAlmostEqual(loss.item(), (.5 + .25) / 2)
        loss.backward()
        self.assertTrue(torch.isfinite(target_rgb.grad).all())
        self.assertLess(target_rgb.grad[0, :, 0, 1].max().item(), 0.)
        self.assertEqual(target_rgb.grad[2].abs().sum().item(), 0.)

    def test_surface_behind_target_camera_has_zero_loss_and_zero_gradient(self):
        inputs, labels = plane_scene([0., 1.])
        inputs['target_c2w'][:, 2, 3] = 10.
        grid, valid = build_cycle_grid(inputs, labels)
        self.assertFalse(valid.any())
        target_rgb = torch.ones(1, 3, 4, 7, requires_grad=True)
        loss = view_cycle_loss(target_rgb, inputs['images'], grid, valid)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        torch.testing.assert_close(target_rgb.grad, torch.zeros_like(target_rgb))


if __name__ == '__main__':
    unittest.main()
