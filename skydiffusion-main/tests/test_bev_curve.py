"""Curved-surface blend for the shared three-view readout.

The curve is a radial world height z0 + rise*r^4 applied as a 50/50 blend between
the splat readout and a curved-surface render. It is a geometric post-step, so it
must keep a finite RGB, propagate gradient to every source view, and reject a
surface that leaves the configured height bounds.
"""
import unittest

from test_bev_baseline import example, small_model
import torch
from bev.baseline import SingleViewBEV, reconstruction_loss
from bev.height import inverse_warp, radial_surface


class CurveSurfaceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.single = small_model()
        self.inputs, self.labels = example()
        for key in ('images', 'K', 'c2w'):
            self.inputs[key] = self.inputs[key].repeat_interleave(3, dim=1)
        self.inputs['images'] = torch.rand_like(self.inputs['images'])
        self.inputs['c2w'][:, 1, 0, 3] += 2
        self.inputs['c2w'][:, 2, 1, 3] -= 3
        self.labels['source_depth'] = self.labels['source_depth'].expand(1, 3, 16, 16)
        self.labels['source_depth_valid'] = self.labels['source_depth_valid'].expand(1, 3, 16, 16)

    def _model(self, **overrides):
        cfg = dict(self.single.config, num_views=3, **overrides)
        model = SingleViewBEV(**cfg)
        model.load_state_dict(self.single.state_dict())
        return model

    def test_curved_three_view_forward_and_gradient(self):
        model = self._model(curve_rise=3.0, curve_plane_z=3.0)
        self.inputs['images'].requires_grad_()
        out = model(self.inputs)
        self.assertEqual(out['rgb'].shape, (1, 3, 16, 16))
        self.assertTrue(torch.isfinite(out['rgb']).all())
        loss, _ = reconstruction_loss(out, self.labels, model.depth_centers)
        loss.backward()
        grad = self.inputs['images'].grad.abs().sum(dim=(2, 3, 4))
        self.assertTrue((grad > 0).all())

    def test_flat_and_no_curve_remain_finite(self):
        for overrides in (dict(curve_rise=0.0, curve_plane_z=3.0), {}):
            model = self._model(**overrides)
            with torch.no_grad():
                out = model(self.inputs)
            self.assertTrue(torch.isfinite(out['rgb']).all())

    def test_rectangular_surface_has_expected_world_heights(self):
        surface = radial_surface(self.inputs, (5, 9), plane_z=2., rise=3.)
        self.assertEqual(surface.shape, (1, 5, 9))
        self.assertEqual(surface[0, 2, 4].item(), 2.)
        self.assertEqual(surface[0, 0, 0].item(), 5.)
        # Squared distance = 16 at the middle of the right edge, 20 at a corner.
        self.assertAlmostEqual(surface[0, 2, 8].item(), 2. + 3.*(16./20.)**2, places=5)
        torch.testing.assert_close(surface, surface.flip((-2, -1)))

    @torch.no_grad()
    def test_single_view_matches_original_inverse_warp_blend(self):
        inputs, _ = example()
        inputs['c2w'] = inputs['c2w'].clone()
        inputs['c2w'][:, 0, 0, 3] += 2.
        decoded = self.single(inputs)['rgb']
        for rise in (0., 3.):
            with self.subTest(rise=rise):
                model = SingleViewBEV(**self.single.config, curve_plane_z=3., curve_rise=rise)
                model.load_state_dict(self.single.state_dict())
                surface = radial_surface(inputs, (16, 16), 3., rise)
                projected = inverse_warp(inputs, surface)
                valid = projected['in_bounds'][:, None]
                self.assertTrue(valid.any() and (~valid).any())
                expected = torch.where(valid, (decoded + projected['rgb']) / 2, decoded)
                torch.testing.assert_close(model(inputs)['rgb'], expected)

    @torch.no_grad()
    def test_shared_curve_averages_only_in_bounds_cameras(self):
        # Orthogonal rig: Z_camera=10, Z_plane=4 and fx=12. Horizontal offsets
        # of 2, 4 and 100 world units shift source pixels by 4, 8 and 200.
        poses = self.inputs['target_c2w'][:, None].expand(-1, 3, -1, -1).clone()
        poses[:, :, 0, 3] += torch.tensor([2., 4., 100.])
        colors = torch.eye(3).view(1, 3, 3, 1, 1).expand_as(self.inputs['images'])
        rig = dict(self.inputs, c2w=poses, images=colors)
        decoded = self._model()(rig)['rgb']
        actual = self._model(curve_rise=0., curve_plane_z=4.)(rig)['rgb']
        red, green = colors[:, 0], colors[:, 1]
        expected = decoded.clone()
        expected[..., 4:8] = (decoded[..., 4:8] + red[..., 4:8]) / 2
        expected[..., 8:] = (decoded[..., 8:] + (red[..., 8:] + green[..., 8:]) / 2) / 2
        # Columns 0..3 have no coverage; columns 4..7 have A only; the rest have A+B.
        torch.testing.assert_close(actual, expected)

    def test_curve_outside_height_bounds_is_rejected(self):
        with self.assertRaises(ValueError):
            self._model(curve_rise=100., curve_plane_z=3.0)
        with self.assertRaises(ValueError):
            self._model(curve_rise=-1., curve_plane_z=3.0)


if __name__ == '__main__':
    unittest.main()
