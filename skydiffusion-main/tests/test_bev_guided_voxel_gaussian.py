"""Analytic coverage, ordering, symmetry and training checks for the voxel renderer."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.guided_voxel_gaussian import GuidedVoxelGaussian
from test_bev_multiview import plane_inputs


class GuidedVoxelGaussianTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        torch.set_num_threads(1)

    def test_two_coincident_footprints_composite_in_target_depth_order(self):
        model = GuidedVoxelGaussian(radius=1)
        # Far blue splat first in memory; both have alpha 0.5 at the only pixel.
        centers = torch.tensor([[0., 0., 4.], [0., 0., 2.]])
        rgb = torch.tensor([[0., 0., 1.], [1., 0., 0.]])
        params = torch.zeros(2, 11)
        params[:, 7] = -1.4
        green = torch.tensor([0., 1., 0.]).reshape(3, 1, 1)
        ordered, coverage, mixture = model._rasterize(
            centers, params, rgb, torch.eye(3), torch.zeros(3), torch.eye(3), green, True)
        torch.testing.assert_close(coverage.flatten(), torch.tensor([.75]))
        torch.testing.assert_close(ordered.flatten(), torch.tensor([.5, .25, .25]))
        torch.testing.assert_close(mixture.flatten(), torch.tensor([.375, .25, .375]))

    def test_empty_sample_falls_back_in_a_mixed_batch(self):
        model = GuidedVoxelGaussian(voxel_size=2.)
        inputs = {key: value.repeat(2, *([1] * (value.ndim - 1)))
                  for key, value in plane_inputs().items()}
        height = torch.full((2, 8, 12), 2.)
        depth_values = torch.arange(6., 10.)
        source_prob = torch.full((2, 3, 4, 4, 6), .25)
        base = torch.rand(2, 3, 8, 12)
        support = torch.ones_like(height, dtype=torch.bool)
        support[0] = False
        out = model(inputs, height, source_prob, depth_values, base, support, return_unordered=True)
        self.assertEqual(out['voxel_count'][0].item(), 0)
        self.assertGreater(out['voxel_count'][1].item(), 0)
        self.assertEqual(out['alpha'][0].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(out['rgb'][0], base[0]))
        self.assertTrue(torch.equal(out['unordered_rgb'][0], base[0]))

    def test_shuffled_views_agree_and_gaussian_and_view_heads_receive_gradients(self):
        model = GuidedVoxelGaussian(voxel_size=1.6)
        inputs = plane_inputs()
        inputs['images'] = torch.rand_like(inputs['images'])
        height = torch.full((1, 8, 12), 2.)
        depth_values = torch.arange(6., 10.)
        source_prob = torch.randn(1, 3, 4, 4, 6).softmax(2)
        base = torch.rand_like(inputs['images'][:, 0])
        ordered = model(inputs, height, source_prob, depth_values, base)
        perm = [2, 0, 1]
        shuffled = {key: value[:, perm] if key in ('images', 'K', 'c2w') else value
                    for key, value in inputs.items()}
        result = model(shuffled, height, source_prob[:, perm], depth_values, base)
        torch.testing.assert_close(ordered['rgb'], result['rgb'], atol=1e-6, rtol=1e-5)
        self.assertTrue(((result['alpha'] >= 0) & (result['alpha'] <= 1)).all())
        loss = (result['rgb'] - base).square().mean()
        loss.backward()
        for parameter in (model.gaussian_head[-1].weight, model.view_score[-1].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
