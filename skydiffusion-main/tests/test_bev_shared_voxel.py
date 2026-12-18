"""Check three calibrated source cameras deposit evidence before normalization."""
import unittest
from unittest.mock import patch

from test_bev_baseline import example, small_model
import torch
from torch.nn import functional as F
from bev.baseline import SingleViewBEV, reconstruction_loss, trilinear_splat


class SharedVoxelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.single = small_model()
        self.shared = SingleViewBEV(**self.single.config, num_views=3)
        self.shared.load_state_dict(self.single.state_dict())
        self.inputs, self.labels = example()
        for key in ('images', 'K', 'c2w'):
            self.inputs[key] = self.inputs[key].repeat_interleave(3, dim=1)
        self.inputs['images'] = torch.rand_like(self.inputs['images'])
        self.inputs['c2w'][:, 1, 0, 3] += 2
        self.inputs['c2w'][:, 2, 1, 3] -= 3

    def test_joint_splat_equals_accumulated_single_camera_evidence(self):
        splats = []
        def capture_splat(*args):
            result = trilinear_splat(*args)
            splats.append(result)
            return result
        with torch.no_grad(), patch('bev.baseline.trilinear_splat', side_effect=capture_splat):
            for i in range(3):
                one = {k: x[:, i:i+1] if k in ('images', 'K', 'c2w') else x
                       for k, x in self.inputs.items()}
                self.single(one)
            self.shared(self.inputs)
        self.assertEqual(len(splats), 4)
        joint, mass = splats[-1]
        reference_mass = sum(m for _, m in splats[:3])
        numerator = sum(feature * m.clamp_min(1e-4) for feature, m in splats[:3])
        torch.testing.assert_close(mass, reference_mass)
        torch.testing.assert_close(joint, numerator / reference_mass.clamp_min(1e-4))

    def test_order_invariance_and_all_source_gradients(self):
        self.inputs['images'].requires_grad_()
        out = self.shared(self.inputs)
        perm = [2, 0, 1]
        reordered = {k: x[:, perm] if k in ('images', 'K', 'c2w') else x
                     for k, x in self.inputs.items()}
        with torch.no_grad():
            other = self.shared(reordered)
            torch.testing.assert_close(other['rgb'], out['rgb'])
            torch.testing.assert_close(other['expected_depth'], out['expected_depth'][:, perm])
        out['rgb'].mean().backward()
        grad = self.inputs['images'].grad.abs().sum(dim=(2, 3, 4))
        self.assertTrue((grad > 0).all())

    def test_depth_supervision_matches_per_valid_pixel_ce_across_views(self):
        out = self.shared(self.inputs)
        z = self.shared.depth_centers
        labels = self.labels
        classes = torch.tensor([1, 4, 2])
        labels['source_depth'] = z[classes][None, :, None, None].expand(1, 3, 16, 16)
        labels['source_depth_valid'] = torch.ones_like(labels['source_depth'], dtype=torch.bool)
        labels['source_depth_valid'][:, 1] = False
        _, parts = reconstruction_loss(out, labels, z)
        logits = out['depth_logits'][0, [0, 2]]
        targets = classes[[0, 2], None, None].expand(2, *logits.shape[-2:])
        torch.testing.assert_close(parts['depth_ce'], F.cross_entropy(logits, targets))
        self.assertEqual(parts['depth_in_range'].item(), 1.)
