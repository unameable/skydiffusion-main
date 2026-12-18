"""Cross-scale camera geometry, ambiguity and training-path regression checks."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.source_depth import source_depth_loss
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs


def model():
    return MultiScaleSourceDepthNet(4., 12., depth_bins=5, channels=4, feature_stride=2)


def source_inputs(**args):
    scene = plane_inputs(**args)
    return {key: scene[key] for key in ('images', 'K', 'c2w')}


class MultiscaleDepthTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_known_plane_selected_by_calibrated_matching(self):
        net = model().eval()
        # Both levels propagate the affine RGB texture of the known plane.
        # Zero the learned score corrections so depth selection comes from
        # the actual geometric sweeps, independently of training.
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
            identity = nn.Conv2d(3, 4, 1, bias=False)
            identity.weight.zero_()
            for i in range(3):
                identity.weight[i,i,0,0] = 1.
            net.coarse.encoder = identity
            net.detail_encoder = nn.Sequential(identity, nn.AvgPool2d(2))
            result = net(source_inputs(h=18, w=34))
        self.assertEqual(result['depth'].shape, (1, 3, 9, 17))
        self.assertTrue((result['map_depth'][..., 2:-2, 4:-4] == 8.).all())
        torch.testing.assert_close(result['log_probabilities'].exp().sum(2),
                                   torch.ones_like(result['depth']))

    def test_two_coarse_modes_remain_available_without_fine_evidence(self):
        net = model().eval()
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
            net.coarse.prior.bias[[0, 4]] = 10.
            result = net(source_inputs(positions=(0.,100.,200.)))
        prob = result['log_probabilities'].exp()
        self.assertTrue((prob[:, :, [0, 4]] > .45).all())
        self.assertTrue((prob[:, :, 2] < .02).all())
        self.assertFalse(result['has_overlap'].any())
        self.assertEqual(result['in_bounds_support'].max().item(), 0.)

    def test_final_loss_reaches_both_scales_and_secondary_views(self):
        net = model()
        data = source_inputs()
        data['images'].requires_grad_()
        result = net(data)
        target = torch.full_like(result['depth'], 8.)
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[:, 0] = True  # only optimize the first reference
        loss, _ = source_depth_loss(result, dict(source_depth=target, source_depth_valid=valid),
                                    net.depth_values)
        loss.backward()
        for module in (net.coarse.encoder, net.coarse.regularizer, net.detail_encoder, net.refinement):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)
        for i in (1, 2):
            self.assertGreater(data['images'].grad[:, i].abs().sum().item(), 0.)

    def test_permuting_source_cameras_reorders_all_depth_outputs(self):
        net = model().eval()
        data = source_inputs()
        perm = [2,0,1]
        with torch.no_grad():
            first = net(data)
            second = net({k:v[:,perm] for k,v in data.items()})
        for key in first:
            torch.testing.assert_close(first[key][:,perm], second[key], atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
