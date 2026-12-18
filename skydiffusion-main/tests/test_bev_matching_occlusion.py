"""Directional, calibrated occlusion weighting of the fine stereo matching cost."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.matching_occlusion import CoarseVisibilityGate, prepare_visibility_volume, sample_visibility_features
from bev.source_depth import reference_cost
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from bev.visibility_inference import coarse_model_fingerprint, install_visibility_gate
from test_bev_multiview import plane_inputs


class MatchingOcclusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        self.depths = torch.tensor([4., 6., 8., 10.])
        self.gate = CoarseVisibilityGate()

    def test_nearer_mass_direction_tolerance_and_unknown_queries(self):
        coarse = torch.zeros(1, 1, 4, 2, 2)
        coarse[:, :, 1] = 1  # Surface at camera Z=6.
        cdf, certainty = prepare_visibility_volume(coarse)
        z = torch.tensor([4., 6., 7., 8., 11., float('nan'), 8.]).reshape(1, 7, 1, 1)
        xy = torch.zeros(1, 7, 1, 1, 2)
        xy[:, -1, :, :, 0] = 1.1
        sample, known = sample_visibility_features(cdf[:, 0], certainty[:, 0], self.depths, xy, z)
        torch.testing.assert_close(sample[0, :, 0, 0, 0], torch.tensor([0., 0., .5, 1., 0., 0., 0.]))
        self.assertEqual(known.flatten().tolist(), [True, True, True, True, False, False, False])
        weight = self.gate(sample, known).flatten()
        self.assertLess(weight[3], weight[1])
        self.assertTrue(weight[4:].eq(1).all())
        uniform = torch.full_like(coarse, .25)
        cdf, certainty = prepare_visibility_volume(uniform)
        sample, known = sample_visibility_features(cdf[:, 0], certainty[:, 0], self.depths, xy, z)
        torch.testing.assert_close(self.gate(sample, known), torch.ones_like(known, dtype=z.dtype))

    def test_explicit_neighbour_residuals_and_preserved_geometric_count(self):
        inputs = plane_inputs((0., 0., 0.), h=4, w=4)
        features = torch.zeros(1, 3, 1, 4, 4)
        features[:, 1] = 1.
        features[:, 2] = .2
        # Source 1 occludes the Z=8 query. Source 2 sees behind it.
        p = torch.zeros(1, 3, 4, 2, 2)
        p[:, :2, 0] = 1
        p[:, 2, 3] = 1
        baseline, count = reference_cost(features, inputs['K'], inputs['c2w'], self.depths, 0)
        gated, actual_count = reference_cost(features, inputs['K'], inputs['c2w'], self.depths, 0,
                                             visibility_gate=self.gate,
                                             visibility_volume=prepare_visibility_volume(p))
        expected_weights = self.gate(torch.tensor([[1., 1.], [0., 1.]]), torch.tensor([True, True]))
        expected = (expected_weights * torch.tensor([1., .04])).sum() / expected_weights.sum()
        torch.testing.assert_close(count, actual_count)
        torch.testing.assert_close(baseline[:, :, 2], torch.full((1, 1, 4, 4), .52))
        torch.testing.assert_close(gated[:, :, 2], expected.expand(1, 1, 4, 4))
        self.assertLess(expected.item(), .52)
        gated.sum().backward()
        self.assertTrue(torch.isfinite(self.gate.raw_mass_slope.grad))
        self.assertNotEqual(self.gate.raw_mass_slope.grad.item(), 0)

    def test_legacy_state_and_default_path_and_one_usable_neighbour(self):
        inputs = plane_inputs((0., 0., 200.), h=8, w=12)
        model = MultiScaleSourceDepthNet(4., 10., depth_bins=4, channels=4)
        legacy_state = model.state_dict()
        restored = MultiScaleSourceDepthNet(**model.config)
        restored.load_state_dict(legacy_state, strict=True)
        before = restored(inputs, return_matching=True)
        self.assertFalse(any('visibility' in key for key in legacy_state))
        probs = restored.coarse_posteriors(inputs)
        self.assertTrue(probs[:, 2].eq(.25).all())
        restored.visibility_gate = self.gate
        gated = restored(inputs, return_matching=True)
        torch.testing.assert_close(gated['matching_cost'], before['matching_cost'], atol=2e-6, rtol=1e-5)
        restored.visibility_gate = None
        after = restored(inputs, return_matching=True)
        for key in before:
            self.assertTrue(torch.equal(before[key], after[key]), key)

    def test_calibration_is_bound_to_coarse_predictor(self):
        net = MultiScaleSourceDepthNet(4., 10., depth_bins=4, channels=4)
        state = dict(kind='coarse_visibility_gate_v1', coarse_sha256=coarse_model_fingerprint(net),
                     model=self.gate.state_dict())
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'gate.pt'
            torch.save(state, path)
            info = install_visibility_gate(net, path)
            self.assertEqual(info['coarse_sha256'], state['coarse_sha256'])
            self.assertFalse(net.visibility_gate.bias.requires_grad)
            with torch.no_grad():
                next(net.coarse.parameters()).add_(1.)
            with self.assertRaisesRegex(ValueError, 'Coarse network'):
                install_visibility_gate(net, path)


if __name__ == '__main__':
    unittest.main()
