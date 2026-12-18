import unittest

import torch

from tools.roof_height_mode import guarded_height


class GuardedHeightTests(unittest.TestCase):
    def readout(self, distribution, eligible=None, supported=True):
        weights = torch.tensor(distribution, dtype=torch.float64)[None, :, None, None]
        valid = (torch.ones_like(weights, dtype=torch.bool) if eligible is None else
                 torch.tensor(eligible, dtype=torch.bool)[None, :, None, None])
        probs = weights / weights.sum(dim=1, keepdim=True)
        values = torch.arange(len(distribution), dtype=probs.dtype) * 3.125 + 700
        original = torch.full_like(probs[:, 0], 750)
        result, changed = guarded_height(values, probs, valid, torch.full_like(original, supported,
                                         dtype=torch.bool), original)
        expected = (probs * values[None, :, None, None]).sum(1)
        return result.item(), changed.item(), expected.item()

    def test_separated_endpoint_modes_return_local_expectation(self):
        result, changed, _ = self.readout([5, 1, 0, 0, 0, 1, 4])
        self.assertTrue(changed)
        self.assertAlmostEqual(result, 700 + 3.125 / 6)

    def test_ambiguous_or_unimodal_keeps_production_mean(self):
        for weights in ([5, 1, 0, 0, 5], [5, 5, 1, 0, 4], [5, 1, 0, 4, 4], [5, 4, 3, 2, 1],
                        [5, 0.1, 4], [5, 3, 3, 3, 4], [9, 0, 0, 0, 0, 0, 2], [5, 0, 0, 1.5]):
            with self.subTest(weights=weights):
                result, changed, mean = self.readout(weights)
                self.assertFalse(changed)
                self.assertEqual(result, mean)

    def test_missing_evidence_cannot_create_valley_or_change_fallback(self):
        weights = [5, 0, 0, 0, 4]
        result, changed, mean = self.readout(weights, [True, False, False, False, True])
        self.assertFalse(changed)
        self.assertEqual(result, mean)
        result, changed, _ = self.readout(weights, supported=False)
        self.assertFalse(changed)
        self.assertEqual(result, 750.)
