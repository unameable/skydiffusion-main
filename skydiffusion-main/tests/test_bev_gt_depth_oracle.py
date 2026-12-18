import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.source_depth_oracle import oracle_source_probabilities


class DepthOracleTest(unittest.TestCase):
    def test_measurements_interpolate_and_missing_pixels_preserve_prediction(self):
        depths = torch.tensor([180., 184., 188.])
        z = torch.tensor([[[[180., 181., 184., 188.]],
                           [[float('nan'), 184., 178., 189.]]]])
        valid = torch.ones_like(z, dtype=torch.bool)
        valid[0, 1, 0, 1] = False
        predicted = torch.full((1, 2, 3, 1, 4), 1 / 3)
        actual, used = oracle_source_probabilities(predicted, depths, z, valid)
        expected = torch.tensor([[1., .75, 0., 0.],
                                 [0., .25, 1., 0.],
                                 [0., 0., 0., 1.]])
        torch.testing.assert_close(actual[0, 0, :, 0], expected)
        self.assertTrue(used[:, 0].all())
        self.assertFalse(used[:, 1].any())
        self.assertTrue(torch.equal(actual[:, 1], predicted[:, 1]))
        self.assertTrue(torch.equal(predicted, torch.full_like(predicted, 1/3)))

    def test_misaligned_source_grid_is_rejected(self):
        probs = torch.full((1, 3, 2, 1, 2), .5)
        z = torch.full((1, 3, 2, 1), 250.)
        with self.assertRaisesRegex(ValueError, 'prediction grid'):
            oracle_source_probabilities(probs, torch.tensor([180., 360.]),
                                        z, torch.ones_like(z, dtype=torch.bool))


if __name__ == '__main__':
    unittest.main()
