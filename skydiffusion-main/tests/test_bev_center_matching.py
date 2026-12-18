import unittest

import torch

from bev.multiview import MultiViewHeightWarp
from tools.roof_center_matching import _terms


class CenterMatchingTermsTests(unittest.TestCase):
    def test_score_terms_are_preserved_for_each_image_in_batch(self):
        sweep = MultiViewHeightWarp(height_bins=4, channels=2)
        heights = sweep.height_values[None, :, None, None].expand(2, 4, 1, 1)
        count = torch.full_like(heights, 3)
        cost = torch.arange(8, dtype=heights.dtype).reshape_as(heights) / 100
        mean = torch.zeros(2, 4, 3, 1, 1)
        stats = dict(mean=mean, variance=mean, count=count, cost=cost, comparable=count >= 2)
        available = count > 0
        base_logits = sweep.select(stats, learned=False, return_logits=True)[3]
        # Give the two images different residuals so a broadcast from image zero is visible.
        window_logits = base_logits + torch.tensor([1., 2.])[:, None, None, None]
        batch = _terms(sweep, stats, heights, window_logits, available)

        self.assertEqual(batch.shape, (2, 3, 4, 1, 1))
        torch.testing.assert_close(batch.sum(dim=1), window_logits.double())
        for i in range(2):
            item = slice(i, i + 1)
            single_stats = {k: v[item] for k, v in stats.items()}
            single = _terms(sweep, single_stats, heights[item], window_logits[item], available[item])
            torch.testing.assert_close(batch[item], single)
