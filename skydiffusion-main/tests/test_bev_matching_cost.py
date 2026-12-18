"""Offline matching-cost diagnostics: tie handling, support masks and denominators."""
import math
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_bev_matching_cost import rank_cost, pooled_cost, regions, stat, describe


def ranked(costs, truth, values=None):
    values = torch.arange(len(costs), dtype=torch.float64) if values is None else torch.tensor(values, dtype=torch.float64)
    return rank_cost(torch.tensor(costs, dtype=torch.float64)[:, None, None],
                     values, torch.tensor([[truth]], dtype=torch.float64))


def as_numpy(fields):
    return {key: value.cpu().numpy() for key, value in fields.items()}


class MatchingCostTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_unambiguous_ranking_and_height_error(self):
        r = ranked([9, 8, 7, 6, 1, 2, 3], 3)
        self.assertEqual(r["finite_candidates"].item(), 7)
        self.assertEqual(r["nearest_rank_best"].item(), 4)
        self.assertEqual(r["nearest_rank_worst"].item(), 4)
        self.assertEqual(r["near_rank_best"].item(), 1)
        self.assertEqual(r["near_rank_worst"].item(), 1)
        self.assertEqual(r["cost_min_near_hit"].item(), 1)
        self.assertEqual(r["cost_min_height_error"].item(), 1)

    def test_flat_cost_gives_tie_interval_and_set_top5_guarantee(self):
        r = ranked([0]*7, 3)
        self.assertEqual(r["nearest_rank_best"].item(), 1)
        self.assertEqual(r["nearest_rank_worst"].item(), 7)
        self.assertFalse(r["nearest_top5_guaranteed"].item())
        # The GT neighborhood has three of seven candidates. Every top5 includes one.
        self.assertEqual(r["near_rank_worst"].item(), 5)
        self.assertTrue(r["near_top5_guaranteed"].item())
        self.assertAlmostEqual(r["cost_min_near_hit"].item(), 3/7)
        self.assertAlmostEqual(r["cost_min_height_error"].item(), 12/7)
        self.assertAlmostEqual(r["random_finite_top5_near_hit"].item(), 1)

    def test_tie_error_is_mean_absolute_error_not_error_of_mean_height(self):
        r = ranked([0, 1, 0], 10, values=[0, 10, 20])
        self.assertEqual(r["minimum_tie_count"].item(), 2)
        self.assertEqual(r["cost_min_height_error"].item(), 10)
        # Mean of the tied heights would equal GT and falsely report zero error.

    def test_tie_tolerance_is_explicit(self):
        r = ranked([0., .5e-8, 2e-8], 0, values=[0, 10, 20])
        self.assertEqual(r["minimum_tie_count"].item(), 2)
        self.assertEqual(r["nearest_rank_worst"].item(), 2)
        self.assertEqual(r["cost_min_height_error"].item(), 5)

    def test_nonfinite_costs_do_not_poison_finite_minimum(self):
        r = ranked([float("nan"), 2., -float("inf"), float("inf"), 1.], 1)
        self.assertEqual(r["finite_candidates"].item(), 2)
        self.assertEqual(r["minimum_tie_count"].item(), 1)
        self.assertEqual(r["cost_min_height_error"].item(), 3)
        self.assertEqual(r["nearest_rank_best"].item(), 2)
        self.assertEqual(r["cost_min_near_hit"].item(), 0)
        self.assertEqual(r["random_finite_near_hit"].item(), .5)

    def test_random_top5_is_without_replacement_and_counts_finite_bins_only(self):
        r = ranked([0.]*10, 5)
        expected = 1-math.comb(7, 5)/math.comb(10, 5)
        self.assertAlmostEqual(r["random_finite_near_hit"].item(), .3)
        self.assertAlmostEqual(r["random_finite_top5_near_hit"].item(), expected)
        sparse = ranked([float("inf"), 0., 0., float("inf"), 0., 0., 0., 0.], 0)
        self.assertEqual(sparse["finite_candidates"].item(), 6)
        self.assertAlmostEqual(sparse["random_finite_top5_near_hit"].item(), 5/6)

    def test_no_evidence_is_excluded_from_error_and_ranking_summaries(self):
        fields = as_numpy(ranked([float("nan"), float("inf"), -float("inf")], 1))
        arr = {"methods": {"cost": fields},
               "height_errors": {"plane": np.array([[17.]]),
                                 "prior": np.array([[19.]]), "learned": np.array([[20.]])}}
        m = describe(arr, {"all": np.ones((1, 1), bool)})["all"]["methods"]["cost"]
        self.assertEqual(m["finite_candidates"]["mean"], 0)
        self.assertEqual(m["any_finite"]["mean"], 0)
        self.assertEqual(m["cost_min_height_error"]["n"], 0)
        self.assertIsNone(m["cost_min_height_error"]["mean"])
        self.assertEqual(m["near_top5_possible"]["n"], 0)
        self.assertEqual(m["random_finite_top5_near_hit"]["n"], 0)
        for score in m["common_nearest_comparable_errors"].values():
            self.assertEqual(score["n"], 0)

    def test_common_error_mask_does_not_reward_dropping_missing_gt_bin(self):
        values = torch.arange(3, dtype=torch.float64)
        cost = torch.tensor([[[2., 0.]], [[0., float("inf")]], [[1., 1.]]], dtype=torch.float64)
        truth = torch.ones((1, 2), dtype=torch.float64)
        fields = as_numpy(rank_cost(cost, values, truth))
        arr = {"methods": {"cost": fields},
               "height_errors": {"plane": np.array([[10., 1000.]]),
                                 "prior": np.array([[2., 1000.]]), "learned": np.array([[1., 1000.]])}}
        m = describe(arr, {"all": np.ones((1, 2), bool)})["all"]["methods"]["cost"]
        self.assertEqual(m["nearest_finite"]["mean"], .5)
        self.assertEqual(m["neighborhood_finite"]["mean"], 1)
        self.assertEqual(m["near_top5_possible"]["n"], 2)
        errors = m["common_nearest_comparable_errors"]
        for item in errors.values():
            self.assertEqual(item["n"], 1)
        self.assertEqual(errors["cost_min"]["mean"], 0)
        self.assertEqual(errors["plane"]["mean"], 10)
        self.assertEqual(errors["prior"]["mean"], 2)
        self.assertEqual(errors["learned"]["mean"], 1)

    def test_top5_and_random_use_same_any_finite_denominator(self):
        # A: GT is finite and best. B: some cost evidence, but all GT-near bins
        # unavailable. C: no finite evidence. B must count as a miss, not vanish.
        cost = torch.full((9, 1, 3), float("inf"), dtype=torch.float64)
        cost[:, 0, 0] = torch.arange(1, 10, dtype=torch.float64)
        cost[4, 0, 0] = 0.
        cost[[0, 1, 7, 8], 0, 1] = torch.tensor([1., 2., 3., 4.], dtype=torch.float64)
        fields = as_numpy(rank_cost(cost, torch.arange(9, dtype=torch.float64),
                                    torch.full((1, 3), 4., dtype=torch.float64)))
        arr = {"methods": {"cost": fields}, "height_errors": {"plane": np.zeros((1, 3))}}
        metrics = describe(arr, {"all": np.ones((1, 3), bool)})["all"]["methods"]["cost"]
        for key in ("nearest_top5_possible", "nearest_top5_guaranteed",
                    "near_top5_possible", "near_top5_guaranteed", "random_finite_top5_near_hit"):
            self.assertEqual(metrics[key]["n"], 2, key)
        self.assertEqual(metrics["near_top5_possible"]["mean"], .5)
        self.assertEqual(metrics["near_top5_guaranteed"]["mean"], .5)
        self.assertAlmostEqual(metrics["random_finite_top5_near_hit"]["mean"], 10/21)
        self.assertEqual(metrics["near_rank_best"]["n"], 1)
        self.assertEqual(metrics["nearest_rank_best"]["n"], 1)
        self.assertEqual(metrics["finite_candidates"]["n"], 3)

    def test_masked_pool_renormalizes_without_fake_zero_neighbors(self):
        raw = torch.full((1, 3, 3), 999., dtype=torch.float64)
        comparable = torch.zeros_like(raw, dtype=torch.bool)
        raw[0, 1, 1], comparable[0, 1, 1] = 2., True
        result = pooled_cost(raw, comparable)
        self.assertAlmostEqual(result[0, 1, 1].item(), 2)
        self.assertTrue(torch.isinf(result[~comparable]).all())

    def test_masked_pool_nonfinite_missing_neighbors_do_not_poison_center(self):
        raw = torch.full((1, 3, 3), float("nan"), dtype=torch.float64)
        comparable = torch.zeros_like(raw, dtype=torch.bool)
        raw[0, 0, 0] = float("inf")
        raw[0, 1, 1], comparable[0, 1, 1] = 2., True
        result = pooled_cost(raw, comparable)
        self.assertAlmostEqual(result[0, 1, 1].item(), 2)
        self.assertTrue(torch.isinf(result[~comparable]).all())

    def test_visibility_regions_preserve_unknown_and_invalid_target_labels(self):
        base = np.array([[True, True, True, True, False]])
        bounds = np.ones((3, 1, 5), dtype=bool)
        bounds[1:, 0, 3] = False
        known = np.ones_like(bounds)
        residual = np.array([[[0., 0., 0., 0., 0.]],
                             [[0., 2., np.nan, 0., 0.]],
                             [[2., -2., 2., 0., 0.]]])
        r = regions(base, bounds, known, residual, 1.)
        self.assertTrue(r["visible_ge2"][0, 0])
        self.assertTrue(r["visible_ge2_with_occluded"][0, 0])
        self.assertTrue(r["known_coverage_ge2_visible_lt2"][0, 1])
        self.assertTrue(r["any_front_mismatch"][0, 1])
        self.assertTrue(r["coverage_ge2_unknown_depth"][0, 2])
        self.assertFalse(r["known_coverage_ge2_visible_lt2"][0, 2])
        self.assertTrue(r["coverage_lt2"][0, 3])
        for mask in r.values():
            self.assertFalse(mask[0, 4])

    def test_boolean_and_empty_statistics_are_serializable(self):
        a = stat(np.array([True, False]), np.array([True, True]))
        self.assertEqual(a["n"], 2)
        self.assertEqual(a["mean"], .5)
        self.assertEqual(a["median"], .5)
        self.assertAlmostEqual(a["p90"], .9)
        empty = stat(np.array([float("nan")]), np.array([True]))
        self.assertEqual(empty, {"n": 0, "mean": None, "median": None, "p90": None})


if __name__ == "__main__":
    unittest.main()
