"""Protocol checks for the six fixed training-only fusion admission rules."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.calibrate_bev_fusion as protocol


def synthetic_data():
    x = np.tile(np.arange(100, dtype=float), 4)
    return {
        "area": np.repeat(["area1", "area4", "area5", "area6"], 100),
        "eligible": np.ones(400, bool), "valid": np.ones(400, bool),
        "score_negative_min_cost": x,
        "winner_support": np.where(x >= 50, 3, 2),
        "matching_error": np.full(400, 1.), "learned_error": np.full(400, 2.),
    }


class FusionCalibrationTests(unittest.TestCase):
    def test_exact_six_candidates_and_highest_coverage_admission(self):
        result = protocol.calibrate_fusion(synthetic_data())
        expected = {support+"_keep"+str(fraction) for support in ("any", "three")
                    for fraction in (10, 20, 40)}
        self.assertEqual(set(result["candidates"]), expected)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["selected_name"], "any_keep40")
        self.assertEqual(result["threshold"], 60.)
        self.assertEqual(result["final_calibration"]["finite_eligible_count"], 400)
        self.assertEqual(result["candidates"]["any_keep40"]["mean_held_coverage"], .4)
        self.assertEqual(result["candidates"]["three_keep40"]["mean_held_coverage"], .2)

    def test_each_threshold_excludes_held_area_and_uses_own_support_population(self):
        data = synthetic_data()
        data["eligible"][7] = False
        calls = []
        original = protocol.select_threshold

        def record(scores, eligible, fraction):
            calls.append((scores.copy(), eligible.copy(), fraction))
            return original(scores, eligible, fraction)

        with patch.object(protocol, "select_threshold", side_effect=record):
            result = protocol.calibrate_fusion(data)
        self.assertEqual(len(calls), 25)  # 6 rules x 4 folds plus one final train fit.
        call_i = 0
        for row in result["candidates"].values():
            eligible = data["eligible"] & ((data["winner_support"] == 3)
                                           if row["support"] == "three" else True)
            for fold in row["folds"]:
                scores, observed_mask, fraction = calls[call_i]
                call_i += 1
                expected = eligible & (data["area"] != fold["area"])
                np.testing.assert_array_equal(observed_mask, expected)
                np.testing.assert_array_equal(scores, data["score_negative_min_cost"])
                self.assertEqual(fraction, row["requested_calibration_keep"])
                self.assertEqual(fold["calibration"], original(scores, expected, fraction))
        _, final_mask, _ = calls[-1]
        np.testing.assert_array_equal(final_mask, data["eligible"])

    def test_gt_validity_and_error_labels_never_enter_quantile_fitting(self):
        data = synthetic_data()
        changed = copy.deepcopy(data)
        changed["valid"][::2] = False
        changed["matching_error"][:] = .5
        changed["learned_error"][:] = 100.
        first, second = protocol.calibrate_fusion(data), protocol.calibrate_fusion(changed)
        self.assertEqual(first["threshold"], second["threshold"])
        self.assertEqual(first["final_calibration"], second["final_calibration"])
        for name in first["candidates"]:
            for a, b in zip(first["candidates"][name]["folds"], second["candidates"][name]["folds"]):
                self.assertEqual(a["calibration"], b["calibration"])
                self.assertGreater(a["matching"]["n"], b["matching"]["n"])

    def test_coverage_denominator_is_all_valid_gt_in_the_held_area(self):
        data = synthetic_data()
        selected = np.zeros(400, bool)
        selected[95:100] = True
        data["eligible"][:] = False
        data["eligible"][95:100] = True
        row = protocol.paired_summary(data, selected, data["area"] == "area1")
        self.assertEqual(row["population_valid_pixels"], 100)
        self.assertEqual(row["matching"]["n"], 5)
        self.assertEqual(row["coverage_valid_in_range"], .05)
        self.assertTrue(row["passed"])  # Exactly the predeclared 5% boundary passes.
        selected[95] = False
        row = protocol.paired_summary(data, selected, data["area"] == "area1")
        self.assertEqual(row["coverage_valid_in_range"], .04)
        self.assertIn("coverage_below_5_percent", row["reasons"])

    def test_paired_metrics_use_identical_selected_valid_population(self):
        data = synthetic_data()
        selected = np.zeros(400, bool)
        selected[[0, 1, 2, 100]] = True
        data["valid"][2] = False
        data["matching_error"][:] = 999.
        data["learned_error"][:] = .1
        data["matching_error"][[0, 1]] = [1., 3.]
        data["learned_error"][[0, 1]] = [4., 8.]
        row = protocol.paired_summary(data, selected, data["area"] == "area1")
        self.assertEqual(row["selected_pixels"], 3)
        self.assertEqual(row["population_valid_pixels"], 99)
        self.assertEqual(row["matching"]["n"], 2)
        self.assertEqual(row["learned"]["n"], 2)
        self.assertEqual(row["matching"]["mae"], 2.)
        self.assertEqual(row["learned"]["mae"], 6.)
        self.assertAlmostEqual(row["matching"]["p90"], 2.8)
        self.assertAlmostEqual(row["coverage_valid_in_range"], 2/99)

    def test_nonfinite_selected_paired_errors_raise_instead_of_changing_masks(self):
        for key in ("matching_error", "learned_error"):
            for invalid in (np.nan, np.inf):
                with self.subTest(key=key, invalid=invalid):
                    data = synthetic_data()
                    selected = data["area"] == "area1"
                    data[key][0] = invalid
                    with self.assertRaisesRegex(ValueError, "finite paired errors"):
                        protocol.paired_summary(data, selected, selected)

    def test_every_metric_and_every_held_area_are_required(self):
        # Matching lowers MAE but its tail is worse; the P90 guard must reject it.
        data = synthetic_data()
        held = data["area"] == "area1"
        data["matching_error"][held] = np.repeat([0., 9.], [80, 20])
        data["learned_error"][held] = 2.
        tail = protocol.paired_summary(data, held, held)
        self.assertLess(tail["matching"]["mae"], tail["learned"]["mae"])
        self.assertIn("p90_increased", tail["reasons"])
        self.assertNotIn("bad10_increased", tail["reasons"])

        # A small >10 tail can worsen bad10 without worsening P90 or mean.
        data["matching_error"][held] = np.repeat([0., 11.], [95, 5])
        bad = protocol.paired_summary(data, held, held)
        self.assertIn("bad10_increased", bad["reasons"])
        self.assertNotIn("p90_increased", bad["reasons"])

        # One held area with equal MAE is enough to reject every candidate.
        data = synthetic_data()
        data["matching_error"][held] = data["learned_error"][held]
        result = protocol.calibrate_fusion(data)
        self.assertFalse(result["accepted"])
        for row in result["candidates"].values():
            self.assertIn("mae_not_improved", row["folds"][0]["reasons"])
            self.assertTrue(all(fold["passed"] for fold in row["folds"][1:]))

    def test_failed_calibration_has_no_threshold_or_fallback_rule(self):
        data = synthetic_data()
        data["matching_error"][:] = 3.
        result = protocol.calibrate_fusion(data)
        self.assertFalse(result["accepted"])
        self.assertIsNone(result["selected_name"])
        self.assertIsNone(result["support"])
        self.assertIsNone(result["threshold"])
        self.assertNotIn("final_calibration", result)
        self.assertTrue(all(not x["passed"] for x in result["candidates"].values()))
        data["valid"][:] = False
        empty = protocol.calibrate_fusion(data)
        self.assertFalse(empty["accepted"])
        self.assertIn("empty_selection", empty["candidates"]["any_keep10"]["folds"][0]["reasons"])

    def test_equal_coverage_ties_use_fixed_name_and_keep_score_ties_together(self):
        data = synthetic_data()
        data["winner_support"][:] = 3
        result = protocol.calibrate_fusion(data)
        self.assertEqual(result["selected_name"], "any_keep40")
        data["score_negative_min_cost"][:] = 1.
        tied = protocol.calibrate_fusion(data)
        self.assertEqual(tied["selected_name"], "any_keep10")
        self.assertEqual(tied["final_calibration"]["actual_keep_fraction"], 1.)
        self.assertTrue(all(row["mean_held_coverage"] == 1. for row in tied["candidates"].values()))

    def test_only_expected_training_areas_are_allowed(self):
        data = synthetic_data()
        data["area"][0] = "area2"
        with self.assertRaisesRegex(ValueError, "training areas only"):
            protocol.calibrate_fusion(data)

    def test_main_opens_train_cache_only_and_records_failed_policy(self):
        data = synthetic_data()
        data["matching_error"][:] = 3.
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run, output = base/"confidence", base/"output"
            run.mkdir()
            previous = {"selected_score": "negative_min_cost", "checkpoint_sha256": "fake-checkpoint-hash",
                        "contract": {"seed": 42}}
            (run/"policy.json").write_text(json.dumps(previous), encoding="utf-8")
            np.savez(run/"train_cache.npz", **data)
            # A poisoned validation file would fail if the program accidentally opened it.
            (run/"val_cache.npz").write_bytes(b"not a numpy archive")
            opened = []
            original = np.load

            def load_training_only(path, *args, **kwargs):
                opened.append(Path(path))
                self.assertEqual(Path(path), run/"train_cache.npz")
                return original(path, *args, **kwargs)

            argv = ["calibrate_bev_fusion.py", "--confidence-run", str(run), "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.object(protocol.np, "load", side_effect=load_training_only):
                protocol.main()
            self.assertEqual(opened, [run/"train_cache.npz"])
            result = json.loads((output/"policy.json").read_text(encoding="utf-8"))
            self.assertFalse(result["accepted"])
            self.assertIsNone(result["selected_name"])
            self.assertEqual(result["train_cache_sha256"], protocol.digest(run/"train_cache.npz"))
            self.assertEqual(result["parent_policy_sha256"], protocol.digest(run/"policy.json"))
            self.assertEqual(set(p.name for p in output.iterdir()), {"policy.json"})


if __name__ == "__main__":
    unittest.main()
