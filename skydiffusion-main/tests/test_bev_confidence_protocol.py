"""Protocol tests for train-only confidence calibration and frozen validation."""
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
import tools.check_bev_confidence as protocol


def synthetic_data():
    areas = ("area1", "area4", "area5", "area6")
    x = np.tile(np.arange(10, dtype=float), 4)
    data = {
        "area": np.repeat(areas, 10), "eligible": np.ones(40, bool), "valid": np.ones(40, bool),
        "score_good": x.copy(), "score_bad": -x,
        "matching_error": np.where(x >= 5, 2., 20.),
        "learned_error": np.full(40, 5.),
        "winner_support": np.where(x >= 5, 3, 2),
        "finite_count": np.where(x >= 5, 15, 7),
    }
    samples = [{"id": "train_"+a, "area": a, "start": i*10, "end": (i+1)*10}
               for i, a in enumerate(areas)]
    return data, samples


class FakeModel:
    def eval(self):
        return self

    def load_state_dict(self, state):
        return None


class ConfidenceProtocolTests(unittest.TestCase):
    def test_each_loao_threshold_excludes_held_area(self):
        data, _ = synthetic_data()
        data["eligible"][0] = False
        calls = []
        original = protocol.select_threshold

        def record(scores, eligible, fraction):
            calls.append((scores.copy(), eligible.copy(), fraction))
            return original(scores, eligible, fraction)

        with patch.object(protocol, "select_threshold", side_effect=record):
            policy = protocol.calibrate(data)
        names = sorted(k[6:] for k in data if k.startswith("score_"))
        areas = sorted(set(data["area"]))
        for score_i, name in enumerate(names):
            for area_i, area in enumerate(areas):
                for fraction_i, fraction in enumerate(protocol.SELECTION_FRACTIONS):
                    i = score_i*len(areas)*len(protocol.SELECTION_FRACTIONS)+area_i*2+fraction_i
                    scores, mask, requested = calls[i]
                    expected = data["eligible"] & (data["area"] != area)
                    np.testing.assert_array_equal(scores, data["score_"+name])
                    np.testing.assert_array_equal(mask, expected)
                    self.assertEqual(requested, fraction)
                    expected_threshold = original(scores, expected, fraction)
                    actual = policy["candidates"][name]["folds"][area_i]["points"][fraction_i]["calibration"]
                    self.assertEqual(actual, expected_threshold)
        # Final threshold fitting uses every eligible training score.
        for _, mask, _ in calls[len(names)*len(areas)*2:]:
            np.testing.assert_array_equal(mask, data["eligible"])

    def test_gt_validity_changes_risk_not_any_threshold(self):
        data, _ = synthetic_data()
        altered = copy.deepcopy(data)
        altered["valid"][1::2] = False
        first, second = protocol.calibrate(data), protocol.calibrate(altered)
        self.assertEqual(first["selected_score"], "good")
        self.assertEqual(second["selected_score"], "good")
        self.assertEqual(first["thresholds"], second["thresholds"])
        for name in first["candidates"]:
            for a, b in zip(first["candidates"][name]["folds"], second["candidates"][name]["folds"]):
                for pa, pb in zip(a["points"], b["points"]):
                    self.assertEqual(pa["calibration"], pb["calibration"])
        original_n = first["candidates"]["good"]["folds"][0]["points"][0]["evaluation"]["matching"]["n"]
        altered_n = second["candidates"]["good"]["folds"][0]["points"][0]["evaluation"]["matching"]["n"]
        self.assertGreater(original_n, altered_n)

    def test_equal_area_objective_and_deterministic_name_tie(self):
        data, _ = synthetic_data()
        data["score_a_clone"] = data["score_good"].copy()
        policy = protocol.calibrate(data)
        self.assertEqual(policy["selected_score"], "a_clone")
        self.assertTrue(policy["train_oof_gate_passed"])
        item = policy["candidates"]["a_clone"]
        self.assertEqual(item["positive_bad10_areas"], 4)
        self.assertAlmostEqual(item["mean_bad10_reduction"],
                               np.mean([fold["mean_bad10_reduction"] for fold in item["folds"]]))

    def test_empty_held_selection_disqualifies_only_that_score(self):
        data, _ = synthetic_data()
        data["score_bad"] = np.tile(np.arange(10, dtype=float), 4)
        data["score_bad"][data["area"] == "area1"] -= 1000
        policy = protocol.calibrate(data)
        self.assertEqual(policy["selected_score"], "good")
        self.assertFalse(policy["candidates"]["bad"]["complete_folds"])
        first = policy["candidates"]["bad"]["folds"][0]["points"][0]
        self.assertEqual(first["evaluation"]["selected_score_pixels"], 0)
        self.assertIsNone(first["bad10_reduction"])

    def test_all_incomplete_folds_produce_explicit_failed_policy(self):
        data, _ = synthetic_data()
        data["valid"][:] = False
        policy = protocol.calibrate(data)
        self.assertIsNone(policy["selected_score"])
        self.assertFalse(policy["train_oof_gate_passed"])
        self.assertEqual(policy["thresholds"], {})
        self.assertIn("failure", policy)

    def test_validation_uses_selected_score_and_frozen_thresholds_without_refitting(self):
        train, _ = synthetic_data()
        policy = protocol.calibrate(train)
        frozen = copy.deepcopy(policy)
        validation = copy.deepcopy(train)
        validation["score_good"] += 100.  # Domain shift: frozen thresholds select all, not requested 40%.
        validation["matching_error"][:] = 100.
        validation["valid"][::2] = False
        # No other candidate scores are even needed at evaluation time.
        del validation["score_bad"]
        samples = [{"id": "val", "area": "area2", "start": 0, "end": 40}]
        with patch.object(protocol, "select_threshold", side_effect=AssertionError("Validation refit")), \
             patch.object(protocol, "calibrate", side_effect=AssertionError("Validation selected a score")):
            report = protocol.evaluate_policy(validation, samples, policy)
        self.assertEqual(policy, frozen)
        for row in report["frozen_threshold_curve"]:
            key = str(row["requested_train_keep"])
            self.assertEqual(row["frozen_threshold"], policy["thresholds"][key]["threshold"])
            self.assertEqual(row["selected_score_pixels"], 40)
            self.assertEqual(row["eligible_coverage"], 1.)
            self.assertEqual(row["matching"]["n"], 20)
            self.assertEqual(row["matching"]["mae"], 100.)

    def _mock_main(self, data, samples, validation_should_run):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run, output = base/"run", base/"output"
            run.mkdir()
            contract = {"model": {}}
            meta = {"contract": contract}
            (run/"run_config.json").write_text(json.dumps(meta), encoding="utf-8")
            (run/"last.pt").write_bytes(b"fake-test-checkpoint")
            state = {"kind": "multiview_height", "step": 2000, "contract": contract, "model": {}}
            seen = []

            def fake_collect(model, observed_contract, observed_meta, split, directory):
                seen.append(split)
                if split == "val":
                    self.assertTrue(validation_should_run)
                    policy_path = directory/"policy.json"
                    self.assertTrue(policy_path.is_file())
                    frozen = json.loads(policy_path.read_text(encoding="utf-8"))
                    self.assertEqual(frozen["selected_score"], "good")
                    # Validation labels oppose training score ordering; selection must remain good.
                    val = copy.deepcopy(data)
                    val["matching_error"] = 22. - data["matching_error"]
                    return val, samples
                return copy.deepcopy(data), samples

            argv = ["check_bev_confidence.py", "--run", str(run), "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.object(protocol.torch, "load", return_value=state), \
                 patch.object(protocol, "MultiViewHeightWarp", return_value=FakeModel()), \
                 patch.object(protocol, "collect", side_effect=fake_collect), \
                 patch.object(protocol, "calibrate", wraps=protocol.calibrate) as calibration, \
                 patch.object(protocol, "plot_curves"):
                protocol.main()
            calibration.assert_called_once()
            self.assertEqual(seen, ["train", "val"] if validation_should_run else ["train"])
            report = json.loads((output/"report.json").read_text(encoding="utf-8"))
            policy = json.loads((output/"policy.json").read_text(encoding="utf-8"))
            self.assertEqual(report["policy"], policy)
            self.assertEqual(report["policy_sha256"], protocol.digest(output/"policy.json"))
            return report

    def test_main_freezes_train_policy_on_disk_before_any_validation_collection(self):
        data, samples = synthetic_data()
        report = self._mock_main(data, samples, validation_should_run=True)
        self.assertEqual(report["policy"]["selected_score"], "good")
        self.assertEqual(set(report["splits"]), {"train", "val"})

    def test_main_does_not_read_validation_when_training_calibration_fails(self):
        data, samples = synthetic_data()
        data["valid"][:] = False
        report = self._mock_main(data, samples, validation_should_run=False)
        self.assertEqual(report["splits"], {})
        self.assertIn("validation unopened", report["status"])


if __name__ == "__main__":
    unittest.main()
