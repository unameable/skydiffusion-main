"""Training-only source-depth oracle protocol, independent of real EXR files."""
import copy
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.check_bev_source_depth as protocol


def assessment_data():
    data = {
        "valid": np.array([True]*10+[False, True]),
        "matching_error": np.array([0., 1.5625, 1.5625001, 10., 10.0001, 20., 2., 30., 200., 40., 7., 8.]),
        "learned_error": np.array([2., 3., 4., 8., 6., 7., 8., 9., 10., 11., 12., 13.]),
    }
    population = np.arange(12) < 8
    gate = {
        "accepted": np.array([True, False, True, False, False, True, True, False, True, False, True, False]),
        "in_bounds_count": np.array([3, 3, 3, 1, 3, 2, 3, 1, 3, 3, 3, 3]),
        "comparable_count": np.array([3, 1, 3, 1, 2, 2, 3, 0, 3, 2, 3, 3]),
        "agreement_count": np.array([2, 1, 2, 1, 0, 2, 2, 0, 2, 1, 2, 1]),
    }
    return data, population, gate


class SourceDepthAssessmentTests(unittest.TestCase):
    def test_error_boundaries_and_each_retention_denominator(self):
        data, population, gate = assessment_data()
        row = protocol.assess(data, population, gate)
        self.assertEqual(row["inference_population_pixels"], 8)
        self.assertEqual(row["evaluable_population_pixels"], 8)
        self.assertEqual(row["accepted_inference_pixels"], 4)
        self.assertEqual(row["accepted_evaluable_pixels"], 4)
        self.assertEqual(row["bad10_population_pixels"], 3)
        self.assertEqual(row["bad10_rejected_pixels"], 2)
        self.assertAlmostEqual(row["bad10_rejection_fraction"], 2/3)
        self.assertEqual(row["good_le10_population_pixels"], 5)  # Exactly 10 is good.
        self.assertEqual(row["good_le10_retention_fraction"], 3/5)
        self.assertEqual(row["precise_le_half_bin_pixels"], 2)  # 1.5625001 is not precise.
        self.assertEqual(row["precise_le_half_bin_retention_fraction"], .5)
        self.assertEqual(row["retained_population_fraction"], .5)
        self.assertEqual(row["retained_inference_population_fraction"], .5)
        self.assertAlmostEqual(row["accepted_full_inference_grid_fraction"], 4/12)
        self.assertAlmostEqual(row["accepted_full_valid_grid_fraction"], 4/11)

    def test_accepted_rejected_compare_identical_masks_and_hybrid_respects_population(self):
        data, population, gate = assessment_data()
        row = protocol.assess(data, population, gate)
        for prefix, indexes in (("accepted", [0, 2, 5, 6]), ("rejected", [1, 3, 4, 7])):
            matching = row[prefix+"_matching"]
            learned = row[prefix+"_learned_same_mask"]
            self.assertEqual(matching["n"], len(indexes))
            self.assertEqual(learned["n"], len(indexes))
            self.assertAlmostEqual(matching["mae"], data["matching_error"][indexes].mean())
            self.assertAlmostEqual(matching["p90"], np.percentile(data["matching_error"][indexes], 90))
            self.assertAlmostEqual(learned["mae"], data["learned_error"][indexes].mean())
        expected = data["learned_error"].copy()
        expected[[0, 2, 5, 6]] = data["matching_error"][[0, 2, 5, 6]]
        self.assertAlmostEqual(row["oracle_hybrid_full_valid_grid"]["mae"], expected[data["valid"]].mean())
        # The gate passes index 8, but it is outside the frozen population.
        self.assertEqual(expected[8], 10.)
        self.assertEqual(row["oracle_hybrid_full_valid_grid"]["n"], 11)

    def test_gt_validity_changes_evaluation_only_without_mutating_selection_or_gate(self):
        data, population, gate = assessment_data()
        frozen_population, frozen_gate = population.copy(), copy.deepcopy(gate)
        first = protocol.assess(data, population, gate)
        data["valid"][[0, 4]] = False
        second = protocol.assess(data, population, gate)
        for key in ("inference_population_pixels", "accepted_inference_pixels",
                    "retained_inference_population_fraction", "accepted_full_inference_grid_fraction",
                    "inference_rejection_counts"):
            self.assertEqual(first[key], second[key])
        self.assertEqual(second["accepted_evaluable_pixels"], 3)
        self.assertEqual(second["evaluable_population_pixels"], 6)
        np.testing.assert_array_equal(population, frozen_population)
        for key in gate:
            np.testing.assert_array_equal(gate[key], frozen_gate[key])

    def test_rejection_reasons_partition_inference_population(self):
        data, population, gate = assessment_data()
        row = protocol.assess(data, population, gate)
        self.assertEqual(row["inference_rejection_counts"], {
            "model_bounds_lt2": 2, "bounds_ge2_known_depth_lt2": 1,
            "known_depth_ge2_agreement_lt2": 1})
        self.assertEqual(sum(row["inference_rejection_counts"].values())+row["accepted_inference_pixels"], 8)
        # The older evaluable fractions overlap: unknown includes out-of-bounds points.
        self.assertEqual(row["fewer_than_two_model_in_bounds_fraction"], 2/8)
        self.assertEqual(row["fewer_than_two_known_depths_fraction"], 3/8)

    def test_area_mask_sets_full_grid_denominator_not_selected_denominator(self):
        data, population, gate = assessment_data()
        area = np.arange(12) < 6
        row = protocol.assess(data, population, gate, area)
        self.assertEqual(row["inference_population_pixels"], 6)
        self.assertEqual(row["accepted_inference_pixels"], 3)
        self.assertEqual(row["accepted_full_inference_grid_fraction"], .5)
        self.assertEqual(row["accepted_full_valid_grid_fraction"], .5)
        self.assertEqual(row["oracle_hybrid_full_valid_grid"]["n"], 6)

    def test_empty_population_and_absent_error_categories_are_explicit(self):
        data, population, gate = assessment_data()
        row = protocol.assess(data, np.zeros_like(population), gate)
        self.assertIsNone(row["bad10_rejection_fraction"])
        self.assertIsNone(row["good_le10_retention_fraction"])
        self.assertIsNone(row["precise_le_half_bin_retention_fraction"])
        self.assertIsNone(row["retained_population_fraction"])
        self.assertEqual(row["accepted_full_inference_grid_fraction"], 0.)
        self.assertEqual(row["accepted_matching"]["n"], 0)
        self.assertEqual(row["oracle_hybrid_full_valid_grid"], row["original_learned_full_valid_grid"])
        data["valid"][:] = False
        row = protocol.assess(data, population, gate)
        self.assertEqual(row["accepted_inference_pixels"], 4)
        self.assertIsNone(row["accepted_full_valid_grid_fraction"])
        self.assertEqual(row["accepted_evaluable_pixels"], 0)

    def test_nonfinite_valid_labels_fail_instead_of_silently_changing_paired_masks(self):
        for key, index in (("matching_error", 0), ("learned_error", 0), ("learned_error", 8)):
            with self.subTest(key=key, index=index):
                data, population, gate = assessment_data()
                data[key][index] = np.nan
                with self.assertRaisesRegex(ValueError, "Nonfinite valid"):
                    protocol.assess(data, population, gate)
        data, population, gate = assessment_data()
        data["matching_error"][8] = np.nan  # Unselected MAP is not used by the hybrid.
        protocol.assess(data, population, gate)


class SourceDepthMainProtocolTests(unittest.TestCase):
    def run_synthetic_main(self, remove_gt=False):
        import tools.bev_source_depth_gate as gate_module
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output, dataset_root = root/"confidence", root/"output", root/"dataset"
            source.mkdir()
            manifest = root/"train_manifest.json"
            manifest.write_text("synthetic training manifest", encoding="utf-8")
            areas = np.repeat(["area1", "area4", "area5", "area6"], 16)
            records = [{"sample_id": str(a)+"_sample"+str(i), "area": str(a),
                        "target": {"name": str(i)+".png"}} for i, a in enumerate(areas)]
            slices = [{"id": r["sample_id"], "area": r["area"], "start": 4*i, "end": 4*i+4}
                      for i, r in enumerate(records)]
            for rec in records[:4]:
                image_path = dataset_root/rec["area"]/"images"/rec["target"]["name"]
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 2), "gray").save(image_path)
            data = {"area": np.repeat(areas, 4), "eligible": np.ones(256, bool),
                    "valid": np.ones(256, bool), "score_negative_min_cost": np.tile(np.arange(4.), 64),
                    "matching_height": 700.+np.arange(256)/4,
                    "matching_error": np.full(256, 3.), "learned_error": np.full(256, 4.)}
            data["eligible"][0] = False
            data["matching_height"][1] = np.nan
            data["valid"][1] = False
            if remove_gt:
                data["valid"][::2] = False
            contract = {"model": {"match_stride": 2, "z_min": 700., "z_max": 850., "height_bins": 49},
                        "image_hw": [2, 8], "num_views": 3, "train_root": str(dataset_root),
                        "train_manifest_sha256": protocol.digest(manifest), "train_indices": list(range(64))}
            policy = {"selected_score": "negative_min_cost", "contract": contract,
                      "thresholds": {"0.4": {"threshold": 2., "kept_count": 128}}}
            (source/"policy.json").write_text(json.dumps(policy), encoding="utf-8")
            (source/"train_samples.json").write_text(json.dumps(slices), encoding="utf-8")
            np.savez(source/"train_cache.npz", **data)
            (source/"val_cache.npz").write_bytes(b"poisoned validation cache")
            fake_dataset = SimpleNamespace(root=dataset_root, samples=records)
            calls, reads, previews = [], [], []

            def fake_guard(ds, index, predicted_height, valid_candidate, tolerance):
                self.assertIs(ds, fake_dataset)
                sl = slice(4*index, 4*index+4)
                expected_height = data["matching_height"][sl].reshape(1, 4)
                expected_candidate = data["eligible"][sl].reshape(1, 4) & np.isfinite(expected_height)
                np.testing.assert_array_equal(predicted_height, expected_height)
                np.testing.assert_array_equal(valid_candidate, expected_candidate)
                calls.append((index, tolerance, predicted_height.copy(), valid_candidate.copy()))
                accepted = valid_candidate & np.array([[True, False, True, False]])
                return {"accepted": accepted, "agreement_count": accepted.astype(int)*2,
                        "comparable_count": valid_candidate.astype(int)*3,
                        "in_bounds_count": valid_candidate.astype(int)*3}

            original_load = np.load

            def train_only_load(path, *args, **kwargs):
                reads.append(Path(path))
                self.assertEqual(Path(path), source/"train_cache.npz")
                return original_load(path, *args, **kwargs)

            argv = ["check_bev_source_depth.py", "--input", str(source), "--train-manifest", str(manifest),
                    "--output", str(output)]
            with patch.object(sys, "argv", argv), \
                 patch.object(protocol, "WHUOMVSDataset", return_value=fake_dataset) as dataset_reader, \
                 patch.object(gate_module, "source_depth_gate", side_effect=fake_guard), \
                 patch.object(protocol.np, "load", side_effect=train_only_load), \
                 patch.object(protocol, "preview", side_effect=lambda path, rows: previews.extend(rows)), \
                 patch("tools.bev_matching_visibility.load_matching_truth", side_effect=AssertionError("Target GT read")), \
                 redirect_stdout(io.StringIO()):
                protocol.main()
            dataset_reader.assert_called_once_with(str(dataset_root), manifest, "train", include_supervision=False,
                                                   image_hw=(2, 8), num_views=3)
            self.assertEqual(reads, [source/"train_cache.npz"])
            report = json.loads((output/"report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["train_cache_sha256"], protocol.digest(source/"train_cache.npz"))
            self.assertEqual(report["parent_policy_sha256"], protocol.digest(source/"policy.json"))
            self.assertEqual(len(previews), 4)
            for i, row in enumerate(previews):
                np.testing.assert_array_equal(row["selected"], [[False, False, True, True]])
            return report, calls

    def test_main_uses_cached_map_only_keeps_fixed_threshold_and_never_reads_val(self):
        report, calls = self.run_synthetic_main()
        self.assertEqual(len(calls), 64*3)
        self.assertEqual({t for _, t, _, _ in calls}, {1., 2., 4.})
        self.assertEqual(report["primary_tolerance"], 2.)
        self.assertTrue(report["oracle"])
        self.assertFalse(report["deployable"])
        self.assertEqual(report["matching_hw"], [1, 4])
        self.assertEqual(report["sample_count"], 64)
        self.assertTrue(any("before upsampling/rendering" in text for text in report["notes"]))
        main = report["results"]["2.0"]["frozen_color40"]["aggregate"]
        self.assertEqual(main["inference_population_pixels"], 128)
        self.assertEqual(main["accepted_inference_pixels"], 64)
        supplementary = report["results"]["2.0"]["all_eligible"]["aggregate"]
        self.assertEqual(supplementary["inference_population_pixels"], 255)

    def test_main_gt_validity_does_not_change_guard_inputs_or_selected_population(self):
        first, first_calls = self.run_synthetic_main()
        second, second_calls = self.run_synthetic_main(remove_gt=True)
        for a, b in zip(first_calls, second_calls):
            self.assertEqual(a[:2], b[:2])
            np.testing.assert_array_equal(a[2], b[2])
            np.testing.assert_array_equal(a[3], b[3])
        for tolerance in first["results"]:
            for population in ("frozen_color40", "all_eligible"):
                a = first["results"][tolerance][population]["aggregate"]
                b = second["results"][tolerance][population]["aggregate"]
                for key in ("inference_population_pixels", "accepted_inference_pixels", "inference_rejection_counts",
                            "retained_inference_population_fraction", "accepted_full_inference_grid_fraction"):
                    self.assertEqual(a[key], b[key])
                self.assertNotEqual(a["accepted_evaluable_pixels"], b["accepted_evaluable_pixels"])


if __name__ == "__main__":
    unittest.main()
