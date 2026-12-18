import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from roof_contour_metrics import measure_contours, summarize_profiles


LINE = [(8, 21, 45, 21)]


def step(row):
    image = np.zeros((48, 54, 3))
    image[row:] = [.2, .7, .35]
    return image


class RoofContourTests(unittest.TestCase):
    def test_true_edge_not_approximate_annotation_is_origin(self):
        target = step(20)
        output = measure_contours(target, step(23), LINE)
        self.assertEqual(output['summary']['coverage_of_all'], 1.)
        self.assertEqual(output['summary']['mean_abs_offset_px'], 3.)
        self.assertEqual(output['profiles'][0]['target_offset_from_trace_px'], -1.5)
        self.assertEqual(output['profiles'][0]['signed_offset_px'], 3.)
        flipped = measure_contours(target, step(23), [(45, 21, 8, 21)])
        self.assertEqual(flipped['profiles'][0]['signed_offset_px'], -3.)
        self.assertEqual(flipped['summary']['mean_abs_offset_px'], 3.)

    def test_absent_boundary_and_multiple_edges_are_flagged(self):
        target = step(20)
        for pred, expected in [(np.zeros_like(target), 'prediction_weak'),
                               (step(26), 'prediction_search_limit'),
                               (step(18) - step(21) + step(23), 'prediction_ambiguous')]:
            with self.subTest(expected=expected):
                summary = measure_contours(target, pred, LINE)['summary']
                self.assertEqual(summary['status_counts'][expected], summary['total_profiles'])
                self.assertIsNone(summary['mean_abs_offset_px'])

    def test_support_and_unobservable_reference(self):
        target = step(20)
        valid = np.ones(target.shape[:2], bool)
        valid[:, 15:20] = False
        result = measure_contours(target, target, LINE, valid)
        self.assertEqual(result['summary']['mean_abs_offset_px'], 0)
        self.assertGreater(result['summary']['status_counts']['prediction_unsupported'], 0)
        flat = measure_contours(np.zeros_like(target), target, LINE)
        self.assertEqual(flat['summary']['target_eligible'], 0)
        self.assertIsNone(flat['summary']['coverage_of_eligible'])
        self.assertEqual(summarize_profiles([])['accepted'], 0)


if __name__ == '__main__':
    unittest.main()
