import unittest

import numpy as np

from bev.depth_boundary_metrics import boundary_breakdown, depth_boundary_mask


class SourceDepthBoundaryMetricsTests(unittest.TestCase):
    def test_eight_unit_step_marks_both_sides_but_diagonals_do_not_count(self):
        # The upper right and lower left differ by > 8 only diagonally.
        depth = np.array([[10., 5., 5.], [17., 10., 18.]])
        boundary = depth_boundary_mask(depth, np.ones_like(depth, dtype=bool))
        np.testing.assert_array_equal(boundary, [[False, False, True], [False, True, True]])

    def test_invalid_neighbors_never_create_depth_edges(self):
        depth = np.array([[20., np.nan, 90., 100., 0.]])
        valid = np.array([[True, True, False, True, True]])
        self.assertFalse(depth_boundary_mask(depth, valid).any())

    def test_pooled_errors_and_empty_region(self):
        errors = np.array([2., 8., 0., 2.])
        result = boundary_breakdown(errors, np.array([True, True, False, False]))
        self.assertEqual(result['boundary']['valid_pixels'], 2)
        self.assertEqual(result['boundary']['mae'], 5.)
        self.assertAlmostEqual(result['boundary']['p90'], 7.4)
        self.assertEqual(result['boundary']['within_2'], .5)
        self.assertEqual(result['non_boundary']['within_2'], 1.)
        empty = boundary_breakdown(errors, np.zeros_like(errors, dtype=bool))
        self.assertEqual(empty['boundary'], dict(valid_pixels=0, mae=None, p90=None, within_2=None))
