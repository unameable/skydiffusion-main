"""Projection and feature parity tests. Run with python -B test_move_features.py."""
import time
import unittest

import numpy as np

from geometry import SHIFTS, files, geometry, scene, select
from move_features import extract, rays


class TestMoveFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = cls.d = scene(next(p for p in files('train') if p.stem == 'area1_3138'))
        cls.ids, cls.pixels = select(d)
        start = time.perf_counter()
        cls.raw, cls.valid, cls.x = extract(d, cls.ids, cls.pixels, SHIFTS, paired=True)
        cls.elapsed = time.perf_counter() - start

    def test_dimensions_and_rest(self):
        self.assertEqual(self.raw.shape, (579, 7, 52))
        self.assertEqual(self.x.shape, (579, 7, 105))
        self.assertEqual(self.valid.shape, (579, 7))
        self.assertEqual(self.raw.dtype, np.float32)
        self.assertEqual(self.x.dtype, np.float32)
        self.assertEqual(self.valid.dtype, bool)
        self.assertTrue(np.isfinite(self.x).all())
        self.assertTrue(self.valid[:, 0].all())
        self.assertEqual(self.valid[:, 1:].any(axis=1).sum(), 573)
        self.assertTrue((self.x[~self.valid] == 0).all())
        self.assertTrue((self.x[:, 0, 52:] == 0).all())
        raw, valid = extract(self.d, self.ids, self.pixels, [0.])
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(self.raw[:, :1], raw)
        orig = rays.features(self.d, self.ids, self.pixels)
        np.testing.assert_allclose(self.raw[:, 0], orig, atol=2e-6, rtol=0)
        print('area1_3138: 579 x 7 processed in %.3fs, peak original difference %.2g' %
              (self.elapsed, np.abs(self.raw[:, 0] - orig).max()))

    def test_both_directions_against_full_reprojection(self):
        # Reproject every Gaussian after moving one, independently of the
        # query-local sparse update used by the fast feature extractor.
        peak = 0.
        for i, sid in enumerate([2636, 3077, 2998, 2636, 3077, 2998], 1):
            row = np.flatnonzero(self.ids == sid)
            self.assertEqual(len(row), 1)
            self.assertTrue(self.valid[row[0], i])
            delta = np.zeros(len(self.d['centers']))
            delta[sid] = SHIFTS[i]
            moved = dict(self.d)
            moved['centers'], moved['scales'], moved['z'] = geometry(self.d, delta)
            ref = rays.features(moved, self.ids[row], self.pixels[row])
            peak = max(peak, float(np.abs(self.raw[row, i] - ref).max()))
            np.testing.assert_allclose(self.raw[row, i], ref, atol=2e-6, rtol=0)
        print('Six single-splat reprojections, peak difference %.2g' % peak)

    def test_untextured_view_cannot_affect_paired_score(self):
        # In view C, use two different uniform colors. Neither one has a
        # valid match, so they must yield identical common-view inputs.
        row = np.flatnonzero(self.ids == 2636)
        d = dict(self.d, images=self.d['images'].copy())
        d['images'][2] = 0
        _, valid, first = extract(d, self.ids[row], self.pixels[row], SHIFTS, paired=True)
        self.assertTrue(valid.all())
        d['images'][2] = 1
        _, _, other = extract(d, self.ids[row], self.pixels[row], SHIFTS, paired=True)
        np.testing.assert_array_equal(first, other)
        d['images'][1] = 0
        _, valid = extract(d, self.ids[row], self.pixels[row], SHIFTS)
        np.testing.assert_array_equal(valid, [[True] + [False]*6])

    def test_empty_and_infeasible_proposals(self):
        raw, valid, x = extract(self.d, [], [], SHIFTS, paired=True)
        self.assertEqual(raw.shape, (0, 7, 52))
        self.assertEqual(valid.shape, (0, 7))
        self.assertEqual(x.shape, (0, 7, 105))
        _, valid = extract(self.d, self.ids[:2], self.pixels[:2], [0., -200., 200.])
        self.assertFalse(valid[:, 1:].any())
        with self.assertRaises(ValueError):
            extract(self.d, self.ids, self.pixels, [1.])


if __name__ == '__main__':
    unittest.main()
