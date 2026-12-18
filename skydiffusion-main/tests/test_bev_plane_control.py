"""Analytic controls for the inverse-warp rather than dataset-specific scenes."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import unittest
import numpy as np
from tools.check_bev_plane_control import render


class FixedPlaneTests(unittest.TestCase):
    def sample(self):
        T = np.diag([1., -1., -1., 1.])
        T[2, 3] = 2
        K = np.array([[2., 0, 2.], [0, 2., 1.], [0, 0, 1.]])
        image = np.arange(3*3*5, dtype=np.float32).reshape(1, 3, 3, 5)/45
        return dict(images=image, K=K[None], c2w=T.copy()[None],
                    target_K=K, target_c2w=T, target_hw=(3, 5))

    def test_half_pixel_translation_and_boundary_fill(self):
        data = self.sample()
        data["c2w"][0, 0, 3] = 0.5
        source = data["images"][0].transpose(1, 2, 0)
        # World Z=0 is two units below either camera; fx=2 and dx=.5
        # imply sampling x_source=x_target-.5, so column zero is outside.
        rgb, inside = render(data, 0.)
        self.assertFalse(inside[:, 0].any())
        self.assertTrue(inside[:, 1:].all())
        np.testing.assert_allclose(rgb[:, 1:], (source[:, 1:]+source[:, :-1])/2, atol=1e-6)
        np.testing.assert_allclose(rgb[:, 0], np.tile(source.mean((0, 1)), (3, 1)), atol=1e-6)

    def test_plane_behind_target_has_no_support(self):
        data = self.sample()
        rgb, inside = render(data, 4.)
        self.assertFalse(inside.any())
        self.assertTrue(np.isfinite(rgb).all())
        np.testing.assert_allclose(rgb, np.broadcast_to(rgb[0, 0], rgb.shape))


if __name__ == "__main__":
    unittest.main()
