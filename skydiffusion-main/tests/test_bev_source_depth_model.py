"""Geometry, missing support, gradients and strict source-only IO contracts."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
from PIL import Image
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.source_depth import SourceDepthNet, reference_cost, source_depth_loss
from bev.source_depth_data import SourceDepthDataset, sample_native_depth
from test_bev_multiview import plane_inputs


def small_model():
    return SourceDepthNet(4., 12., depth_bins=5, channels=4, feature_stride=1)


class SourceDepthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_plane_has_minimum_at_camera_z_depth(self):
        data = plane_inputs()
        for reference in range(3):
            cost, count = reference_cost(data['images'], data['K'], data['c2w'],
                                         torch.tensor([4., 8., 12.]), reference)
            interior = cost.mean(1)[0, :, 2:6, 5:7]
            self.assertTrue((count[0, 0, :, 2:6, 5:7] == 2).all())
            self.assertTrue((interior.argmin(0) == 1).all())
            self.assertLess(interior[1].max().item(), 1e-12)
            self.assertGreater(interior[0].min().item(), 1e-6)

    def test_permutation_reorders_depths(self):
        data = plane_inputs()
        perm = [2, 0, 1]
        shuffled = {k: data[k][:, perm] for k in ('images', 'K', 'c2w')}
        model = small_model().eval()
        with torch.no_grad():
            original, reordered = model(data), model(shuffled)
        for key in original:
            torch.testing.assert_close(original[key][:, perm], reordered[key], atol=2e-6, rtol=2e-5)

    def test_missing_support_is_marked_and_finite(self):
        data = plane_inputs((0., 100., 200.))
        model = small_model()
        result = model(data)
        self.assertFalse(result['has_overlap'].any())
        self.assertEqual(result['in_bounds_support'].sum().item(), 0)
        self.assertTrue(torch.isfinite(result['depth']).all())
        self.assertTrue(((result['depth'] >= 4) & (result['depth'] <= 12)).all())

    def test_partially_missing_hypothesis_is_not_a_perfect_match(self):
        data = plane_inputs((0., 3., 4.))
        data['images'][:, 1:] += .15
        cost, count = reference_cost(data['images'], data['K'], data['c2w'],
                                     torch.tensor([4., 8., 12.]), 0)
        missing = (count == 0) & (count > 0).any(2, keepdim=True)
        self.assertTrue(missing.any())
        self.assertTrue((cost.mean(1, keepdim=True)[missing] > 0).all())

    def test_reference_depth_uses_other_images_and_has_gradients(self):
        data = plane_inputs()
        data['images'] = data['images'].clone().requires_grad_()
        model = small_model()
        result = model(data)
        result['depth'][:, 0].mean().backward()
        self.assertGreater(data['images'].grad[:, 1:].abs().sum().item(), 0)
        for name, module in [('encoder', model.encoder), ('prior', model.prior), ('regularizer', model.regularizer)]:
            gradients = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients), name)
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0, name)

    def test_loss_includes_out_of_range_but_ignores_invalid(self):
        model = small_model()
        result = model(plane_inputs())
        target = torch.full_like(result['depth'], float('nan'))
        valid = torch.ones_like(target, dtype=torch.bool)
        target[0, 0, 0, 0] = 100.
        loss, parts = source_depth_loss(result, dict(source_depth=target, source_depth_valid=valid), model.depth_values)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts['in_range_fraction'].item(), 0)
        self.assertGreater(parts['depth_mae'].item(), 88)
        loss.backward()

    def test_no_labels_has_differentiable_zero_loss(self):
        model = small_model(); result = model(plane_inputs())
        loss, _ = source_depth_loss(result, dict(source_depth=torch.zeros_like(result['depth']),
                    source_depth_valid=torch.zeros_like(result['depth'], dtype=torch.bool)), model.depth_values)
        self.assertEqual(loss.item(), 0)
        loss.backward()

    def test_checkpoint_reload_preserves_prediction(self):
        model = small_model().eval(); data = plane_inputs()
        buffer = io.BytesIO(); torch.save(model.state_dict(), buffer); buffer.seek(0)
        restored = small_model().eval(); restored.load_state_dict(torch.load(buffer))
        with torch.no_grad():
            torch.testing.assert_close(model(data)['depth'], restored(data)['depth'], rtol=0, atol=0)

    def test_native_depth_sampling_preserves_invalid_surface(self):
        depth = np.arange(1, 81, dtype=np.float32).reshape(8, 10)
        depth[2, 2] = np.nan
        result, valid = sample_native_depth(depth, np.ones_like(depth, dtype=bool), (2, 2))
        np.testing.assert_array_equal(result, [[0, depth[2, 7]], [depth[6, 2], depth[6, 7]]])
        self.assertFalse(valid[0, 0])
        self.assertEqual(valid.sum(), 3)

    def test_inference_needs_no_depth_or_target_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); area = root/'area1'
            (area/'images').mkdir(parents=True); (area/'cams').mkdir()
            sources = [dict(id=i, camera_id=i+4, name='%d.png'%i) for i in range(3)]
            camera = 'Twc XrightYup\n1 0 0 0\n0 1 0 0\n0 0 1 10\n0 0 0 1\n8 0 5.5\n0 8 3.5\n0 0 1\n'
            for rec in sources:
                Image.new('RGB', (12, 8), (40, 80, 120)).save(area/'images'/rec['name'])
                (area/'cams'/Path(rec['name']).with_suffix('.txt')).write_text(camera)
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=1, split='train', samples=[dict(
                sample_id='synthetic', area='area1', sources=sources,
                target=dict(id=99, camera_id=3, name='MISSING.png'))])))
            dataset = SourceDepthDataset(root, manifest, 'train', (8, 12), 1, False)
            # There is deliberately no depths directory or target camera/RGB.
            with patch('cv2.imread', side_effect=AssertionError('Inference opened EXR')):
                sample = dataset[0]
            self.assertNotIn('supervision', sample)
            self.assertEqual(set(sample['inputs']), {'images', 'K', 'c2w'})
            inputs = {k: torch.from_numpy(v)[None] for k, v in sample['inputs'].items()}
            self.assertEqual(small_model()(inputs)['depth'].shape, (1, 3, 8, 12))
            with self.assertRaises(ValueError):
                SourceDepthDataset(root, manifest, 'train', (8, 12), 0, False)


if __name__ == '__main__':
    unittest.main()
