"""Meaningful geometry, gradient, calibration and persistence checks."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import io
import sys
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.baseline import SingleViewBEV, trilinear_splat, reconstruction_loss


def example():
    torch.manual_seed(4)
    T = torch.eye(4)[None]
    T[:, :3, :3] = torch.diag(torch.tensor([1., -1., -1.]))
    T[:, 2, 3] = 10
    K = torch.tensor([[[12., 0, 7.5], [0, 12, 7.5], [0, 0, 1.]]])
    inputs = {'images': torch.rand(1, 1, 3, 16, 16), 'K': K[:, None], 'c2w': T[:, None],
              'target_K': K, 'target_c2w': T.clone(), 'target_hw': torch.tensor([[16, 16]])}
    supervision = {'target_rgb': torch.rand(1, 3, 16, 16), 'source_depth': torch.full((1, 1, 16, 16), 7.),
                   'source_depth_valid': torch.ones(1, 1, 16, 16, dtype=torch.bool)}
    return inputs, supervision


def small_model():
    return SingleViewBEV(depth_min=4, depth_max=10, depth_bins=5, z_min=0, z_max=6,
                         height_layers=4, xy_extent=16, grid_size=8, feature_channels=4)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_mass_conservation_and_out_of_bounds(self):
        # Inside voxel centres retain all probability mass; outside contributes zero.
        feats = torch.tensor([[[2.]]], requires_grad=True)
        probs = torch.tensor([[[.4], [.6]]], requires_grad=True)
        world = torch.tensor([[[[.5, .5, .5]], [[1.5, 1.5, 1.5]]]])
        vol, mass = trilinear_splat(feats, probs, world, torch.zeros(1, 3), torch.ones(3)*2, (2, 2, 2))
        self.assertAlmostEqual(mass.sum().item(), 1., places=6)
        self.assertAlmostEqual((vol*mass).sum().item(), 2., places=6)
        (vol*mass).sum().backward()
        self.assertGreater(feats.grad.abs().sum().item(), 0)
        self.assertGreater(probs.grad.abs().sum().item(), 0)
        _, empty = trilinear_splat(feats, probs, world+100, torch.zeros(1,3), torch.ones(3)*2, (2,2,2))
        self.assertEqual(empty.sum().item(), 0)

    def test_rgb_gradient_reaches_encoder_depth_and_decoder(self):
        model=small_model(); inputs, supervision=example()
        out=model(inputs)
        self.assertEqual(out['rgb'].shape, (1,3,16,16))
        F.l1_loss(out['rgb'], supervision['target_rgb']).backward()
        for module in [model.encoder, model.depth_head, model.features, model.decoder, model.height_score]:
            total=sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
            self.assertGreater(total, 0)
        self.assertTrue(torch.isfinite(out['rgb']).all())

    def test_source_pose_changes_prediction(self):
        model=small_model().eval(); inputs,_=example()
        first=model(inputs)['rgb']
        inputs['c2w']=inputs['c2w'].clone(); inputs['c2w'][:,:,0,3] += 4
        second=model(inputs)['rgb']
        self.assertGreater((first-second).abs().mean().item(), 1e-5)

    def test_denser_readout_preserves_target_shape_and_depth_alignment(self):
        inputs, supervision = example()
        coarse = small_model()
        dense = SingleViewBEV(**dict(coarse.config, feature_stride=2))
        dense.load_state_dict(coarse.state_dict())
        out = dense(inputs)
        self.assertEqual(out['rgb'].shape, supervision['target_rgb'].shape)
        self.assertEqual(out['depth_logits'].shape[-2:], (8, 8))
        self.assertEqual(out['target_support'].shape[-2:], (8, 8))
        loss, _ = reconstruction_loss(out, supervision, dense.depth_centers)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(dense.depth_head.weight.grad.abs().sum().item(), 0)

    def test_roundtrip_state_and_optimizer_restore(self):
        model=small_model(); inputs,supervision=example()
        opt=torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss,_=reconstruction_loss(model(inputs),supervision,model.depth_centers)
        loss.backward(); opt.step(); opt.zero_grad()
        buffer=io.BytesIO(); torch.save({'model':model.state_dict(),'optimizer':opt.state_dict()},buffer);buffer.seek(0)
        saved=torch.load(buffer,map_location='cpu')
        restored=small_model(); restored.load_state_dict(saved['model'])
        restored_opt=torch.optim.AdamW(restored.parameters(),lr=1e-3);restored_opt.load_state_dict(saved['optimizer'])
        torch.testing.assert_close(model(inputs)['rgb'],restored(inputs)['rgb'])
        for net,optimizer in [(model,opt),(restored,restored_opt)]:
            l,_=reconstruction_loss(net(inputs),supervision,net.depth_centers);l.backward();optimizer.step()
        for a,b in zip(model.parameters(),restored.parameters()):torch.testing.assert_close(a,b)

    def test_invalid_depth_does_not_create_nan(self):
        model=small_model();inputs,s=example();s['source_depth_valid'].zero_()
        loss,parts=reconstruction_loss(model(inputs),s,model.depth_centers)
        self.assertTrue(torch.isfinite(loss));self.assertEqual(parts['depth_ce'].item(),0)
        loss.backward()


if __name__=='__main__':unittest.main()
