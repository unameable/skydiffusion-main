"""Analytic plane evidence, visibility support and symmetry checks."""
import io
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.multiview import MultiViewHeightWarp, candidate_statistics, multiview_render
from bev.depth_fusion import fuse_surface
from bev.height_consistency import candidate_depth_evidence


def plane_inputs(positions=(-1.5, 0., 1.), h=8, w=12):
    """Three renderings of an affine world texture on the known Z=2 plane."""
    y,x=torch.meshgrid(torch.arange(h).float(),torch.arange(w).float(),indexing='ij')
    K=torch.tensor([[[8.,0,(w-1)/2],[0,8.,(h-1)/2],[0,0,1.]]])
    T=torch.diag(torch.tensor([1.,-1.,-1.,1.]))[None]
    T[:,2,3]=10.
    views=[];poses=[]
    for tx in positions:
        pose=T.clone();pose[:,0,3]=tx;poses.append(pose[0])
        # Z camera distance is 8, matching fx: one pixel spans one world unit.
        wx=x-(w-1)/2+tx;wy=-(y-(h-1)/2)
        views.append(torch.stack([.5+wx/32,.5+wy/32,.5+(wx+wy)/64]))
    return dict(images=torch.stack(views)[None],K=K[:,None].repeat(1,len(positions),1,1),
                c2w=torch.stack(poses)[None],target_K=K.clone(),target_c2w=T,
                target_hw=torch.tensor([[h,w]]))


def small_model():
    return MultiViewHeightWarp(plane_z=2.,z_min=0.,z_max=6.,height_bins=7,channels=4,match_stride=2)


class MultiviewTests(unittest.TestCase):
    def test_candidate_depth_evidence_interpolates_camera_z_and_abstains(self):
        data = plane_inputs((0., 100., 200.))
        depths = torch.arange(6., 10.)
        probabilities = torch.zeros(1, 3, 4, 4, 6)
        probabilities[:, :, 2] = 1.  # Camera Z=8, i.e. world height 2
        heights = torch.tensor([2., 2.5, 0.]).view(1, 3, 1, 1).expand(1, 3, 4, 6)
        evidence, available = candidate_depth_evidence(data, heights, probabilities, depths)
        expected = (torch.log1p(torch.tensor([4., 2.])) - torch.log(torch.tensor(2.))) / 3
        torch.testing.assert_close(evidence[0, :2], expected[:, None, None].expand(2, 4, 6))
        self.assertTrue(available[:, :2].all())
        self.assertFalse(available[:, 2].any())
        self.assertEqual(evidence[:, 2].abs().max().item(), 0.)

    def test_depth_fusion_prefers_matching_surface_and_excludes_outside_views(self):
        data = plane_inputs((0., 0., 100.))
        for view, color in enumerate((1., 0., 0.5)):
            data['images'][:, view].fill_(color)
        height = torch.full((1, 8, 12), 2.)  # Camera Z = 8
        depths = torch.arange(1., 10.)
        prob = torch.zeros(1, 3, len(depths), 4, 6)
        prob[:, :, 7] = 1.
        torch.testing.assert_close(fuse_surface(data, height, prob, depths),
                                   multiview_render(data, height)['rgb'])
        prob[:, 1, 7] = 0.
        prob[:, 1, 0] = 1.
        self.assertTrue((fuse_surface(data, height, prob, depths) > 0.94).all())
        data['c2w'][:, :, 0, 3] = 100.
        torch.testing.assert_close(fuse_surface(data, height, prob, depths),
                                   multiview_render(data, height)['rgb'])

    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_permutation_invariance_without_supervision(self):
        data=plane_inputs()
        permutation=torch.tensor([2,0,1])
        permuted={**data,**{k:data[k][:,permutation] for k in ('images','K','c2w')}}
        net=small_model().eval()
        first,second=net(data),net(permuted)
        for key in ('height','rgb','in_bounds','plane_rgb','plane_in_bounds','support_count','probabilities'):
            torch.testing.assert_close(first[key],second[key],atol=2e-6,rtol=2e-5)

    def test_valid_views_only_and_no_support_fallback(self):
        data=plane_inputs((0.,100.))
        data['images'][0,0]=.2;data['images'][0,1]=.8
        height=torch.full((1,8,12),2.)
        result=multiview_render(data,height)
        self.assertTrue(result['in_bounds'].all())
        torch.testing.assert_close(result['support_count'],torch.ones_like(result['support_count']))
        torch.testing.assert_close(result['rgb'],torch.full((1,3,8,12),.2))
        data['c2w'][0,0,0,3]=100.
        empty=multiview_render(data,height)
        self.assertFalse(empty['in_bounds'].any())
        self.assertEqual(empty['support_count'].sum().item(),0)
        torch.testing.assert_close(empty['rgb'],torch.full((1,3,8,12),.5))

    def test_synthetic_plane_renders_consistent_world_texture(self):
        data=plane_inputs()
        result=multiview_render(data,torch.full((1,8,12),2.))
        target=plane_inputs((0.,))['images'][:,0]
        # All views see these pixels on the plane; affine texture survives bilinear sampling exactly.
        self.assertTrue((result['support_count'][:,:,2:-2]==3).all())
        torch.testing.assert_close(result['rgb'][:,:,:,2:-2],target[:,:,:,2:-2],atol=1e-6,rtol=0)

    def test_plane_matching_minimum_at_known_height(self):
        stats=candidate_statistics(plane_inputs(),torch.tensor([0.,2.,4.,6.]),scale=1)
        costs=stats['cost'][0,:,2:6,4:8]
        self.assertTrue(torch.isfinite(costs).all())
        self.assertTrue((costs.argmin(0)==1).all())
        self.assertLess(costs[1].max().item(),1e-12)
        self.assertGreater(costs[0].min().item(),1e-7)

    def test_single_view_is_not_false_zero_matching_cost(self):
        data=plane_inputs((0.,100.))
        net=small_model()
        stats=candidate_statistics(data,net.height_values,scale=1)
        self.assertTrue((stats['count']==1).all())
        self.assertFalse(stats['comparable'].any())
        self.assertTrue(torch.isinf(stats['cost']).all())
        height,probabilities,_=net.select(stats,learned=False)
        self.assertTrue(torch.isfinite(height).all())
        torch.testing.assert_close(probabilities.sum(1),torch.ones_like(height))

    def test_no_support_defaults_to_plane_and_finite_probabilities(self):
        data=plane_inputs((100.,101.,102.))
        net=small_model()
        stats=candidate_statistics(data,net.height_values,scale=2)
        self.assertFalse(stats['comparable'].any())
        self.assertEqual(stats['count'].sum().item(),0)
        self.assertTrue(torch.isinf(stats['cost']).all())
        height,probabilities,entropy=net.select(stats,learned=False)
        torch.testing.assert_close(height,torch.full_like(height,2.))
        self.assertTrue(torch.isfinite(probabilities).all())
        self.assertTrue(torch.isfinite(entropy).all())
        torch.testing.assert_close(probabilities,torch.full_like(probabilities,1./7))

    def test_rgb_gradient_and_state_roundtrip(self):
        data=plane_inputs((.5,1.,1.5))
        net=small_model()
        result=net(data)
        result['rgb'][:,:,2:6,3:9].mean().backward()
        grad=sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
        self.assertGreater(grad,1e-7)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
        torch.testing.assert_close(result['probabilities'].sum(1),torch.ones_like(result['probabilities'][:,0]))
        buffer=io.BytesIO();torch.save({'config':net.config,'state':net.state_dict()},buffer);buffer.seek(0)
        state=torch.load(buffer,map_location='cpu')
        restored=MultiViewHeightWarp(**state['config']);restored.load_state_dict(state['state'])
        for key in ('height','rgb','probabilities'):
            torch.testing.assert_close(restored(data)[key],result[key])


if __name__=='__main__':
    unittest.main()
