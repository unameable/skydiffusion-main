import os
import unittest

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

from tools.roof_view_weighting import suppress_occluded_votes


def render_votes(depths, distribution, votes, usable):
    bins = torch.arange(1., 6., dtype=torch.float64)
    heights = torch.tensor(depths, dtype=bins.dtype).view(1,-1,1,1)
    prob = torch.tensor(distribution, dtype=bins.dtype)[None,:,:,None,None]
    scores = torch.tensor(votes, dtype=bins.dtype).reshape(1,len(votes),1,1,1).expand(
        1,len(votes),len(depths),1,1)
    valid = torch.tensor(usable, dtype=torch.bool).reshape(1,len(votes),1,1,1).expand_as(scores)
    pose = torch.eye(4, dtype=bins.dtype)[None]
    k = torch.eye(3, dtype=bins.dtype)[None]
    inputs = dict(target_K=k, target_c2w=pose, target_hw=torch.tensor([[1,1]]),
                  images=prob.new_zeros(1,len(votes),3,1,1), K=k[:,None].expand(-1,len(votes),-1,-1),
                  c2w=pose[:,None].expand(-1,len(votes),-1,-1))
    out, changed = suppress_occluded_votes(inputs, heights, prob, bins, scores, valid)
    return out.flatten(), changed[0,:,:,0,0]


class RoofViewWeightingTests(unittest.TestCase):
    def test_queries_interpolated_cdf_one_bin_in_front_without_renormalizing(self):
        # First camera F(3)=.75, F(4)=.95 -> F(3.5)=.85 for target Z=4.5.
        out, changed = render_votes([4.,4.5], [[0,0,.75,.2,.05], [0,0,0,0,1], [0,0,0,0,1]],
                                    [-.6,.4,0.], [True,True,False])
        self.assertEqual(changed.tolist(), [[False, True],[False,False],[False,False]])
        torch.testing.assert_close(out, out.new_tensor([(-.6+.4)/3,(-.6*.15+.4)/3]))

    def test_requires_another_available_positive_view(self):
        for votes, flags in [([-.6],[True]), ([-.6,.4],[True,False]), ([-.6,-.2],[True,True])]:
            with self.subTest(votes=votes, flags=flags):
                out, changed = render_votes([4.], [[1,0,0,0,0]]*len(votes), votes, flags)
                self.assertFalse(changed.any())
                self.assertAlmostEqual(out.item(),sum(s for s,f in zip(votes,flags) if f)/len(votes))

    def test_depth_bounds_and_minimum_front_separation(self):
        out, changed = render_votes([.5,1.,1.5,2.,6.], [[1,0,0,0,0],[0,0,0,0,1]],
                                    [-.5,.3], [True,True])
        self.assertEqual(changed[0].tolist(), [False,False,False,True,False])
        torch.testing.assert_close(out,out.new_tensor([0.,-.1,-.1,.15,0.]))


if __name__ == '__main__':
    unittest.main()
