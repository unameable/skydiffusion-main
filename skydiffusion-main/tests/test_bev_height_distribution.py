"""Distribution supervision distinguishes equal-mean but incompatible surfaces."""
import math
import os
from pathlib import Path
import sys
import unittest
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bev.height_distribution import height_distribution_loss


def camera(h,w,origin_z=10.):
    pose=torch.diag(torch.tensor([1.,-1.,-1.,1.]))[None]
    pose[:,2,3]=origin_z
    K=torch.tensor([[[4.,0,(w-1)/2],[0,4.,(h-1)/2],[0,0,1.]]])
    return {"target_c2w":pose,"target_K":K,"target_hw":torch.tensor([[h,w]])}


def labels(depth):
    return {"target_depth":depth,"target_depth_valid":torch.ones_like(depth,dtype=torch.bool)}


class HeightDistributionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_adjacent_soft_labels_have_exact_continuous_expectation(self):
        values=torch.tensor([0.,2.,5.,6.])
        for truth in (0.,2.,2.75,6.):
            logits=torch.zeros(1,4,1,1,requires_grad=True)
            logp=logits.log_softmax(1)
            result={"height_log_probs":logp,"height_evidence":torch.ones(1,1,1,dtype=torch.bool)}
            ce,parts=height_distribution_loss(result,camera(1,1),labels(torch.tensor([[[10.-truth]]])),values)
            ce.backward()
            # For one CE example, gradient(logits)=p-q; recover the actual target distribution.
            q=(logp.exp()-logits.grad).flatten().detach()
            self.assertAlmostEqual((q*values).sum().item(),truth,places=6)
            self.assertLessEqual((q>1e-6).sum().item(),2)
            self.assertAlmostEqual(q.sum().item(),1.,places=6)
            if truth==2.75:
                torch.testing.assert_close(q,torch.tensor([0.,.75,.25,0.]))
            self.assertEqual(parts["height_ce_used_fraction"].item(),1.)

    def test_ce_disambiguates_distributions_with_identical_mean(self):
        values=torch.tensor([700.,750.,800.])
        truth=torch.tensor([[[250.]]])
        good=torch.tensor([.001,.998,.001])
        bad=torch.tensor([.4995,.001,.4995])
        self.assertAlmostEqual((good*values).sum().item(),750.,places=3)
        self.assertAlmostEqual((bad*values).sum().item(),750.,places=3)
        losses=[]
        for p in (good,bad):
            result={"height_log_probs":p.log().reshape(1,3,1,1),
                    "height_evidence":torch.ones(1,1,1,dtype=torch.bool)}
            loss,_=height_distribution_loss(result,camera(1,1,1000.),labels(truth),values)
            losses.append(loss.item())
        self.assertLess(losses[0],.003)
        self.assertGreater(losses[1],6.)

    def test_nonfinite_and_nonpositive_depth_has_differentiable_zero(self):
        logits=torch.zeros(1,4,1,4,requires_grad=True)
        result={"height_log_probs":logits.log_softmax(1),
                "height_evidence":torch.ones(1,1,4,dtype=torch.bool)}
        depth=torch.tensor([[[float("nan"),float("inf"),-1.,0.]]])
        ce,parts=height_distribution_loss(result,camera(1,4),labels(depth),torch.tensor([0.,2.,4.,6.]))
        self.assertEqual(ce.item(),0.)
        self.assertTrue(all(torch.isfinite(value) for value in parts.values()))
        self.assertEqual(parts["height_ce_valid_fraction"].item(),0.)
        ce.backward()
        torch.testing.assert_close(logits.grad,torch.zeros_like(logits))

    def test_range_and_evidence_exclusions_have_explicit_denominators(self):
        logits=torch.zeros(1,4,1,4,requires_grad=True)
        result={"height_log_probs":logits.log_softmax(1),
                "height_evidence":torch.tensor([[[False,True,True,True]]])}
        depth=30.-torch.tensor([[[2.,20.,4.,-2.]]])
        ce,parts=height_distribution_loss(result,camera(1,4,30.),labels(depth),torch.tensor([0.,2.,4.,6.]))
        self.assertAlmostEqual(ce.item(),math.log(4.),places=6)
        for name,expected in (("valid",1.),("in_range",.5),("evidence",.75),("used",.25),("no_evidence",.5)):
            self.assertEqual(parts["height_ce_"+name+"_fraction"].item(),expected)
        ce.backward()
        self.assertGreater(logits.grad[:,:,:,2].abs().sum().item(),0.)
        self.assertEqual(logits.grad[:,:,:,[0,1,3]].abs().sum().item(),0.)
        result["height_evidence"].zero_()
        empty,_=height_distribution_loss(result,camera(1,4,30.),labels(depth),torch.tensor([0.,2.,4.,6.]))
        self.assertEqual(empty.item(),0.)

    def test_scaled_intrinsics_and_nearest_depth_match_analytic_world_z(self):
        data=camera(4,4)
        c,s=math.cos(math.pi/6),math.sin(math.pi/6)
        data["target_c2w"][0,:3,:3]=torch.tensor([[c,0.,-s],[0.,-1.,0.],[-s,0.,-c]])
        # Matching 2x2 centres map to original (.5,.5), (2.5,.5), etc.
        # The nearest sampled depths are at integer (1,1),(3,1),(1,3),(3,3).
        depth=torch.ones(1,4,4)
        depth[0,1,1]=2.;depth[0,1,3]=4.;depth[0,3,1]=6.;depth[0,3,3]=8.
        p=torch.tensor([.2,.3,.5])
        result={"height_log_probs":p.log()[None,:,None,None].expand(1,3,2,2),
                "height_evidence":torch.ones(1,2,2,dtype=torch.bool)}
        loss,parts=height_distribution_loss(result,data,labels(depth),torch.tensor([0.,5.,10.]))
        expected=[]
        for d,x in ((2.,.5),(4.,2.5),(6.,.5),(8.,2.5)):
            world_z=10.+d*(-s*(x-1.5)/4.-c)
            lo=0 if world_z<5. else 1
            alpha=(world_z-5.*lo)/5.
            expected.append(-(1.-alpha)*math.log(p[lo].item())-alpha*math.log(p[lo+1].item()))
        self.assertAlmostEqual(loss.item(),sum(expected)/4,places=6)
        self.assertEqual(parts["height_ce_used_fraction"].item(),1.)


if __name__=="__main__":
    unittest.main()
