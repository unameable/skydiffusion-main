"""Synthetic implementation checks only: no real-data fusion policy is enabled."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bev.multiview import MultiViewHeightWarp
from tools.bev_confidence_fusion import fuse_with_policy
from test_bev_multiview import plane_inputs


def policy(threshold=-.02,support="any"):
    # Test-only accepted policy; never obtained from real calibration data.
    return {"accepted":True,"score":"negative_min_cost","support":support,"threshold":threshold}


class StubModel:
    """Controlled learned branch, separating selection mechanics from CNN fitting."""
    height_values=torch.tensor([0.,1.,2.,3.])
    config={"match_stride":1,"temperature":.0025}
    def select(self,stats,learned):
        assert learned is True
        b,_,h,w=stats["cost"].shape
        return torch.full((b,h,w),2.),None,None


def local_stats():
    cost=torch.tensor([.4,.2,.1,.3])[None,:,None,None].repeat(1,1,4,4)
    cost[0,:,1,1]=torch.tensor([.04,0.,.03,.05])
    count=torch.full((1,4,4,4),3,dtype=torch.long)
    return {"cost":cost,"count":count,"comparable":count>=2,
            "mean":torch.zeros(1,4,3,4,4),"variance":torch.zeros(1,4,3,4,4)}


class ConfidenceFusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_forced_no_selection_exactly_reproduces_base(self):
        model=MultiViewHeightWarp(plane_z=2.,z_min=0.,z_max=6.,height_bins=7,
                                  channels=4,match_stride=2).eval()
        data=plane_inputs()
        with torch.no_grad():
            original=model(data)
        fused=fuse_with_policy(model,data,policy(threshold=1.))
        self.assertFalse(fused["selected_low"].any())
        torch.testing.assert_close(fused["height"],fused["base_height"],atol=0,rtol=0)
        torch.testing.assert_close(fused["rgb"],fused["base_rgb"],atol=0,rtol=0)
        torch.testing.assert_close(fused["height"],original["height"])
        torch.testing.assert_close(fused["rgb"],original["rgb"])
        self.assertFalse(fused["rgb"].requires_grad)

    def test_local_replacement_changes_only_the_selected_grid_point(self):
        data=plane_inputs(h=4,w=4)
        with patch("tools.bev_confidence_fusion.candidate_statistics",return_value=local_stats()):
            fused=fuse_with_policy(StubModel(),data,policy())
        expected=torch.zeros(1,4,4,dtype=torch.bool);expected[0,1,1]=True
        torch.testing.assert_close(fused["selected_low"],expected)
        torch.testing.assert_close(fused["height"][~expected],fused["base_height"][~expected])
        self.assertEqual(fused["height"][0,1,1].item(),1.)
        self.assertEqual(fused["base_height"][0,1,1].item(),2.)
        torch.testing.assert_close(fused["rgb"].permute(0,2,3,1)[~expected],
                                   fused["base_rgb"].permute(0,2,3,1)[~expected])

    def test_ineligible_nan_matching_heights_do_not_contaminate_outputs(self):
        stats=local_stats()
        stats["cost"][0,:,2,2]=float("inf")
        stats["count"][0,:,2,2]=0
        stats["comparable"][0,:,2,2]=False
        with patch("tools.bev_confidence_fusion.candidate_statistics",return_value=stats):
            fused=fuse_with_policy(StubModel(),plane_inputs(h=4,w=4),policy(threshold=-1.))
        self.assertTrue(torch.isnan(fused["matching_low"][0,2,2]))
        self.assertFalse(fused["selected_low"][0,2,2])
        self.assertEqual(fused["height"][0,2,2].item(),fused["base_height"][0,2,2].item())
        for name in ("height","rgb","base_height","base_rgb"):
            self.assertTrue(torch.isfinite(fused[name]).all())

    def test_three_support_gate_applies_at_the_winning_candidate(self):
        stats=local_stats()
        # The winning height has two supported views; other hypotheses still have three.
        stats["count"][0,1,1,1]=2
        with patch("tools.bev_confidence_fusion.candidate_statistics",return_value=stats):
            any_result=fuse_with_policy(StubModel(),plane_inputs(h=4,w=4),policy(support="any"))
            three_result=fuse_with_policy(StubModel(),plane_inputs(h=4,w=4),policy(support="three"))
        self.assertTrue(any_result["selected_low"][0,1,1])
        self.assertFalse(three_result["selected_low"].any())
        torch.testing.assert_close(three_result["height"],three_result["base_height"])

    def test_batched_source_permutation_preserves_selection_and_result(self):
        model=MultiViewHeightWarp(plane_z=2.,z_min=0.,z_max=6.,height_bins=7,
                                  channels=4,match_stride=2).eval()
        single=plane_inputs()
        data={k:torch.cat([v,v.clone()],dim=0) for k,v in single.items()}
        data["images"][1]*=.9
        order=torch.tensor([2,0,1])
        reordered={**data,**{k:data[k][:,order] for k in ("images","K","c2w")}}
        first=fuse_with_policy(model,data,policy(threshold=-1.))
        second=fuse_with_policy(model,reordered,policy(threshold=-1.))
        self.assertEqual(first["selected_low"].shape[0],2)
        self.assertTrue(first["selected_low"].any())
        for key in ("selected_low","height","rgb","support_count","base_height","base_rgb"):
            torch.testing.assert_close(first[key],second[key],atol=2e-6,rtol=2e-5)

    def test_unaccepted_or_unsupported_policy_rejected_before_model_access(self):
        cases=[{},{**policy(),"accepted":False},{**policy(),"accepted":1},
               {**policy(),"score":"peak_gap"},{**policy(),"support":"oracle"},
               {**policy(),"threshold":None},{**policy(),"threshold":float("nan")},
               {**policy(),"threshold":float("inf")},{**policy(),"threshold":True}]
        with patch("tools.bev_confidence_fusion.candidate_statistics",side_effect=AssertionError("Must reject first")):
            for invalid in cases:
                with self.subTest(policy=invalid),self.assertRaises(ValueError):
                    fuse_with_policy(None,{},invalid)


if __name__=="__main__":
    unittest.main()
