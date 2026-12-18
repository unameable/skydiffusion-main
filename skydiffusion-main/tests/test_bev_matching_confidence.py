"""Analytic cost-shape ranking tests without data or learned-model dependencies."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.bev_matching_confidence import confidence_features


def features(cost,temperature=.0025,support=None):
    cost = torch.as_tensor(cost,dtype=torch.float64)
    if cost.ndim == 1:
        cost = cost[:,None,None]
    values = torch.arange(cost.shape[0],dtype=torch.float64)*2+700
    if support is None:
        support = torch.ones_like(cost,dtype=torch.long)
    return confidence_features(cost,values,support,temperature)


class ConfidenceTests(unittest.TestCase):
    def assert_ineligible(self,result):
        self.assertFalse(result["eligible"].any())
        self.assertTrue(torch.isnan(result["matching_height"]).all())
        self.assertTrue((result["winner_support"] == -1).all())
        for score in result["scores"].values():
            self.assertTrue(torch.isneginf(score).all())

    def test_flat_and_tied_double_peaks_have_no_usable_confidence(self):
        for costs in ([.1,.1,.1,.1,.1],[.03,0.,.04,0.,.03],[.03,0.,.04,5e-9,.03]):
            self.assert_ineligible(features(costs))

    def test_no_evidence_and_too_few_finite_candidates(self):
        for costs in ([float("nan"),float("inf"),-float("inf")],
                      [float("inf"),0.,float("nan"),float("inf")],
                      [0.,float("nan"),.2,float("inf")]):
            self.assert_ineligible(features(costs))
        result = features([float("nan"),-float("inf"),float("inf")])
        self.assertEqual(result["finite_count"].item(),0)

    def test_three_candidates_all_within_peak_window_are_ineligible(self):
        # Finite evidence exists only at winner-1, winner, winner+1.
        result = features([float("inf"),.3,0.,.2,float("inf")])
        self.assertEqual(result["finite_count"].item(),3)
        self.assert_ineligible(result)

    def test_isolated_narrow_peak_scores_follow_definitions(self):
        costs = torch.tensor([.05,.03,0.,.02,.04],dtype=torch.float64)
        result = features(costs,temperature=.01)
        self.assertTrue(result["eligible"].item())
        self.assertEqual(result["matching_height"].item(),704)
        p = torch.softmax(-costs/.01,0)
        expected = {
            "peak_gap":min(1.,.04/(float(costs.mean())+1e-8)),
            "concentration":float(1-(-(p*p.log()).sum())/torch.tensor(5.,dtype=torch.float64).log()),
            "peak_mass":float(p[1:4].sum()),
            "negative_min_cost":0.,
        }
        for key,value in expected.items():
            self.assertAlmostEqual(result["scores"][key].item(),value,places=12)

    def test_competing_remote_peak_reduces_gap_concentration_and_peak_mass(self):
        narrow = features([.05,0.,.05,.05,.05])
        competing = features([.05,0.,.05,.05,.0001])
        self.assertTrue(competing["eligible"].item())
        for key in ("peak_gap","concentration","peak_mass"):
            self.assertLess(competing["scores"][key].item(),narrow["scores"][key].item())

    def test_missing_candidates_never_enter_probability_or_normalization(self):
        result = features([0.,float("nan"),.01,float("inf"),.02,-float("inf")],temperature=.01)
        self.assertTrue(result["eligible"].item())
        self.assertEqual(result["finite_count"].item(),3)
        p = torch.softmax(torch.tensor([0.,-1.,-2.],dtype=torch.float64),0)
        self.assertAlmostEqual(result["scores"]["peak_mass"].item(),p[0].item(),places=12)
        self.assertAlmostEqual(result["scores"]["concentration"].item(),
                               (1-(-(p*p.log()).sum())/torch.tensor(3.,dtype=torch.float64).log()).item(),places=12)

    def test_additive_cost_shift_preserves_shape_scores(self):
        cost = torch.tensor([.06,.03,.01,.04,.07],dtype=torch.float64)
        first,shifted = features(cost),features(cost+10)
        self.assertEqual(first["matching_height"].item(),shifted["matching_height"].item())
        for key in ("peak_gap","concentration","peak_mass"):
            torch.testing.assert_close(first["scores"][key],shifted["scores"][key],atol=1e-11,rtol=1e-11)
        self.assertAlmostEqual(shifted["scores"]["negative_min_cost"].item(),
                               first["scores"]["negative_min_cost"].item()-10,places=12)

    def test_support_counts_are_metadata_not_visibility_gates(self):
        cost = torch.tensor([.05,0.,.04,.03,.05],dtype=torch.float64)[:,None,None]
        zero = features(cost,support=torch.zeros_like(cost,dtype=torch.long))
        varied = features(cost,support=torch.tensor([1,3,0,2,1])[:,None,None])
        self.assertTrue(zero["eligible"].item())
        self.assertEqual(zero["winner_support"].item(),0)
        self.assertEqual(varied["winner_support"].item(),3)
        for key in zero["scores"]:
            torch.testing.assert_close(zero["scores"][key],varied["scores"][key])

    def test_pixels_are_independent_and_output_shapes_preserved(self):
        cost = torch.tensor([[0.,0.],[.1,0.],[.2,0.],[.3,0.]],dtype=torch.float32)[:,None,:]
        out = confidence_features(cost,torch.arange(4,dtype=torch.float32),torch.ones_like(cost))
        self.assertEqual(out["eligible"].shape,(1,2))
        torch.testing.assert_close(out["eligible"],torch.tensor([[True,False]]))
        self.assertEqual(out["scores"]["peak_mass"].dtype,torch.float32)
        self.assertEqual(out["finite_count"].dtype,torch.int64)

    def test_invalid_inputs_raise(self):
        cost = torch.arange(5,dtype=torch.float32)[:,None,None]
        values = torch.arange(5,dtype=torch.float32)
        count = torch.ones_like(cost,dtype=torch.long)
        cases = [
            (cost.long(),values,count,.01),(cost[:,0],values,count,.01),
            (cost[:0],values[:0],count[:0],.01),
            (cost,values[:-1],count,.01),(cost,values.flip(0),count,.01),
            (cost,torch.zeros_like(values),count,.01),
            (cost,torch.tensor([0.,1.,2.,3.,float("nan")]),count,.01),
            (cost,values,count[:3],.01),(cost,values,-count,.01),
            (cost,values,count.float()+.5,.01),
            (cost,values,count.float()*float("nan"),.01),
            (cost,values,count,0.),(cost,values,count,-1.),
            (cost,values,count,float("inf")),(cost,values,count,float("nan")),
        ]
        for args in cases:
            with self.assertRaises(ValueError):
                confidence_features(*args)


if __name__ == "__main__":
    unittest.main()
