"""Candidate-gate controls: missing overlap is not a perfect photometric match."""
import io
import os
from pathlib import Path
import sys
import unittest
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.multiview import MultiViewHeightWarp
from test_bev_multiview import plane_inputs


def stats(counts, costs):
    count=torch.tensor(counts).reshape(1,-1,1,1)
    n=len(counts)
    return dict(mean=torch.zeros(1,n,3,1,1),variance=torch.zeros(1,n,3,1,1),
                count=count,comparable=count>=2,cost=torch.tensor(costs).reshape(1,n,1,1))


def net(policy="strict", bins=5):
    return MultiViewHeightWarp(plane_z=750.,z_min=700.,z_max=800.,height_bins=bins,
                               channels=4,match_stride=1,temperature=.01,candidate_policy=policy)


class CandidatePolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_strict_default_retains_legacy_overlap_gate(self):
        s=stats([2,1,0,2,1],[.01,float("inf"),float("inf"),.03,float("inf")])
        strict=net()
        _,p,_=strict.select(s,learned=False)
        self.assertEqual(p[0,1].item(),0.)
        self.assertEqual(p[0,2].item(),0.)
        self.assertEqual(p[0,4].item(),0.)
        self.assertAlmostEqual(p[0,0].item()+p[0,3].item(),1.,places=6)
        # A legacy checkpoint has no candidate_policy field; its constructor default stays strict.
        old_config={k:v for k,v in strict.config.items() if k!="candidate_policy"}
        legacy=MultiViewHeightWarp(**old_config)
        legacy.load_state_dict(strict.state_dict())
        for a,b in zip(strict.select(s),legacy.select(s)):
            torch.testing.assert_close(a,b)
        no_pair=stats([1,0,1],[float("inf")]*3)
        _,single,_=net(bins=3).select(no_pair,learned=False)
        torch.testing.assert_close(single.flatten(),torch.tensor([.5,0.,.5]))

    def test_neutral_uses_mean_observed_cost_not_zero_and_keeps_missing_bins(self):
        s=stats([2,1,0,2,0],[.01,float("inf"),float("inf"),.03,float("inf")])
        model=net("neutral_missing")
        _,p,_=model.select(s,learned=False)
        self.assertTrue((p>0).all())  # Both one-source and no-source hypotheses retain prior mass.
        # The two observed costs are .01 and .03: missing comparisons receive .02.
        expected_cost=torch.tensor([.01,.02,.02,.03,.02])
        prior=-.5*((model.height_values-750.)/25.).square()
        expected=(prior-expected_cost/.01).softmax(0)
        torch.testing.assert_close(p.flatten(),expected,atol=1e-6,rtol=1e-6)
        fake_zero_cost=torch.tensor([.01,0.,0.,.03,0.])
        fake=(prior-fake_zero_cost/.01).softmax(0)
        self.assertGreater((p.flatten()-fake).abs().max().item(),.05)

    def test_no_comparisons_uses_prior_and_all_missing_height_is_plane(self):
        model=net("neutral_missing")
        # There is no observed comparison cost to average: only the prior is evidence.
        s=stats([1,0,1,0,0],[float("inf")]*5)
        h,p,e=model.select(s,learned=False)
        prior=(-.5*((model.height_values-750.)/25.).square()).softmax(0)
        torch.testing.assert_close(p.flatten(),prior)
        self.assertTrue(torch.isfinite(h).all() and torch.isfinite(e).all())
        empty=stats([0]*5,[float("inf")]*5)
        h,p,e=model.select(empty)
        torch.testing.assert_close(h,torch.full_like(h,750.))
        self.assertTrue(torch.isfinite(p).all() and torch.isfinite(e).all())
        torch.testing.assert_close(p.sum(1),torch.ones_like(h))

    def test_both_policies_equal_when_every_candidate_has_two_sources(self):
        s=stats([2,3,2,3,2],[.01,.03,.02,.04,.015])
        strict=net()
        neutral=net("neutral_missing")
        # Exercise non-zero learned residuals as well as the initial photometric model.
        with torch.no_grad():
            strict.head.weight.uniform_(-.1,.1)
        neutral.load_state_dict(strict.state_dict())
        for learned in (False,True):
            for a,b in zip(strict.select(s,learned),neutral.select(s,learned)):
                torch.testing.assert_close(a,b)

    def test_neutral_view_permutation_invariance_and_config_restore(self):
        data=plane_inputs((.5,1.,1.5))
        perm=torch.tensor([2,0,1])
        permuted={**data,**{key:data[key][:,perm] for key in ("images","K","c2w")}}
        model=MultiViewHeightWarp(plane_z=2.,z_min=0.,z_max=6.,height_bins=7,
                                  channels=4,match_stride=2,candidate_policy="neutral_missing")
        first,second=model(data),model(permuted)
        for key in ("height","rgb","probabilities","support_count"):
            torch.testing.assert_close(first[key],second[key],atol=2e-6,rtol=2e-5)
        buffer=io.BytesIO()
        torch.save({"config":model.config,"state":model.state_dict()},buffer);buffer.seek(0)
        state=torch.load(buffer,map_location="cpu")
        restored=MultiViewHeightWarp(**state["config"])
        restored.load_state_dict(state["state"])
        self.assertEqual(restored.config["candidate_policy"],"neutral_missing")
        for key in ("height","rgb","probabilities"):
            torch.testing.assert_close(restored(data)[key],first[key])


if __name__=="__main__":
    unittest.main()
