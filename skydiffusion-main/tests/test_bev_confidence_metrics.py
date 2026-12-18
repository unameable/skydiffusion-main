"""Risk/coverage semantics: whole ties, GT-free calibration, explicit denominators."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.bev_confidence_metrics import select_threshold, apply_threshold, risk_summary


class ConfidenceMetricsTests(unittest.TestCase):
    def test_boundary_ties_are_whole_and_permutation_invariant(self):
        scores=np.array([.9,.8,.8,.1])
        eligible=np.ones(4,dtype=bool)
        selected=select_threshold(scores,eligible,.5)
        self.assertEqual(selected["threshold"],.8)
        self.assertEqual(selected["requested_keep_count"],2)
        self.assertEqual(selected["kept_count"],3)
        self.assertEqual(selected["actual_keep_fraction"],.75)
        mask=apply_threshold(scores,eligible,selected["threshold"])
        np.testing.assert_array_equal(mask,[True,True,True,False])
        permutation=np.array([2,3,0,1])
        other=select_threshold(scores[permutation],eligible[permutation],.5)
        self.assertEqual(selected,other)
        np.testing.assert_array_equal(apply_threshold(scores[permutation],eligible[permutation],other["threshold"]),mask[permutation])

    def test_ceil_order_statistic_and_whole_flat_curve(self):
        scores=np.array([1.,3.,2.]);eligible=np.ones(3,dtype=bool)
        record=select_threshold(scores,eligible,.4)
        self.assertEqual(record["requested_keep_count"],2)
        self.assertEqual(record["threshold"],2.)
        flat=select_threshold(np.ones(10),np.ones(10,dtype=bool),.1)
        self.assertEqual(flat["requested_keep_count"],1)
        self.assertEqual(flat["kept_count"],10)
        self.assertEqual(flat["actual_keep_fraction"],1.)

    def test_nonfinite_scores_and_both_denominators(self):
        scores=np.array([10.,8.,np.nan,np.inf,-np.inf,100.])
        eligible=np.array([True,True,True,True,True,False])
        record=select_threshold(scores,eligible,.5)
        self.assertEqual(record["eligible_count"],5)
        self.assertEqual(record["finite_eligible_count"],2)
        self.assertEqual(record["threshold"],10.)
        self.assertEqual(record["actual_keep_fraction"],.5)
        self.assertEqual(record["actual_eligible_fraction"],.2)
        np.testing.assert_array_equal(apply_threshold(scores,eligible,record["threshold"]),[True,False,False,False,False,False])
        full=select_threshold(scores,eligible,1.)
        self.assertEqual(full["threshold"],8.)
        self.assertEqual(full["kept_count"],2)

    def test_empty_and_zero_requested_fraction(self):
        record=select_threshold(np.array([]),np.array([],dtype=bool),1.)
        self.assertIsNone(record["threshold"])
        self.assertIsNone(record["actual_keep_fraction"])
        self.assertIsNone(record["actual_eligible_fraction"])
        invalid=select_threshold(np.array([np.nan]),np.array([True]),1.)
        self.assertIsNone(invalid["threshold"])
        self.assertIsNone(invalid["actual_keep_fraction"])
        self.assertEqual(invalid["actual_eligible_fraction"],0.)
        none=select_threshold(np.array([3.,2.]),np.array([True,True]),0.)
        self.assertIsNone(none["threshold"])
        self.assertEqual(none["actual_keep_fraction"],0.)
        self.assertFalse(apply_threshold(np.array([3.,2.]),np.array([True,True]),None).any())

    def test_risk_uses_only_finite_masked_errors_not_selection_denominator(self):
        scores=np.array([4.,3.,2.,1.]);eligible=np.ones(4,dtype=bool)
        calibration=select_threshold(scores,eligible,.5)
        kept=apply_threshold(scores,eligible,calibration["threshold"])
        # One selected pixel has no finite GT error. It stays selected but is not scored.
        risk=risk_summary(np.array([2.,np.nan,100.,0.]),kept)
        self.assertEqual(calibration["kept_count"],2)
        self.assertEqual(calibration["actual_keep_fraction"],.5)
        self.assertEqual(risk,{"n":1,"mae":2.,"p90":2.,"bad10_fraction":0.})
        mixed=risk_summary(np.array([-12.,10.,-2.,np.inf,np.nan,200.]),np.array([True,True,True,True,True,False]))
        self.assertEqual(mixed["n"],3)
        self.assertAlmostEqual(mixed["mae"],8.)
        self.assertAlmostEqual(mixed["p90"],11.6)
        self.assertAlmostEqual(mixed["bad10_fraction"],1./3.)
        empty=risk_summary(np.array([np.nan,np.inf]),np.ones(2,dtype=bool))
        self.assertEqual(empty,{"n":0,"mae":None,"p90":None,"bad10_fraction":None})

    def test_invalid_configuration_rejected(self):
        for f in (-.1,1.1,np.nan,np.inf):
            with self.assertRaises(ValueError):
                select_threshold(np.array([1.]),np.array([True]),f)
        with self.assertRaises(ValueError):
            apply_threshold(np.array([1.]),np.array([True]),np.nan)
        with self.assertRaises(ValueError):
            risk_summary(np.zeros((1,2)),np.ones((1,2),dtype=bool))
        with self.assertRaises(ValueError):
            select_threshold(np.array([1.,2.]),np.array([True]),.5)


if __name__=="__main__":
    unittest.main()
