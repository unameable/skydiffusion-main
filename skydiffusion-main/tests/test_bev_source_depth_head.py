"""Sampling alignment and signed/absolute error semantics for the source-depth probe."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.check_bev_source_depth_head import sample_depth_at_centers, error_metrics


class SourceDepthProbeTests(unittest.TestCase):
    def test_native_sampling_uses_feature_centres_not_legacy_double_resize(self):
        depth=(np.arange(16)[:,None]*100+np.arange(32)[None,:]+1).astype(float)
        valid=np.ones_like(depth,dtype=bool)
        direct,_=sample_depth_at_centers(depth,valid,(1,2))
        np.testing.assert_array_equal(direct,depth[[8]][:,[8,24]])
        resized,mask=sample_depth_at_centers(depth,valid,(4,8))
        staged,_=sample_depth_at_centers(resized,mask,(1,2))
        np.testing.assert_array_equal(staged,depth[[10]][:,[10,26]])
        self.assertFalse(np.array_equal(direct,staged))

    def test_invalid_depth_cannot_become_a_valid_label(self):
        depth=np.array([[np.nan,np.inf,0.,-1.,5.,6.]])
        valid=np.array([[True,True,True,True,False,True]])
        selected,mask=sample_depth_at_centers(depth,valid,depth.shape)
        np.testing.assert_array_equal(mask,[[False,False,False,False,False,True]])
        np.testing.assert_array_equal(selected,[[0.,0.,0.,0.,0.,6.]])

    def test_absolute_error_metrics_and_signed_bias(self):
        values=np.array([-4.,-2.,-1.,0.,1.,2.,4.])
        m=error_metrics(values)
        self.assertEqual(m["n"],7)
        self.assertEqual(m["mae"],2.)
        self.assertEqual(m["median"],2.)
        self.assertEqual(m["p90"],4.)
        self.assertEqual(m["bias"],0.)
        self.assertEqual(m["within_1_fraction"],3./7.)
        self.assertEqual(m["within_2_fraction"],5./7.)
        self.assertEqual(m["within_4_fraction"],1.)
        self.assertEqual(error_metrics([-3.,-1.])["bias"],-2.)

    def test_empty_and_nonfinite_errors_are_explicit(self):
        m=error_metrics([])
        self.assertEqual(m["n"],0)
        self.assertTrue(all(v is None for k,v in m.items() if k!="n"))
        with self.assertRaises(ValueError):
            error_metrics([1.,np.nan])
        with self.assertRaises(ValueError):
            sample_depth_at_centers(np.ones((2,2)),np.ones((1,2),dtype=bool),(1,1))


if __name__=="__main__":
    unittest.main()
