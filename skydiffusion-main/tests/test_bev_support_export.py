"""Ensure the exported support-weighted branch uses the same three decoded views."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from test_bev_baseline import example, small_model
from bev.output_blend_model import CHECKPOINT_KIND, SUPPORT_CHECKPOINT_KIND, OutputBlendModel


class SupportExportTests(unittest.TestCase):
    def test_packed_kind_selects_support_pooling_with_first_view_fallback(self):
        inputs, _ = example()
        for key in ('images', 'K', 'c2w'):
            inputs[key] = inputs[key].repeat_interleave(3, dim=1)
        single = small_model()
        packed = dict(contract={'num_views': 3}, single_config=single.config,
                      single_weights=single.state_dict(), sweep={}, depth={},
                      strength=8, local_policy={}, output_policy={})
        rgb = inputs['images'][:, 0]
        decisions = []
        # Each camera returns a distinct colour and weight. The last column has no support.
        for value, weight in ((.1, 1.), (.4, 2.), (.7, 3.)):
            mass = torch.full_like(rgb[:, :1], weight)
            mass[..., -1] = 0
            decisions.append({'rgb': torch.full_like(rgb, value), 'target_support': mass})
        expected = torch.full_like(rgb, (.1 + .4*2 + .7*3)/6)
        expected[..., -1] = .1
        for kind, required in ((CHECKPOINT_KIND, decisions[0]['rgb']), (SUPPORT_CHECKPOINT_KIND, expected)):
            with self.subTest(kind=kind), patch('bev.output_blend_model.DepthGuidedHeight.from_states',
                                                return_value=nn.Identity()):
                model = OutputBlendModel.from_state(dict(packed, kind=kind))
                # Pass the RGB candidate through the gates so the assertion isolates checkpoint routing.
                with patch.object(model.single, 'forward', side_effect=decisions) as decode, \
                     patch('bev.output_blend_model.extract_signals', return_value=(rgb, None)), \
                     patch.object(model, 'fuse_candidate', side_effect=lambda value, *_:
                                  dict(rgb=value, local_weight=rgb[:, :1], previous_local=value)):
                    result = model(inputs, return_candidates=True)
                self.assertEqual(decode.call_count, 3 if kind == SUPPORT_CHECKPOINT_KIND else 1)
                torch.testing.assert_close(result['rgb'], required)
                torch.testing.assert_close(result['single'], required)
