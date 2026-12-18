"""Standalone source-only inference for the calibrated RGB blend."""
import torch
from torch import nn
from torch.nn import functional as F

from .baseline import SingleViewBEV
from .height_consistency import DepthGuidedHeight
from .local_reliability import apply_gate, extract_signals
from .output_blend import apply_output_blend


CHECKPOINT_KIND = 'output_blend_v1'
SUPPORT_CHECKPOINT_KIND = 'support_weighted_output_blend_v1'
CHECKPOINT_KINDS = (CHECKPOINT_KIND, SUPPORT_CHECKPOINT_KIND)


def support_weighted_predictions(single, inputs, *, return_views=False):
    """Decode A/B/C independently, then pool target RGB by splatted support mass."""
    if any(inputs[key].shape[1] != 3 for key in ('images', 'K', 'c2w')):
        raise ValueError('Support-weighted blending requires three calibrated source views')
    views = []
    for slot in range(3):
        one = {key: value[:, slot:slot + 1] if key in ('images', 'K', 'c2w') else value
               for key, value in inputs.items()}
        views.append(single(one))
    rgb = torch.stack([view['rgb'] for view in views])
    support = torch.stack([F.interpolate(view['target_support'], rgb.shape[-2:],
                                         mode='bilinear', align_corners=False) for view in views])
    total = support.sum(0)
    weighted = (rgb * support).sum(0) / total.clamp_min(1e-20)
    result = {'A': rgb[0], 'support_ABC': torch.where(total > 0, weighted, rgb[0])}
    if return_views:
        result.update(view_rgb=rgb, view_support=support)
    return result


def make_output_blend_checkpoint(single_state, guided_state, local_policy, output_policy):
    """Bundle the two frozen experts and both blend policies into one inference file."""
    image_hw = [96, 192]
    if (list(single_state['contract']['image_hw']) != image_hw
            or list(guided_state['contract']['image_hw']) != image_hw):
        raise ValueError('The output blend requires both experts at 96 x 192')
    views = single_state['contract'].get('num_views', 1)
    if views not in (1, 3) or views != single_state['contract']['model'].get('num_views', 1):
        raise ValueError('Inconsistent number of source views in BEV checkpoint')
    if (guided_state.get('kind') != 'depth_guided_height_v1'
            or guided_state['contract'].get('num_views') != 3):
        raise ValueError('Expected a three-view depth-guided height expert')
    sweep = guided_state['sweep']
    depth = guided_state['depth']
    return {
        'kind': CHECKPOINT_KIND,
        'contract': {'image_hw': image_hw, 'num_views': 3},
        'step': 1,
        'step_unit': 'completed_output_gate_fits',
        'single_config': single_state['contract']['model'],
        'single_weights': single_state['model'],
        'sweep': {'kind': sweep['kind'], 'model': sweep['model'],
                  'contract': {k: sweep['contract'][k] for k in ('model', 'num_views', 'image_hw')}},
        'depth': {'kind': depth['kind'], 'model': depth['model'], 'model_config': depth['model_config'],
                  'contract': {'image_hw': depth['contract']['image_hw']}},
        'strength': guided_state['strength'],
        'local_policy': local_policy,
        'output_policy': output_policy,
    }


class OutputBlendModel(nn.Module):
    def __init__(self, single, guided, local_policy, output_policy, *, support_weighted=False):
        super().__init__()
        self.single = single
        self.guided = guided
        self.local_policy = local_policy
        self.output_policy = output_policy
        self.support_weighted = support_weighted

    @classmethod
    def from_state(cls, checkpoint):
        kind = checkpoint.get('kind')
        if kind not in CHECKPOINT_KINDS:
            raise ValueError('Expected an output blend checkpoint')
        support_weighted = kind == SUPPORT_CHECKPOINT_KIND
        if support_weighted and (checkpoint['single_config'].get('num_views', 1) != 1
                                 or checkpoint['contract'].get('num_views') != 3):
            raise ValueError('Expected a single-view expert for three-source support-weighted inference')
        single = SingleViewBEV(**checkpoint['single_config'])
        single.load_state_dict(checkpoint['single_weights'])
        guided = DepthGuidedHeight.from_states(checkpoint['sweep'], checkpoint['depth'])
        guided.strength = checkpoint['strength']
        model = cls(single, guided, checkpoint['local_policy'], checkpoint['output_policy'],
                    support_weighted=support_weighted)
        return model.requires_grad_(False).eval()

    def fuse_candidate(self, branch_rgb, guided_rgb, signals):
        local, _, _ = apply_gate(self.local_policy, signals, branch_rgb, guided_rgb)
        rgb, local_weight = apply_output_blend(self.output_policy, signals, guided_rgb, local)
        return {'rgb': rgb, 'local_weight': local_weight, 'previous_local': local}

    @property
    def guided_voxel_gaussian(self):
        return getattr(self.guided, 'voxel_gaussian', None)

    def with_guided_voxel_gaussian(self, head):
        """Attach a surface renderer; pass None to recover the calibrated mean-RGB baseline."""
        self.guided.voxel_gaussian = head
        return self

    def forward(self, inputs, *, return_candidates=False):
        if self.support_weighted:
            single = support_weighted_predictions(self.single, inputs)['support_ABC']
        else:
            views = self.single.config.get('num_views', 1)
            expert_inputs = {k: v[:, :views] if k in ('images', 'K', 'c2w') else v
                             for k, v in inputs.items()}
            single = self.single(expert_inputs)['rgb']
        paired = return_candidates and self.guided_voxel_gaussian is not None
        if paired:
            surface, signals = extract_signals(inputs, self.guided, return_surface=True)
            guided = surface['rgb']
        else:
            guided, signals = extract_signals(inputs, self.guided)
        outputs = self.fuse_candidate(single, guided, signals)
        if return_candidates:
            outputs.update(single=single, guided=guided)
            if paired:
                base = surface['guided_base']
                outputs.update(guided_base=base, gaussian_alpha=surface['gaussian_alpha'],
                               unordered_guided=surface['unordered_rgb'],
                               voxel_count=surface['voxel_count'],
                               baseline_final=self.fuse_candidate(single, base, signals)['rgb'])
        else:
            del outputs['previous_local']
        return outputs
