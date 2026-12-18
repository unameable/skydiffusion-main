"""Experimental confidence fusion, disabled unless a train-only policy is accepted.

This module does not calibrate thresholds or access labels. A policy must have
accepted=True, score='negative_min_cost', support='any' or 'three', and a finite
threshold. Passing a policy here must not be used to bypass calibration failures.
"""
import math
from numbers import Real
import torch
from torch.nn import functional as F
from bev.multiview import candidate_statistics, multiview_render
from tools.bev_matching_confidence import confidence_features


@torch.no_grad()
def fuse_with_policy(model, inputs, policy):
    """Replace only accepted matching-grid heights, then render at target size.

    selected_low is a boolean matching-grid mask. matching_low deliberately
    retains NaNs where confidence is ineligible; these never enter the fused
    height because torch.where selects learned_low at those pixels.
    """
    if not isinstance(policy,dict) or policy.get("accepted") is not True:
        raise ValueError("Fusion requires an accepted train-only policy")
    if policy.get("score") != "negative_min_cost":
        raise ValueError("Only negative_min_cost is supported")
    support=policy.get("support")
    if support not in ("any","three"):
        raise ValueError("Policy support must be any or three")
    threshold=policy.get("threshold")
    if isinstance(threshold,bool) or not isinstance(threshold,Real) or not math.isfinite(float(threshold)):
        raise ValueError("Policy threshold must be a finite number")
    sizes=inputs["target_hw"]
    if not torch.all(sizes==sizes[0]):
        raise ValueError("Batch target sizes must match")
    h,w=map(int,sizes[0].tolist())
    stats=candidate_statistics(inputs,model.height_values,model.config["match_stride"])
    learned_low=model.select(stats,True)[0]
    selected,matching=[],[]
    for i in range(stats["cost"].shape[0]):
        feature=confidence_features(stats["cost"][i],model.height_values,stats["count"][i],
                                    temperature=model.config["temperature"])
        score=feature["scores"]["negative_min_cost"]
        candidate=feature["matching_height"]
        mask=(feature["eligible"] & torch.isfinite(score) & torch.isfinite(candidate) &
              (score>=float(threshold)))
        if support=="three":
            mask=mask & (feature["winner_support"]==3)
        selected.append(mask);matching.append(candidate)
    selected_low=torch.stack(selected)
    matching_low=torch.stack(matching)
    fused_low=torch.where(selected_low,matching_low,learned_low)
    base_height=F.interpolate(learned_low[:,None],(h,w),mode="bilinear",align_corners=False)[:,0]
    height=F.interpolate(fused_low[:,None],(h,w),mode="bilinear",align_corners=False)[:,0]
    base=multiview_render(inputs,base_height)
    result=multiview_render(inputs,height)
    return {**result,"height":height,"base_height":base_height,"base_rgb":base["rgb"],
            "selected_low":selected_low,"matching_low":matching_low,"learned_low":learned_low}
