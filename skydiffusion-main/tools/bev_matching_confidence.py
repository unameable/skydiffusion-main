"""Ground-truth-free confidence scores for a discrete matching-cost volume.

The winning candidate is a cost argmin, not an expected height. Scores describe
cost-volume shape and must not be interpreted as calibrated visibility or error
probabilities. No scene labels, learned model changes, or GT inputs are used.
"""
import math

import torch


def confidence_features(cost,values,support_count,temperature=.0025):
    """Return matching heights, eligibility, support metadata and four scores.

    Inputs:
      cost: floating Tensor[D,H,W]; NaN and either infinity are missing evidence.
      values: finite, strictly increasing floating Tensor[D] on the same device.
      support_count: nonnegative integer-valued Tensor[D,H,W] on that device.
      temperature: positive finite scalar, used only in the finite-cost softmax.

    Output:
      matching_height: Tensor[H,W], values' dtype; NaN when ineligible.
      eligible: BoolTensor[H,W].
      finite_count: LongTensor[H,W].
      winner_support: LongTensor[H,W]; -1 when ineligible.
      scores: dict of peak_gap, concentration, peak_mass, negative_min_cost,
              each Tensor[H,W], -inf when ineligible. Scores use float64 for a
              float64 cost input and float32 otherwise.

    Eligibility requires >=3 finite candidates, exactly one minimum within an
    absolute 1e-8 tie tolerance, and a finite competitor outside winner +/-1.
    Neighbours are candidate INDICES, including when values are nonuniform.
    Support counts are returned only as metadata and never gate evidence.
    """
    if not isinstance(cost,torch.Tensor) or not cost.is_floating_point() or cost.ndim != 3:
        raise ValueError("cost must be a floating D,H,W tensor")
    if min(cost.shape)<1:
        raise ValueError("cost dimensions must be nonempty")
    if (not isinstance(values,torch.Tensor) or not values.is_floating_point() or
            values.ndim != 1 or len(values) != cost.shape[0] or values.device != cost.device):
        raise ValueError("values must be floating D on the cost device")
    if not torch.isfinite(values).all() or not (values[1:] > values[:-1]).all():
        raise ValueError("values must be finite and strictly increasing")
    if (not isinstance(support_count,torch.Tensor) or support_count.shape != cost.shape or
            support_count.device != cost.device or support_count.is_complex()):
        raise ValueError("support_count must match cost shape/device and contain real counts")
    if not torch.isfinite(support_count).all() or (support_count < 0).any():
        raise ValueError("support_count must be finite and nonnegative")
    if support_count.is_floating_point() and not (support_count == support_count.round()).all():
        raise ValueError("support_count must contain integers")
    try:
        temperature = float(temperature)
    except (TypeError,ValueError):
        raise ValueError("temperature must be a positive finite scalar")
    if not math.isfinite(temperature) or temperature<=0:
        raise ValueError("temperature must be a positive finite scalar")

    work = cost.to(torch.float64 if cost.dtype == torch.float64 else torch.float32)
    finite = torch.isfinite(work)
    finite_count = finite.sum(0)
    masked = work.masked_fill(~finite,float("inf"))
    minimum,winner = masked.min(0)
    safe_minimum = torch.where(finite_count>0,minimum,torch.zeros_like(minimum))
    # Subtraction before averaging avoids cancellation in mean(cost)-minimum.
    delta = torch.where(finite,work-safe_minimum[None],torch.zeros_like(work))
    tied = (finite & (delta.abs()<=1e-8)).sum(0)
    indexes = torch.arange(work.shape[0],device=work.device)[:,None,None]
    local_peak = (indexes-winner[None]).abs()<=1
    outside = finite & ~local_peak
    eligible = (finite_count>=3) & (tied==1) & outside.any(0)

    logits = (-delta/temperature).masked_fill(~finite,-float("inf"))
    # Softmax(all -inf) would be NaN; an empty pixel has exactly zero evidence.
    logits = torch.where((finite_count>0)[None],logits,torch.zeros_like(logits))
    probability = torch.softmax(logits,dim=0)*finite.to(work.dtype)
    entropy = -(probability*probability.clamp_min(torch.finfo(work.dtype).tiny).log()).sum(0)
    normalizer = finite_count.clamp_min(2).to(work.dtype).log()
    outside_delta = delta.masked_fill(~outside,float("inf")).min(0).values
    mean_delta = delta.sum(0)/finite_count.clamp_min(1)
    scores = {
        "peak_gap":(outside_delta/(mean_delta+1e-8)).clamp(0,1),
        "concentration":(1-entropy/normalizer).clamp(0,1),
        "peak_mass":(probability*local_peak.to(work.dtype)).sum(0),
        "negative_min_cost":-safe_minimum,
    }
    scores = {name:torch.where(eligible,value,torch.full_like(value,-float("inf")))
              for name,value in scores.items()}
    matching_height = values[winner]
    matching_height = torch.where(eligible,matching_height,torch.full_like(matching_height,float("nan")))
    winning_support = support_count.to(torch.int64).gather(0,winner[None])[0]
    winning_support = torch.where(eligible,winning_support,torch.full_like(winning_support,-1))
    return {"matching_height":matching_height,"eligible":eligible,"finite_count":finite_count,
            "winner_support":winning_support,"scores":scores}
