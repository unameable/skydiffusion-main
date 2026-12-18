"""Two-adjacent-bin supervision for a continuous world-height distribution.

Target depth is a training label only. At the matching grid, sample nearest
pixel-centre depth and update K; never average depths across object boundaries.
"""
import torch
from .baseline import scaled_intrinsics
from .height import target_world_height


def height_distribution_loss(result, inputs, supervision, height_values):
    """Return soft-label CE and coverage diagnostics; no-evidence rays are excluded.

    Fractions: valid/all, in_range/valid, evidence/all, used/all, and
    no_evidence/(valid and in-range). Zero denominators produce zero fractions.
    """
    log_probs=result["height_log_probs"]
    if log_probs.ndim != 4:
        raise ValueError("Expected B,D,H,W log probabilities")
    b,d,h,w=log_probs.shape
    values=height_values.to(device=log_probs.device,dtype=log_probs.dtype)
    if (values.ndim != 1 or len(values) != d or d < 2 or
            not torch.isfinite(values).all() or not (values[1:]>values[:-1]).all()):
        raise ValueError("Height bins must be finite and strictly increasing")
    evidence=result["height_evidence"].bool()
    if evidence.shape != (b,h,w):
        raise ValueError("Evidence mask must match the matching grid")
    depth=supervision["target_depth"]
    valid_depth=supervision["target_depth_valid"].bool()
    if depth.ndim != 3 or depth.shape[0] != b or valid_depth.shape != depth.shape:
        raise ValueError("Invalid target depth shape")
    ih,iw=depth.shape[-2:]
    if not torch.all(inputs["target_hw"]==depth.new_tensor([ih,iw])):
        raise ValueError("Target calibration size and target depth disagree")
    yy=((torch.arange(h,device=depth.device)+.5)*ih/h).long().clamp_max(ih-1)
    xx=((torch.arange(w,device=depth.device)+.5)*iw/w).long().clamp_max(iw-1)
    depth=depth[:,yy[:,None],xx[None,:]]
    valid=valid_depth[:,yy[:,None],xx[None,:]] & torch.isfinite(depth) & (depth>0)
    safe_depth=torch.where(valid,depth,torch.zeros_like(depth))
    low_inputs={**inputs,"target_K":scaled_intrinsics(inputs["target_K"],(ih,iw),(h,w))}
    gt=target_world_height(low_inputs,safe_depth)
    valid=valid & torch.isfinite(gt)
    in_range=valid & (gt>=values[0]) & (gt<=values[-1])
    use=in_range & evidence
    # Sanitizing labels before search/gather also handles invalid NaN/Inf depths.
    safe_gt=torch.where(valid,gt,values[0]).clamp(values[0],values[-1]).contiguous()
    upper=torch.searchsorted(values,safe_gt,right=True).clamp(1,d-1)
    lower=upper-1
    upper_weight=(safe_gt-values[lower])/(values[upper]-values[lower])
    lower_log=log_probs.gather(1,lower[:,None])[:,0]
    upper_log=log_probs.gather(1,upper[:,None])[:,0]
    # Zero-weight endpoint terms must remain zero, even for a -inf log-probability.
    lower_term=torch.where(upper_weight<1.,(1.-upper_weight)*lower_log,torch.zeros_like(lower_log))
    upper_term=torch.where(upper_weight>0.,upper_weight*upper_log,torch.zeros_like(upper_log))
    ce=-(lower_term+upper_term)[use].mean() if use.any() else log_probs.flatten()[:0].sum()
    valid_count=valid.float().sum()
    in_range_count=in_range.float().sum()
    parts={"height_ce":ce,
           "height_ce_valid_fraction":valid.float().mean(),
           "height_ce_in_range_fraction":in_range_count/valid_count.clamp_min(1.),
           "height_ce_evidence_fraction":evidence.float().mean(),
           "height_ce_used_fraction":use.float().mean(),
           "height_ce_no_evidence_fraction":(in_range & ~evidence).float().sum()/in_range_count.clamp_min(1.)}
    return ce,parts
