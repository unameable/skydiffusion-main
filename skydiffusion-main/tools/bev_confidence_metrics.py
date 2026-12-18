"""Confidence thresholds without GT access, and separately masked error metrics.

All arguments are flat arrays. Thresholds are calibrated over eligible pixels
with finite scores, never over pixels selected using ground-truth error. Ties
at the threshold are retained as a whole group, so actual coverage can exceed
the requested coverage. Invalid scores are excluded and explicitly counted.
"""
import math
import numpy as np


def _arrays(values, mask):
    values=np.asarray(values,dtype=float)
    mask=np.asarray(mask)
    if values.ndim != 1 or mask.ndim != 1 or values.shape != mask.shape:
        raise ValueError("Values and mask must be same-sized flat arrays")
    if mask.dtype != np.bool_:
        raise ValueError("Mask must have boolean dtype")
    return values,mask


def apply_threshold(scores, eligible, threshold):
    """Retain every finite eligible score >= threshold; None selects nothing."""
    scores,eligible=_arrays(scores,eligible)
    if threshold is None:
        return np.zeros(scores.shape,dtype=bool)
    if not np.isscalar(threshold) or not np.isfinite(threshold):
        raise ValueError("Threshold must be a finite scalar or None")
    return eligible & np.isfinite(scores) & (scores>=float(threshold))


def select_threshold(scores, eligible, keep_fraction):
    """Return the descending ceil(N*f)-th score and tie-inclusive calibration.

    N counts finite eligible scores. Fractions with denominator N and with
    denominator all eligible pixels are returned separately. Empty populations
    have None fractions; nonempty populations with f=0 have zero fractions.
    """
    scores,eligible=_arrays(scores,eligible)
    if not np.isscalar(keep_fraction) or not np.isfinite(keep_fraction) or not 0<=keep_fraction<=1:
        raise ValueError("keep_fraction must be finite and between zero and one")
    finite=eligible & np.isfinite(scores)
    eligible_count=int(eligible.sum())
    n=int(finite.sum())
    requested=int(math.ceil(n*float(keep_fraction)))
    threshold=None
    if requested:
        candidates=scores[finite]
        threshold=float(np.partition(candidates,n-requested)[n-requested])
    kept=int(apply_threshold(scores,eligible,threshold).sum())
    return {
        "threshold":threshold,
        "requested_keep_fraction":float(keep_fraction),
        "eligible_count":eligible_count,
        "finite_eligible_count":n,
        "requested_keep_count":requested,
        "kept_count":kept,
        "actual_keep_fraction":kept/n if n else None,
        "actual_eligible_fraction":kept/eligible_count if eligible_count else None,
    }


def risk_summary(error, mask):
    """Score absolute finite residuals on mask; bad10 means absolute error > 10.

    This scoring population may be smaller than the GT-free selection population;
    n exposes that difference. Do not use it as the confidence-coverage denominator.
    """
    error,mask=_arrays(error,mask)
    selected=np.abs(error[mask & np.isfinite(error)])
    if not selected.size:
        return {"n":0,"mae":None,"p90":None,"bad10_fraction":None}
    return {
        "n":int(selected.size),
        "mae":float(selected.mean()),
        "p90":float(np.percentile(selected,90)),
        "bad10_fraction":float((selected>10.).mean()),
    }
