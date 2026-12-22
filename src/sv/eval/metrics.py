"""Verification metrics from trial scores."""

import numpy as np

def get_error_rates(scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (false positive rate, false negative rate, thresholds)"""
    
    scores, labels = np.asarray(scores), np.asarray(labels)
    if len(scores) != len(labels):
        raise ValueError("Number of scores and labels must match")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 or 1")
    if len(np.unique(labels)) != 2:
        raise ValueError("Need both same- and different-speaker trials")

    # Sort by descending order
    score_order = np.argsort(-scores)
    scores, labels = scores[score_order], labels[score_order]

    is_last = np.append(np.diff(scores) != 0, True) # Handles duplicate scores

    thresholds = np.concatenate(([np.inf], scores[is_last]))

    fpr = np.concatenate(([0],np.cumsum(labels == 0)[is_last]/np.sum(labels == 0)))
    fnr = np.concatenate(([1],1-(np.cumsum(labels == 1)[is_last]/np.sum(labels == 1))))

    return (fpr, fnr, thresholds)

def compute_eer(fpr: np.ndarray, fnr: np.ndarray) -> float:
    """Return the equal error rate as a fraction, linearly interpolated."""

    diff = fpr - fnr
    if diff[0] >= 0 or diff[-1] < 0:
        raise ValueError("Error rates must cross")
    
    first_pos_ind = np.searchsorted(diff,0)

    return float(np.interp(0,diff[first_pos_ind-1:first_pos_ind+1],fpr[first_pos_ind-1:first_pos_ind+1]))



def compute_min_dcf(fpr: np.ndarray, fnr: np.ndarray, p_target: float = 0.01,
                    c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    """Return the minimum detection cost, normalized by the best trivial system."""
    
    fn_weight = c_miss * p_target
    fp_weight = c_fa * (1 - p_target)

    dcf = fn_weight * fnr + fp_weight * fpr

    return float(np.min(dcf) / min(fn_weight, fp_weight))
