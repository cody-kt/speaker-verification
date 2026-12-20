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
    score_order = np.argsort(-scores)
    scores, labels = scores[score_order], labels[score_order]

    is_last = np.append(np.diff(scores) != 0, True)

    thresholds = np.concatenate(([np.inf], scores[is_last]))

    fpr = np.concatenate(([0],np.cumsum(labels == 0)[is_last]/np.sum(labels == 0)))
    fnr = np.concatenate(([1],1-(np.cumsum(labels == 1)[is_last]/np.sum(labels == 1))))

    error_rates = (fpr, fnr, thresholds)

    return error_rates