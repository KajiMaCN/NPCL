"""Validation-selected MCC threshold and tie-aware filtered ranking."""

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def probability(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


def select_threshold(labels, logits, prefer_low=False):
    probabilities = probability(logits)
    order = np.argsort(-probabilities, kind="stable")
    p, y = probabilities[order], labels[order].astype(np.int64)
    ends = np.flatnonzero(np.r_[p[1:] != p[:-1], True])
    tp = np.cumsum(y)[ends].astype(np.float64)
    fp = np.cumsum(1 - y)[ends].astype(np.float64)
    fn, tn = y.sum() - tp, len(y) - y.sum() - fp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(
        tp * tn - fp * fn, denominator, out=np.zeros_like(tp), where=denominator > 0
    )
    chosen = len(mcc) - 1 - np.argmax(mcc[::-1]) if prefer_low else np.argmax(mcc)
    return float(p[ends[chosen]])


def classification(labels, logits, threshold=None, raw_scores=False):
    scores = logits.copy()
    if not raw_scores:
        if scores.size and np.ptp(scores) <= 1e-6:
            scores = np.zeros_like(scores)
        scores = probability(scores)
    result = {
        "AUROC": float(roc_auc_score(labels, scores)),
        "AP": float(average_precision_score(labels, scores)),
    }
    if threshold is not None:
        result["MCC"] = float(
            matthews_corrcoef(labels, probability(logits) >= threshold)
        )
    return result


def filtered_ranks(scores, labels):
    """Each positive competes with unknown targets, excluding other known positives."""
    if scores.size and np.ptp(scores) <= 1e-6:
        scores = np.zeros_like(scores)
    negative = scores[labels == 0]
    rr, hits = [], []
    for score in scores[labels == 1]:
        greater = int(np.sum(negative > score))
        ties = int(np.sum(negative == score)) + 1
        rr.append(float(np.mean(1 / (greater + 1 + np.arange(ties)))))
        hits.append(min(ties, max(0, 10 - greater)) / ties)
    return rr, hits
