"""Explicit raw-score decision policy; selection is hosted-only, never calibration."""

import numpy as np

from src.utils.runtime import require_cloud_training


def decision_metrics(labels, scores, threshold):
    """Count an unchanged threshold's decisions; missing labels stay excluded."""
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    if y.shape != s.shape or not np.isfinite(threshold):
        raise ValueError("Aligned labels/scores and finite threshold required")
    mask = np.isfinite(y) & np.isfinite(s)
    y, s = y[mask], s[mask]
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary labels required")
    positive, alert = y == 1, s >= threshold
    tp, fp = int((positive & alert).sum()), int((~positive & alert).sum())
    fn, tn = int((positive & ~alert).sum()), int((~positive & ~alert).sum())
    return {"n_valid": len(y), "n_excluded": int(mask.size - mask.sum()),
            "base_rate": float(y.mean()) if len(y) else None,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "flags": "|".join(f for condition, f in (
                (not positive.any(), "no_actual_positives"),
                (not (~positive).any(), "no_actual_negatives"),
                (not alert.any(), "no_predicted_positives"),
                (not len(y), "no_valid_pairs")) if condition)}


def select_threshold(labels, scores, fpr_budget):
    """Maximize policy recall under FPR budget without splitting equal-score ties.

    Highest threshold breaks equal-recall ties, avoiding gratuitous false alerts.
    This is policy fitting even though no estimator.fit is involved; enforce the
    same hosted boundary as training. Assessment labels must never reach here
    except a clearly labelled ranking diagnostic whose threshold is not saved.
    """
    require_cloud_training()
    y, s = np.asarray(labels).reshape(-1), np.asarray(scores, dtype=float).reshape(-1)
    if y.shape != s.shape or not 0 <= fpr_budget < 1:
        raise ValueError("Aligned scores and FPR budget in [0,1) required")
    observed = np.isfinite(y)
    if not np.isfinite(s[observed]).all():
        raise ValueError("Policy coverage may not hide nonfinite scores")
    y, s = y[observed], s[observed]
    if not len(y) or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Both classes required for policy selection")
    order = np.argsort(-s, kind="stable")
    sorted_scores, positives = s[order], y[order] == 1
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    tp, fp = np.cumsum(positives)[ends], np.cumsum(~positives)[ends]
    admissible = fp <= fpr_budget * int((y == 0).sum())
    if not admissible.any() or tp[admissible].max() == 0:
        cutoff = float(np.nextafter(s.max(), np.inf))
    else:
        best_tp = tp[admissible].max()
        index = np.flatnonzero(admissible & (tp == best_tp))[0]
        cutoff = float(sorted_scores[ends[index]])
    return cutoff, decision_metrics(y, s, cutoff)
