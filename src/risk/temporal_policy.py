"""Validate decision-time availability without reading observations or fitting."""

import numpy as np


def validate_policy_assessment_chronology(origins, horizon, policy_mask, assessment_mask):
    """Require every policy label to be known at the first assessment origin.

    Disjoint target times alone are insufficient for multi-step forecasts: a
    policy fitted through target time p cannot assess decisions made before p.
    Equality is allowed because observations through origin t are available at t.
    Excluded origins are permitted, so a separately declared protocol can impose
    an embargo without silently assigning those origins to either partition.
    """
    origins = np.asarray(origins)
    policy_mask, assessment_mask = np.asarray(policy_mask), np.asarray(assessment_mask)
    if (origins.ndim != 1 or not origins.size
            or not np.issubdtype(origins.dtype, np.integer)
            or origins.min() < 0 or (np.diff(origins) <= 0).any()
            or isinstance(horizon, (bool, np.bool_))
            or not isinstance(horizon, (int, np.integer)) or horizon < 1):
        raise ValueError("Increasing integer origins and a positive integer horizon required")
    if (policy_mask.shape != origins.shape or assessment_mask.shape != origins.shape
            or policy_mask.dtype != np.dtype(bool) or assessment_mask.dtype != np.dtype(bool)
            or not policy_mask.any() or not assessment_mask.any()
            or (policy_mask & assessment_mask).any()):
        raise ValueError("Nonempty disjoint boolean policy/assessment masks required")
    latest_policy_target = int(origins[policy_mask].max()) + int(horizon)
    earliest_assessment_origin = int(origins[assessment_mask].min())
    if earliest_assessment_origin < latest_policy_target:
        raise ValueError(
            f"Policy labels through {latest_policy_target} are unavailable at "
            f"assessment origin {earliest_assessment_origin}; "
            "target-disjoint partitions do not ensure causal decisions"
        )
    return {
        "latest_policy_target": latest_policy_target,
        "earliest_assessment_origin": earliest_assessment_origin,
        "decision_gap_hours": earliest_assessment_origin - latest_policy_target,
        "n_policy_origins": int(policy_mask.sum()),
        "n_assessment_origins": int(assessment_mask.sum()),
        "n_excluded_origins": int((~policy_mask & ~assessment_mask).sum()),
    }
