"""Versioned causal network/activity features; the frozen causal40 is untouched."""

import numpy as np

from src.data.schema import KPIS, parse_beam_id
from src.features.lightgbm_features import FEATURE_NAMES, build_features

HIERARCHY_NAMES = [
    f"{group}_{kpi}_{summary}"
    for group in ("cell", "bs")
    for kpi in KPIS
    for summary in ("mean_now", "mean_24h")
] + [f"{group}_{summary}" for group in ("cell", "bs")
     for summary in ("active_now", "active_24h", "beam_share_now")]
ACTIVITY_NAMES = (
    [f"beam_active_fraction_{w}h" for w in (6, 24, 168)]
    + [f"beam_observed_fraction_{w}h" for w in (6, 24, 168)]
    + ["zero_to_active_fraction_24h", "hours_since_positive_168h", "no_positive_168h"]
    + [f"beam_quantile_24h_{q}" for q in (25, 75, 95)]
)


def observed_mean(x, axis=0):
    """Preserve all-missing aggregates as NaN, without zero imputation."""
    mask = np.isfinite(x)
    n = mask.sum(axis=axis)
    return np.divide(np.where(mask, x, 0).sum(axis=axis), n,
                     out=np.full(np.shape(n), np.nan), where=n > 0)


def context_features(values, origins, beam_ids, kind):
    """Return origin-major rows using only each origin's 168-hour history.

    All mapped beams must be supplied. A group mean is a mean of observed beam
    measurements, not capacity utilization. No fitted group/beam summaries enter
    inputs. Beam share is undefined if any group member is missing, preventing
    incomplete group totals from masquerading as complete measurements.
    """
    values, origins = np.asarray(values), np.asarray(origins)
    if (kind not in ("hier_h", "hier_a") or values.ndim != 3 or values.shape[2] != 4
            or values.shape[1] != len(beam_ids) or len(set(beam_ids)) != len(beam_ids)
            or origins.ndim != 1 or not origins.size
            or not np.issubdtype(origins.dtype, np.integer)
            or origins.min() < 167 or origins.max() >= len(values)):
        raise ValueError("Aligned panel, unique beam axes and valid history origins required")
    if np.isinf(values[:origins.max() + 1]).any():
        raise ValueError("Infinite observations are invalid")
    keys = np.array([parse_beam_id(b) for b in beam_ids])
    rows = []
    for t in origins:
        history = values[t - 167:t + 1].astype(float, copy=False)
        target = history[:, :, 0]
        columns = []
        if kind == "hier_a":
            for w in (6, 24, 168):
                block = target[-w:]
                columns.append(observed_mean(np.where(np.isfinite(block), block > 0, np.nan)))
            columns.extend(np.isfinite(target[-w:]).mean(0) for w in (6, 24, 168))
            previous, current = target[-24:-1], target[-23:]
            valid = np.isfinite(previous) & np.isfinite(current)
            columns.append(observed_mean(np.where(valid, (previous == 0) & (current > 0), np.nan)))
            positive = np.isfinite(target) & (target > 0)
            seen = positive.any(0)
            # 168 denotes a right-censored duration, accompanied by its own flag.
            columns.append(np.where(seen, np.argmax(positive[::-1], axis=0), 168))
            columns.append((~seen).astype(float))
            quantiles = np.full((3, len(beam_ids)), np.nan)
            observed = np.isfinite(target[-24:]).any(0)
            if observed.any():
                quantiles[:, observed] = np.nanquantile(
                    target[-24:, observed], [0.25, 0.75, 0.95], axis=0)
            columns.extend(quantiles)
        else:
            activity_columns = []
            for depth in (2, 1):
                _, groups = np.unique(keys[:, :depth], axis=0, return_inverse=True)
                summaries = np.full((len(beam_ids), 11), np.nan)
                for group in np.unique(groups):
                    members = np.flatnonzero(groups == group)
                    block = history[-24:, members]
                    per_hour = observed_mean(block, axis=1)
                    for k in range(4):
                        summaries[members, 2*k] = per_hour[-1, k]
                        summaries[members, 2*k+1] = observed_mean(per_hour[:, k])
                    y = block[:, :, 0]
                    activity = np.where(np.isfinite(y), y > 0, np.nan)
                    summaries[members, 8] = observed_mean(activity[-1])
                    summaries[members, 9] = observed_mean(activity, axis=None)
                    total = y[-1].sum()  # A missing member makes total and share undefined.
                    if np.isfinite(total) and total > 0:
                        summaries[members, 10] = y[-1] / total
                columns.extend(summaries[:, :8].T)
                activity_columns.extend(summaries[:, 8:].T)
            columns.extend(activity_columns)
        rows.append(np.stack(columns, axis=-1))
    names = HIERARCHY_NAMES if kind == "hier_h" else ACTIVITY_NAMES
    return np.stack(rows).reshape(-1, len(names)).astype(np.float32)


def build_network_features(values, origins, horizon, beam_ids, arm, phase_origins=None):
    """Shared training/history-only inference interface, with explicit group axes."""
    if arm not in ("hier_c0", "hier_h", "hier_a"):
        raise ValueError("Unknown predeclared ablation arm")
    base = build_features(values, origins, horizon, phase_origins=phase_origins)
    if arm == "hier_c0":
        return base
    return np.column_stack([base, context_features(values, origins, beam_ids, arm)])


def feature_names(arm):
    if arm not in ("hier_c0", "hier_h", "hier_a"):
        raise ValueError("Unknown predeclared ablation arm")
    return FEATURE_NAMES + {"hier_c0": [], "hier_h": HIERARCHY_NAMES,
                            "hier_a": ACTIVITY_NAMES}[arm]
