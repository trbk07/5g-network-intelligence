"""Hosted-only descriptive completion of T2.5; no fitting, scoring or selection.

Uses only the already transported 0..503 development prefix. Lag statistics are
pairwise Pearson autocorrelations (not a hypothesis test or an error-floor bound).
Relative 24/168-hour phases are not verified calendar timestamps. This audit is
post-outcome documentation and cannot change candidates, policies or deployment.
"""

import hashlib
import json
import os
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_MANIFEST_SHA256 = "a11f7516222198130186d6fea037df0f2fae1752c651cdf46a86751988c54008"
OUTPUT_DIRECTORY = "reports/core_quality/forecastability_completion"
LAGS = (1, 6, 24, 168)
MIN_PAIRS = 24


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def column_correlation(left, right, min_pairs=MIN_PAIRS):
    """Pairwise finite Pearson correlation per beam; constants remain undefined."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Aligned time-by-beam arrays required")
    valid = np.isfinite(left) & np.isfinite(right)
    count = valid.sum(axis=0)
    denominator = np.maximum(count, 1)
    a = np.where(valid, left, 0)
    b = np.where(valid, right, 0)
    da = np.where(valid, left - a.sum(axis=0) / denominator, 0)
    db = np.where(valid, right - b.sum(axis=0) / denominator, 0)
    scale = np.sqrt(np.sum(da * da, axis=0) * np.sum(db * db, axis=0))
    ok = (count >= min_pairs) & (scale > 0)
    result = np.divide(np.sum(da * db, axis=0), scale,
                       out=np.full(count.shape, np.nan), where=ok)
    flags = np.where(count < min_pairs, "insufficient_pairs",
                     np.where(scale == 0, "constant_series", "ok"))
    return result, count, flags


def peer_means(target, group_ids):
    """Observed peer mean excluding the focal beam; no self-correlation shortcut."""
    result = np.full(target.shape, np.nan)
    for group in np.unique(group_ids):
        indices = np.flatnonzero(group_ids == group)
        group_values = target[:, indices]
        observed = np.isfinite(group_values)
        clean = np.where(observed, group_values, 0)
        totals = clean.sum(axis=1, keepdims=True) - clean
        counts = observed.sum(axis=1, keepdims=True) - observed
        result[:, indices] = np.divide(totals, counts, out=np.full(totals.shape, np.nan),
                                      where=counts > 0)
    return result


def beam_table(target, beam_ids):
    """Fit-prefix summaries support diagnostics only; no features are exported."""
    observed = np.isfinite(target)
    count = observed.sum(axis=0)
    totals = np.where(observed, target, 0).sum(axis=0)
    means = np.divide(totals, count, out=np.full(count.shape, np.nan), where=count > 0)
    # Stable exact-size thirds are diagnostic tiers, fixed on this prefix only.
    order = np.argsort(np.nan_to_num(means, nan=-np.inf), kind="stable")
    tiers = np.empty(len(beam_ids), dtype=object)
    for tier, indices in zip(("Low", "Mid", "High"), np.array_split(order, 3)):
        tiers[indices] = tier
    frame = pd.DataFrame({"beam_id": beam_ids, "load_tier": tiers, "observed_hours": count,
                          "missing_hours": target.shape[0] - count, "mean_usage": means})
    for name, mask in (("zero", target == 0), ("active", target > 0)):
        frame[f"{name}_hours"] = mask.sum(axis=0)
        frame[f"{name}_fraction"] = np.divide(mask.sum(axis=0), count,
            out=np.full(count.shape, np.nan), where=count > 0)
    transitions = observed[1:] & observed[:-1]
    frame["transition_observed_pairs"] = transitions.sum(axis=0)
    frame["zero_to_active_count"] = ((target[:-1] == 0) & (target[1:] > 0)).sum(axis=0)
    frame["active_to_zero_count"] = ((target[:-1] > 0) & (target[1:] == 0)).sum(axis=0)
    for lag in LAGS:
        corr, pairs, flags = column_correlation(target[:-lag], target[lag:])
        frame[f"lag{lag}_pearson"] = corr
        frame[f"lag{lag}_pairs"] = pairs
        frame[f"lag{lag}_flag"] = flags
    if not all(re.fullmatch(r"\d+_\d+_\d+", str(beam)) for beam in beam_ids):
        raise ValueError("Expected numeric bs_cell_beam mapping")
    bs = np.array([str(beam).split("_")[0] for beam in beam_ids])
    cells = np.array(["_".join(str(beam).split("_")[:2]) for beam in beam_ids])
    for name, groups in (("cell", cells), ("bs", bs)):
        corr, pairs, flags = column_correlation(target, peer_means(target, groups))
        frame[f"{name}_peer_pearson"] = corr
        frame[f"{name}_peer_pairs"] = pairs
        frame[f"{name}_peer_flag"] = flags
    return frame


def phase_profiles(target, tiers):
    """Pooled per-observation profiles by fit-load tier; missing is never zero."""
    rows = []
    for period in (24, 168):
        phases = np.arange(target.shape[0]) % period
        for tier in ("All", "Low", "Mid", "High"):
            selected = np.ones(target.shape[1], dtype=bool) if tier == "All" else tiers == tier
            for phase in range(period):
                values = target[phases == phase][:, selected]
                finite = values[np.isfinite(values)]
                rows.append({"period_hours": period, "relative_phase": phase, "load_tier": tier,
                    "n_beams": int(selected.sum()), "n_observed": len(finite),
                    "n_missing": int(values.size - len(finite)),
                    "mean_usage": float(finite.mean()) if len(finite) else np.nan,
                    "zero_fraction": float(np.mean(finite == 0)) if len(finite) else np.nan})
    return pd.DataFrame(rows)


def load_prefix(input_root):
    manifests = [p for p in input_root.rglob("input_manifest.json")
                 if file_hash(p) == INPUT_MANIFEST_SHA256]
    if len(manifests) != 1:
        raise ValueError("Exactly one pinned input manifest required")
    root = manifests[0].parent
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    if manifest["data_indices"] != [0, 503]:
        raise ValueError("Development indices must be exactly 0..503")
    path = root / "inputs/development_panel.npz"
    if file_hash(path) != manifest["files"]["inputs/development_panel.npz"]:
        raise ValueError("Prefix checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        values, axis, beams = data["values"], data["time"], data["beam_ids"].astype(str)
    if values.shape != (504, 2880, 4) or not np.array_equal(axis, np.arange(504)):
        raise ValueError("Only the frozen prefix may enter descriptive diagnostics")
    if len(set(beams)) != 2880:
        raise ValueError("Duplicate or incomplete beam axis")
    return values[:, :, 0], beams, manifest


def main():
    if (os.name == "nt" or not Path("/kaggle/working").is_dir()
            or not Path("/kaggle/input").is_dir()):
        raise RuntimeError("Hosted Kaggle diagnostics only; local scientific execution forbidden")
    started = time.monotonic()
    out = Path("/kaggle/working") / OUTPUT_DIRECTORY
    out.mkdir(parents=True, exist_ok=False)
    target, beams, manifest = load_prefix(Path("/kaggle/input"))
    table = beam_table(target, beams)
    profiles = phase_profiles(target, table["load_tier"].to_numpy())
    table.to_csv(out / "forecastability_by_beam.csv", index=False)
    profiles.to_csv(out / "beam_profiles.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for lag in LAGS:
        axes[0].hist(table[f"lag{lag}_pearson"].dropna(), bins=30, histtype="step", label=f"{lag}h")
    axes[0].set(xlabel="Per-beam lag Pearson correlation", ylabel="Beam count")
    axes[0].legend()
    for period, ax in zip((24, 168), axes[1:]):
        for tier in ("Low", "Mid", "High"):
            rows = profiles[(profiles.period_hours == period) & (profiles.load_tier == tier)]
            ax.plot(rows.relative_phase, rows.mean_usage, label=tier)
        ax.set(xlabel=f"Relative phase within {period}h", ylabel="Mean DLPRB usage (dataset units)")
        ax.legend()
    fig.savefig(out / "forecastability_profiles.png", dpi=160)
    plt.close(fig)
    metadata = {"status": "COMPLETE", "purpose": "T2.5 descriptive completion after bounded outcomes; no selection",
        "data_indices": [0, 503], "shape": [504, 2880], "source_transport_commit": manifest["source_commit"],
        "input_manifest_sha256": INPUT_MANIFEST_SHA256,
        "source_sha256": file_hash(Path(__file__)), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "device": "hosted_kaggle_cpu",
        "no_local_execution": True, "model_fits": 0, "holdout_used": False,
        "candidate_selection": False, "policy_selection": False,
        "lag_definition": "Pairwise finite Pearson; >=24 pairs; constant/insufficient flagged",
        "group_definition": "Same-origin observed cell/BS peer mean excluding focal beam; association only",
        "profile_definition": "Pooled finite observations by relative 24h/168h phase and diagnostic fit-load tier",
        "load_tier_definition": "Stable mean-ranked exact thirds on prefix, never exported as model inputs",
        "elapsed_seconds": time.monotonic() - started,
        "files": {p.name: file_hash(p) for p in out.iterdir() if p.is_file()}}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
