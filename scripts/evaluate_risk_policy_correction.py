"""Hosted-only correction of archived frozen decisions; no fitting or selection."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

from scripts.run_core_quality import risk_ci, write_json
from src.data.schema import parse_beam_id
from src.risk.alert_policy import decision_metrics
from src.risk.temporal_policy import validate_policy_assessment_chronology
from src.utils.runtime import require_cloud_training

MODELS = ("persistence", "seasonal24", "seasonal168", "hurdle", "fixed_mlp_blend", "direct_risk")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_member(root, relative, manifest):
    """Validate an explicitly allowed original member before loading any array."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe original member: {relative}")
    if digest(path) != manifest[relative]:
        raise ValueError(f"Original evidence hash mismatch: {relative}")
    return path


def correction_masks(origins, horizon, policy_time, config):
    """Use a preregistered availability embargo, never a metric-selected window."""
    expected = np.arange(config["score_start_origin"], config["score_target_end"] - horizon + 1)
    if not np.array_equal(origins, expected):
        raise ValueError("Original score origin axis mismatch")
    if np.asarray(policy_time).dtype != np.dtype(bool) or not np.array_equal(
        policy_time, origins + horizon <= config["policy_target_end"]
    ):
        raise ValueError("Original policy partition mismatch")
    assessment = origins >= config["assessment_origin_min"]
    details = validate_policy_assessment_chronology(origins, horizon, policy_time, assessment)
    if details["n_assessment_origins"] != config["expected_assessment_origins"][str(horizon)]:
        raise ValueError("Predeclared corrected assessment count mismatch")
    return assessment, details


def frozen_policy(policies, original_rows, horizon, level):
    """Read the original comparator choice and cutoffs; never rank alternatives."""
    rows = original_rows[(original_rows.horizon == horizon) & (original_rows.level == level)
                         & (original_rows.partition == "policy")]
    if len(rows) != len(MODELS) or set(rows.model) != set(MODELS):
        raise ValueError("Original policy rows incomplete or duplicated")
    choices = rows.strongest_policy_control.unique()
    if len(choices) != 1 or choices[0] not in MODELS[:-1]:
        raise ValueError("Original frozen comparator identity is invalid")
    cutoffs = {}
    for name in MODELS:
        item = policies[f"h{horizon}_{level}_{name}"]
        cutoff = item["threshold"]
        row = rows[rows.model == name].iloc[0]
        if item["model_refit"] is not False or not np.isfinite(cutoff):
            raise ValueError("Non-frozen or invalid policy")
        if cutoff != row.threshold or item["policy_target_indices"][1] != 473:
            raise ValueError("Frozen cutoff or policy availability metadata changed")
        cutoffs[name] = float(cutoff)
    return str(choices[0]), cutoffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/risk_policy_correction"))
    parser.add_argument("--config", type=Path, default=Path("configs/risk_policy_correction.json"))
    args = parser.parse_args()
    # Even evaluation without fit stays hosted. Never bypass this for local tests.
    require_cloud_training()
    started = time.monotonic()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if (config["max_model_fits"] != 0 or config["max_policy_selections"] != 0
            or config["new_calibration"] or config["fresh_test"] or config["production_change"]):
        raise ValueError("Correction cannot authorize fitting, selection or promotion")
    if args.output.exists():
        raise ValueError("Correction namespace already exists; refusing a duplicate run")
    candidates = [p for p in args.input_root.rglob("output_manifest.json")
                  if digest(p) == config["original_output_manifest_sha256"]]
    if len(candidates) != 1:
        raise ValueError("Attach exactly one pinned original kernel output")
    manifest_path = candidates[0]
    root = manifest_path.parents[2]
    if args.output.resolve().is_relative_to(args.input_root.resolve()):
        raise ValueError("Correction output cannot be inside original read-only inputs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    prefix = "reports/core_quality/"
    members = [prefix + name for name in ("run_metadata.json", "risk_policies.json", "risk_comparison.csv")]
    members += [prefix + f"risk_h{h}_{level}.npz"
                for h in config["horizons"] for level in config["levels"]]
    files = {name: checked_member(root, name, manifest) for name in members}
    original = json.loads(files[prefix + "run_metadata.json"].read_text(encoding="utf-8"))
    if (original["status"] != "COMPLETE" or original["device"] != "hosted_kaggle_cpu"
            or original["source_commit"] != config["original_source_commit"]
            or original["dataset_provenance"]["prefix_only"] != [0, 503]
            or original["dataset_provenance"]["original_values_504_onward_present"] is not False
            or any(original[k] for k in ("holdout_used", "validation_504_671_used", "production_promoted"))):
        raise ValueError("Original hosted provenance or forbidden-boundary mismatch")
    policies = json.loads(files[prefix + "risk_policies.json"].read_text(encoding="utf-8"))["policies"]
    original_rows = pd.read_csv(files[prefix + "risk_comparison.csv"], converters={"threshold": float})
    rows, intervals, partitions, frozen = [], [], [], {}
    reference_beams = None
    for h in config["horizons"]:
        for level in config["levels"]:
            if time.monotonic() - started > config["max_worker_seconds"]:
                raise RuntimeError("Correction time cap exceeded; no automatic rerun")
            name = prefix + f"risk_h{h}_{level}.npz"
            with np.load(files[name], allow_pickle=False) as data:
                origins, beams = data["origins"], data["beam_ids"]
                assessment, details = correction_masks(origins, h, data["policy_time"], config)
                if len(beams) != config["expected_beams"] or len(set(beams)) != len(beams):
                    raise ValueError("Original beam axis invalid")
                if reference_beams is None:
                    reference_beams = beams.copy()
                np.testing.assert_array_equal(beams, reference_beams)
                clusters = np.array([parse_beam_id(str(beam))[0] for beam in beams])
                labels = data["labels"][assessment]
                if labels.shape != (int(assessment.sum()), len(beams)):
                    raise ValueError("Original labels are misaligned")
                mask = np.isfinite(labels)
                if not mask.any() or not np.isin(labels[mask], [0, 1]).all():
                    raise ValueError("Binary eligible labels required")
                control, cutoffs = frozen_policy(policies, original_rows, h, level)
                frozen[f"h{h}_{level}"] = {"comparator": control, "cutoffs": cutoffs}
                predictions = {}
                for model in MODELS:
                    score = data[model][assessment]
                    if score.shape != labels.shape or not np.isfinite(score[mask]).all():
                        raise ValueError("Correction cannot hide score coverage loss")
                    if model == "direct_risk" and ((score[mask] < 0) | (score[mask] > 1)).any():
                        raise ValueError("Original direct scores outside probability range")
                    metrics = decision_metrics(labels, score, cutoffs[model])
                    metrics["average_precision"] = (
                        float(average_precision_score(labels[mask], score[mask]))
                        if (labels[mask] == 1).any() else None
                    )
                    metrics["brier"] = (float(np.mean((labels[mask] - score[mask]) ** 2))
                                        if model == "direct_risk" else None)
                    predictions[model] = score >= cutoffs[model]
                    rows.append({"horizon": h, "level": level, "model": model,
                                 "frozen_comparator": control, "threshold": cutoffs[model],
                                 "n_origins": int(assessment.sum()), "n_beams": len(beams),
                                 "coverage": float(mask.mean()),
                                 "budget_met": bool(metrics["fpr"] is not None
                                                    and metrics["fpr"] <= config["fpr_budget"]),
                                 **metrics})
                intervals.append({"horizon": h, "level": level, "comparator": control,
                                  **risk_ci(labels, predictions["direct_risk"], predictions[control],
                                            mask, clusters, config["bootstrap_repetitions"], config["seed"])})
                partitions.append({"horizon": h, "level": level, **details,
                                   "assessment_target_min": int((origins[assessment] + h).min()),
                                   "assessment_target_max": int((origins[assessment] + h).max())})
    # No output can overwrite the original evidence tree; only aggregates leave Kaggle.
    if time.monotonic() - started > config["max_worker_seconds"]:
        raise RuntimeError("Correction time cap exceeded; no automatic rerun")
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(args.output / "risk_comparison_corrected.csv", index=False)
    write_json(args.output / "risk_intervals_corrected.json", intervals)
    write_json(args.output / "partition_audit.json", partitions)
    write_json(args.output / "frozen_decisions.json", frozen)
    write_json(args.output / "run_metadata.json", {
        "status": "COMPLETE", "protocol": config, "model_fits": 0, "policy_selections": 0,
        "calibration_fits": 0, "fresh_test": False, "production_promoted": False,
        "holdout_used": False, "validation_504_671_used": False,
        "runtime": "hosted_kaggle_cpu", "elapsed_seconds": time.monotonic() - started,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "input_files": {name: manifest[name] for name in members},
        "original_output_manifest_sha256": digest(manifest_path),
        "code_sha256": digest(Path(__file__)), "config_sha256": digest(args.config),
        "warning": "Bug correction on previously viewed development; not independent generalization.",
    })
    write_json(args.output / "output_manifest.json", {"files": {
        p.name: digest(p) for p in args.output.iterdir() if p.is_file()
    }})
    print("FROZEN_POLICY_CHRONOLOGY_CORRECTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
