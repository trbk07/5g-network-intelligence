"""Verify/import hosted correction aggregates; never load raw scores or fit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_risk_policy_correction import MODELS, correction_masks, frozen_policy
from scripts.import_core_quality import checked_member, digest, require

FILES = {"risk_comparison_corrected.csv", "risk_intervals_corrected.json",
         "partition_audit.json", "frozen_decisions.json", "run_metadata.json"}


def import_correction(source, destination, package, config, original_root=Path("reports/core_quality")):
    """Preflight all identities and availability before any idempotent copying."""
    source, destination = Path(source), Path(destination)
    manifest_path = source / "output_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    require(set(manifest) == FILES, "Unexpected correction members")
    pending = {name: checked_member(source, name, manifest[name]) for name in sorted(FILES)}
    pending["output_manifest.json"] = manifest_path
    meta = json.loads(pending["run_metadata.json"].read_text(encoding="utf-8"))
    require(meta["status"] == "COMPLETE" and meta["runtime"] == "hosted_kaggle_cpu",
            "Complete hosted correction required")
    require(meta["protocol"] == config, "Correction protocol mismatch")
    for field in ("model_fits", "policy_selections", "calibration_fits"):
        require(meta[field] == 0, f"Forbidden correction activity: {field}")
    for field in ("fresh_test", "production_promoted", "holdout_used", "validation_504_671_used"):
        require(meta[field] is False, f"Forbidden correction boundary: {field}")
    require(0 < meta["elapsed_seconds"] <= config["max_worker_seconds"], "Correction budget exceeded")
    require(meta["code_sha256"] == package["worker_code_sha256"]
            and meta["config_sha256"] == package["config_sha256"], "Pinned correction source mismatch")
    require(meta["original_output_manifest_sha256"] == config["original_output_manifest_sha256"],
            "Original output identity mismatch")
    original_manifest = json.loads((original_root / "output_manifest.json").read_text(encoding="utf-8"))["files"]
    expected_members = ["reports/core_quality/" + n for n in (
        "risk_policies.json", "risk_comparison.csv", "run_metadata.json")]
    expected_members += [f"reports/core_quality/risk_h{h}_{level}.npz"
                         for h in config["horizons"] for level in config["levels"]]
    require(meta["input_files"] == {name: original_manifest[name] for name in expected_members},
            "Original score/policy identities mismatch")
    policies = json.loads((original_root / "risk_policies.json").read_text(encoding="utf-8"))["policies"]
    original_rows = pd.read_csv(original_root / "risk_comparison.csv", converters={"threshold": float})
    expected_decisions, expected_partitions = {}, []
    for h in config["horizons"]:
        origins = np.arange(config["score_start_origin"], config["score_target_end"] - h + 1)
        assessment, details = correction_masks(origins, h, origins + h <= 473, config)
        for level in config["levels"]:
            control, cutoffs = frozen_policy(policies, original_rows, h, level)
            expected_decisions[f"h{h}_{level}"] = {"comparator": control, "cutoffs": cutoffs}
            expected_partitions.append({"horizon": h, "level": level, **details,
                                        "assessment_target_min": int((origins[assessment] + h).min()),
                                        "assessment_target_max": int((origins[assessment] + h).max())})
    require(json.loads(pending["frozen_decisions.json"].read_text(encoding="utf-8")) == expected_decisions,
            "Frozen cutoffs/comparator changed")
    require(json.loads(pending["partition_audit.json"].read_text(encoding="utf-8")) == expected_partitions,
            "Causal partition audit mismatch")
    rows = pd.read_csv(pending["risk_comparison_corrected.csv"], converters={"threshold": float})
    expected_keys = {(h, level, model) for h in config["horizons"]
                     for level in config["levels"] for model in MODELS}
    require(len(rows) == len(expected_keys)
            and set(zip(rows.horizon, rows.level, rows.model, strict=True)) == expected_keys,
            "Correction row population mismatch")
    for row in rows.itertuples(index=False):
        decision = expected_decisions[f"h{row.horizon}_{row.level}"]
        require(row.frozen_comparator == decision["comparator"]
                and row.threshold == decision["cutoffs"][row.model], "Row decision identity mismatch")
        require(row.n_origins == config["expected_assessment_origins"][str(row.horizon)]
                and row.n_beams == config["expected_beams"] and 0 <= row.coverage <= 1,
                "Correction count/coverage mismatch")
        counts = [row.TP, row.FP, row.FN, row.TN]
        require(all(n >= 0 and n == int(n) for n in counts) and sum(counts) == row.n_valid,
                "Inconsistent aggregate confusion counts")
    intervals = json.loads(pending["risk_intervals_corrected.json"].read_text(encoding="utf-8"))
    require(len(intervals) == len(expected_decisions)
            and {(x["horizon"], x["level"]) for x in intervals}
            == {(h, level) for h in config["horizons"] for level in config["levels"]},
            "Correction interval population mismatch")
    for item in intervals:
        require(item["comparator"] == expected_decisions[f"h{item['horizon']}_{item['level']}"]["comparator"],
                "Interval comparator changed")
        for metric in ("recall", "precision"):
            interval = item[metric]
            n = interval["valid_resamples"]
            require(0 <= n <= config["bootstrap_repetitions"] and n == int(n),
                    "Invalid interval resample count")
            if n:
                require(-1 <= interval["lower"] <= interval["upper"] <= 1,
                        "Invalid interval bounds")
            else:
                require(interval["lower"] is None and interval["upper"] is None,
                        "Undefined interval must remain null")
    for name, path in pending.items():
        target = destination / name
        require(not target.exists() or digest(target) == digest(path), f"Existing correction differs: {name}")
    for name, path in pending.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(path.read_bytes())
    return {"status": "VERIFIED", "scope": "Transport, frozen-decision and index-only causal validation",
            "source_commit": package["source_commit"], "kernel": package["kernel"], "kernel_version": 1,
            "rows_verified": len(rows), "model_fits": 0, "policy_selections": 0,
            "raw_scores_or_checkpoints_loaded": False, "scientific_metrics_recomputed_locally": False,
            "worker_elapsed_seconds": meta["elapsed_seconds"],
            "files": {name: digest(path) for name, path in pending.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path,
                        default=Path("reports/core_quality/risk_policy_correction/results"))
    args = parser.parse_args()
    base = Path("reports/core_quality/risk_policy_correction")
    package = json.loads((base / "package.json").read_text(encoding="utf-8"))
    config = json.loads(Path("configs/risk_policy_correction.json").read_text(encoding="utf-8"))
    result = import_correction(args.source, args.destination, package, config)
    receipt = base / "import_verification.json"
    content = json.dumps(result, indent=2) + "\n"
    if receipt.exists():
        require(json.loads(receipt.read_text(encoding="utf-8")) == result, "Existing import receipt differs")
    else:
        receipt.write_text(content, encoding="utf-8", newline="\n")
    print(f"VERIFIED: {result['rows_verified']} rows, unchanged cutoffs/comparator, causal origins; no local scoring")


if __name__ == "__main__":
    main()
