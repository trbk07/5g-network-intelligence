"""Verify and import hosted aggregate evidence only; never fit or rescore targets."""

import argparse
import hashlib
import json
from pathlib import Path

from src.features.network_context import feature_names
from src.utils.config import load_config


REPORTS = (
    "forecast_ablation.csv", "forecast_diagnostics.csv", "forecast_intervals.csv",
    "risk_comparison.csv", "risk_intervals.json", "risk_policies.json", "run_metadata.json",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_member(root, relative, expected):
    """Reject traversal and content changes before any destination is written."""
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f"Unsafe evidence path: {relative}")
    require(path.is_file() and digest(path) == expected, f"Hash mismatch: {relative}")
    return path


def import_evidence(source, destination, package, config):
    reports = source / "reports/core_quality"
    manifest_path = reports / "output_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    inputs = checked_member(source, "input_manifest.json", package["input_manifest_sha256"])
    input_manifest = json.loads(inputs.read_text(encoding="utf-8"))
    require(input_manifest["source_commit"] == package["source_commit"], "Source mismatch")
    require(input_manifest["data_indices"] == [0, 503], "Development boundary mismatch")
    require(input_manifest["checkpoints_in_transport"] is False, "Checkpoint transport forbidden")

    pending = {"output_manifest.json": manifest_path, "input_manifest.json": inputs}
    for name in REPORTS:
        member = "reports/core_quality/" + name
        pending[name] = checked_member(source, member, manifest[member])
    metadata = json.loads(pending["run_metadata.json"].read_text(encoding="utf-8"))
    require(metadata["status"] == "COMPLETE", "Hosted run incomplete")
    require(metadata["protocol"] == config, "Protocol/config mismatch")
    require(metadata["source_commit"] == package["source_commit"], "Run source mismatch")
    require(metadata["input_manifest_sha256"] == digest(inputs), "Run transport mismatch")
    require(metadata["config_sha256"] == input_manifest["files"]["configs/core_quality.yaml"],
            "Run config hash mismatch")
    require(metadata["device"] == "hosted_kaggle_cpu", "Hosted runtime evidence required")
    for flag in ("holdout_used", "validation_504_671_used", "production_promoted"):
        require(metadata[flag] is False, f"Forbidden boundary: {flag}")
    provenance = metadata["dataset_provenance"]
    require(provenance["prefix_only"] == [0, 503]
            and provenance["original_values_504_onward_present"] is False,
            "Observed validation/holdout present")
    expected_fits = len(config["folds"]) * len(config["arms"]) * len(config["horizons"])
    require(metadata["model_fits"] == expected_fits <= config["max_fits"], "Fit budget mismatch")
    require(0 < metadata["elapsed_seconds"] <= config["max_hosted_seconds"], "Runtime budget exceeded")

    for fold in config["folds"]:
        for arm in config["arms"]:
            for horizon in config["horizons"]:
                relative = f"artifacts/core_quality/{fold['name']}/{arm}/h{horizon}/meta.json"
                path = checked_member(source, relative, manifest[relative])
                model = json.loads(path.read_text(encoding="utf-8"))
                require(model["fold"] == fold and model["arm"] == arm
                        and model["horizon"] == horizon, "Model axis mismatch")
                require(model["source_commit"] == package["source_commit"], "Model source mismatch")
                require(model["feature_names"] == feature_names(arm), "Feature schema mismatch")
                schema = hashlib.sha256("\n".join(model["feature_names"]).encode()).hexdigest()
                require(model["schema_sha256"] == schema, "Feature schema hash mismatch")
                require(model["model_sha256"] == manifest[relative.replace("meta.json", "model.txt")],
                        "Hosted checkpoint identity mismatch")
                require(0 < model["best_iteration"] <= config["max_rounds"], "Invalid stopping round")
                require(model["training_stride"] == config["training_stride"], "Stride mismatch")
                for key, value in {**config["params"], "seed": config["seed"]}.items():
                    require(model["params"][key] == value, f"Model parameter mismatch: {key}")
                pending[f"model_metadata/{fold['name']}/{arm}/h{horizon}.json"] = path

    # Preflight the whole import before copying. Repeated identical imports are safe;
    # conflicting evidence requires a new namespace, never an overwrite switch.
    for name, path in pending.items():
        target = destination / name
        require(not target.exists() or digest(target) == digest(path), f"Existing evidence differs: {name}")
    for name, path in pending.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(path.read_bytes())
    return {"status": "VERIFIED", "scope": "Transport/metadata validation of hosted aggregates; no local scoring",
            "source_commit": metadata["source_commit"], "model_metadata_verified": expected_fits,
            "model_checkpoint_bytes_downloaded_or_loaded": False,
            "raw_records_downloaded_or_scored": False,
            "hosted_seconds": metadata["elapsed_seconds"], "production_promoted": False,
            "files": {name: digest(path) for name, path in pending.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=Path("reports/core_quality"))
    args = parser.parse_args()
    package = json.loads(Path("reports/core_quality/package.json").read_text(encoding="utf-8"))
    result = import_evidence(args.source, args.destination, package, load_config("configs/core_quality.yaml"))
    output = args.destination / "import_verification.json"
    content = json.dumps(result, indent=2) + "\n"
    require(not output.exists() or output.read_text(encoding="utf-8") == content, "Import receipt differs")
    output.write_text(content, encoding="utf-8", newline="\n")
    print(f"VERIFIED: {len(result['files'])} aggregate/metadata files; no checkpoints or raw records imported")


if __name__ == "__main__":
    main()
