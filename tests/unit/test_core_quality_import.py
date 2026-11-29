"""Evidence integrity checks only: no checkpoint loading, fitting or scoring."""

import json
import shutil
from pathlib import Path

import pytest

from scripts.import_core_quality import REPORTS, checked_member, digest, import_evidence
from src.utils.config import load_config


@pytest.fixture
def evidence(tmp_path):
    """Reconstruct only the committed aggregate/metadata transport."""
    committed = Path("reports/core_quality")
    source = tmp_path / "source"
    reports = source / "reports/core_quality"
    reports.mkdir(parents=True)
    for name in (*REPORTS, "output_manifest.json"):
        shutil.copyfile(committed / name, reports / name)
    shutil.copyfile(committed / "input_manifest.json", source / "input_manifest.json")
    for path in (committed / "model_metadata").rglob("h*.json"):
        relative = path.relative_to(committed / "model_metadata")
        target = source / "artifacts/core_quality" / relative.with_suffix("") / "meta.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    package = json.loads((committed / "package.json").read_text(encoding="utf-8"))
    return source, tmp_path / "imported", package, load_config("configs/core_quality.yaml")


def test_import_is_repeatable_and_conflicts_preserve_destination(evidence):
    first = import_evidence(*evidence)
    assert first == import_evidence(*evidence)
    assert first["model_metadata_verified"] == 18
    destination = evidence[1]
    existing = destination / "forecast_ablation.csv"
    existing.write_text("different evidence", encoding="utf-8")
    with pytest.raises(ValueError, match="Existing evidence differs"):
        import_evidence(*evidence)
    assert existing.read_text(encoding="utf-8") == "different evidence"


def test_tampered_aggregate_is_rejected_before_import(evidence):
    path = evidence[0] / "reports/core_quality/risk_comparison.csv"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Hash mismatch"):
        import_evidence(*evidence)
    assert not evidence[1].exists()


@pytest.mark.parametrize("field,value,message", [
    ("holdout_used", True, "Forbidden boundary: holdout_used"),
    ("device", "local_cpu", "Hosted runtime evidence required"),
])
def test_matching_hash_cannot_authorize_holdout_or_local_execution(evidence, field, value, message):
    source, destination, package, config = evidence
    reports = source / "reports/core_quality"
    path = reports / "run_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata[field] = value
    path.write_text(json.dumps(metadata), encoding="utf-8")
    manifest_path = reports / "output_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["reports/core_quality/run_metadata.json"] = digest(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        import_evidence(source, destination, package, config)
    assert not destination.exists()


def test_evidence_path_cannot_escape_root(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    root = tmp_path / "source"
    root.mkdir()
    with pytest.raises(ValueError, match="Unsafe evidence path"):
        checked_member(root, "../outside.txt", digest(outside))
