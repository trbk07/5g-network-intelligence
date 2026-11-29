"""Aggregate import and frozen-evidence boundaries; no scientific scoring."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.import_core_quality import digest
from scripts.import_risk_policy_correction import import_correction


@pytest.fixture
def evidence(tmp_path):
    base = Path("reports/core_quality/risk_policy_correction")
    source = tmp_path / "source"
    shutil.copytree(base / "results", source)
    package = json.loads((base / "package.json").read_text(encoding="utf-8"))
    config = json.loads(Path("configs/risk_policy_correction.json").read_text(encoding="utf-8"))
    return source, tmp_path / "imported", package, config


def reseal(source, name, transform):
    path = source / name
    value = json.loads(path.read_text(encoding="utf-8"))
    transform(value)
    path.write_text(json.dumps(value), encoding="utf-8")
    manifest_path = source / "output_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][name] = digest(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_import_is_idempotent_and_conflicting_evidence_is_preserved(evidence):
    result = import_correction(*evidence)
    assert result == import_correction(*evidence)
    assert result["rows_verified"] == 36 and result["model_fits"] == 0
    target = evidence[1] / "risk_comparison_corrected.csv"
    target.write_bytes(b"preserve this conflicting evidence")
    with pytest.raises(ValueError, match="Existing correction differs"):
        import_correction(*evidence)
    assert target.read_bytes() == b"preserve this conflicting evidence"


def test_tampered_metrics_fail_before_any_copy(evidence):
    path = evidence[0] / "risk_comparison_corrected.csv"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Hash mismatch"):
        import_correction(*evidence)
    assert not evidence[1].exists()


@pytest.mark.parametrize("field,value", [
    ("model_fits", 1), ("holdout_used", True), ("runtime", "local_cpu"),
])
def test_matching_hash_cannot_authorize_training_holdout_or_local_scoring(evidence, field, value):
    reseal(evidence[0], "run_metadata.json", lambda data: data.update({field: value}))
    with pytest.raises(ValueError, match="Forbidden|hosted"):
        import_correction(*evidence)
    assert not evidence[1].exists()


def test_cutoff_reselection_is_rejected_even_with_matching_hash(evidence):
    def change(data):
        data["h24_warning"]["cutoffs"]["direct_risk"] += 0.01
    reseal(evidence[0], "frozen_decisions.json", change)
    with pytest.raises(ValueError, match="Frozen cutoffs"):
        import_correction(*evidence)
    assert not evidence[1].exists()


def test_noncausal_partition_is_rejected_even_with_matching_hash(evidence):
    def change(data):
        data[-1]["earliest_assessment_origin"] = 450
    reseal(evidence[0], "partition_audit.json", change)
    with pytest.raises(ValueError, match="Causal partition"):
        import_correction(*evidence)
    assert not evidence[1].exists()


def test_import_never_loads_raw_arrays(evidence, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Raw arrays must not be loaded locally")
    monkeypatch.setattr(np, "load", forbidden)
    assert import_correction(*evidence)["raw_scores_or_checkpoints_loaded"] is False
