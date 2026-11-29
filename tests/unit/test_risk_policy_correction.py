"""Validate indices and immutable input contracts only; no policy fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_risk_policy_correction import checked_member, correction_masks, frozen_policy
from src.utils.runtime import is_cloud_runtime


@pytest.fixture
def config():
    return json.loads(Path("configs/risk_policy_correction.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("horizon,count", [(1, 30), (6, 25), (24, 7)])
def test_correction_uses_only_origins_with_fully_available_policy(horizon, count, config):
    origins = np.arange(443, 504 - horizon)
    policy = origins + horizon <= 473
    assessment, details = correction_masks(origins, horizon, policy, config)
    assert assessment.sum() == count
    assert origins[assessment].min() == details["latest_policy_target"] == 473


def test_shortening_embargo_or_changing_original_axis_fails(config):
    origins = np.arange(443, 480)
    policy = origins + 24 <= 473
    with pytest.raises(ValueError, match="unavailable"):
        correction_masks(origins, 24, policy, {**config, "assessment_origin_min": 450})
    with pytest.raises(ValueError, match="origin axis"):
        correction_masks(origins[:-1], 24, policy[:-1], config)
    with pytest.raises(ValueError, match="policy partition"):
        correction_masks(origins, 24, ~policy, config)


@pytest.mark.parametrize("horizon", [1, 6, 24])
@pytest.mark.parametrize("level", ["warning", "critical"])
def test_original_frozen_decisions_are_read_without_reselection(horizon, level):
    root = Path("reports/core_quality")
    policies = json.loads((root / "risk_policies.json").read_text(encoding="utf-8"))["policies"]
    rows = pd.read_csv(root / "risk_comparison.csv", converters={"threshold": float})
    control, cutoffs = frozen_policy(policies, rows, horizon, level)
    assert control == "fixed_mlp_blend"
    key = f"h{horizon}_{level}_direct_risk"
    assert cutoffs["direct_risk"] == policies[key]["threshold"]
    policies[key]["threshold"] += 0.01
    with pytest.raises(ValueError, match="cutoff"):
        frozen_policy(policies, rows, horizon, level)


def test_original_member_hash_and_path_are_enforced(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_bytes(b"original")
    manifest = {"evidence.json": hashlib.sha256(b"original").hexdigest()}
    assert checked_member(tmp_path, "evidence.json", manifest) == path.resolve()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        checked_member(tmp_path, "evidence.json", manifest)
    with pytest.raises(ValueError, match="unsafe"):
        checked_member(tmp_path, "../outside.json", {})


def test_correction_entrypoint_is_forbidden_locally(monkeypatch):
    if is_cloud_runtime():
        pytest.skip("Local execution boundary assertion")
    from scripts.evaluate_risk_policy_correction import main

    monkeypatch.setattr("sys.argv", ["evaluate_risk_policy_correction"])
    with pytest.raises(RuntimeError, match="Local model training is forbidden"):
        main()
