"""Index-only policy availability checks; no observations, fitting or scoring."""

import pytest

from src.evaluation.origins import evaluation_origins
from src.risk.temporal_policy import validate_policy_assessment_chronology


@pytest.mark.parametrize("horizon,first_origin", [(6, 468), (24, 450)])
def test_target_disjoint_historical_partitions_can_leak_policy_labels(horizon, first_origin):
    origins = evaluation_origins(443, 503, horizon)
    policy = origins + horizon <= 473
    assessment = ~policy
    assert (origins[policy] + horizon).max() < (origins[assessment] + horizon).min()
    assert origins[assessment].min() == first_origin
    with pytest.raises(ValueError, match=f"through 473.*origin {first_origin}"):
        validate_policy_assessment_chronology(origins, horizon, policy, assessment)


def test_historical_one_hour_partition_has_available_policy_labels():
    origins = evaluation_origins(443, 503, 1)
    policy = origins + 1 <= 473
    result = validate_policy_assessment_chronology(origins, 1, policy, ~policy)
    assert result == {
        "latest_policy_target": 473, "earliest_assessment_origin": 473,
        "decision_gap_hours": 0, "n_policy_origins": 30,
        "n_assessment_origins": 30, "n_excluded_origins": 0,
    }


@pytest.mark.parametrize("horizon,n_policy,n_assessment,n_excluded", [
    (1, 30, 30, 0), (6, 25, 25, 5), (24, 7, 7, 23),
])
def test_explicit_origin_embargo_satisfies_availability(
    horizon, n_policy, n_assessment, n_excluded,
):
    # This demonstrates index arithmetic only, not an authorized new evaluation.
    origins = evaluation_origins(443, 503, horizon)
    policy = origins + horizon <= 473
    result = validate_policy_assessment_chronology(origins, horizon, policy, origins >= 473)
    assert result["decision_gap_hours"] == 0
    assert result["n_policy_origins"] == n_policy
    assert result["n_assessment_origins"] == n_assessment
    assert result["n_excluded_origins"] == n_excluded


@pytest.mark.parametrize("origins,horizon,policy,assessment", [
    ([1, 2], 1, [True, False], [True, True]),
    ([1, 2], 1, [False, False], [False, True]),
    ([1, 2], 1, [True, False], [False, False]),
    ([1, 2], 1, [1, 0], [0, 1]),
    ([1, 2], 1, [True], [False, True]),
    ([2, 1], 1, [True, False], [False, True]),
    ([1, 1], 1, [True, False], [False, True]),
    ([1.0, 2.0], 1, [True, False], [False, True]),
    ([1, 2], True, [True, False], [False, True]),
    ([1, 2], 0, [True, False], [False, True]),
])
def test_invalid_axes_and_partitions_fail_closed(origins, horizon, policy, assessment):
    with pytest.raises(ValueError):
        validate_policy_assessment_chronology(origins, horizon, policy, assessment)


def test_worker_rejects_invalid_multihorizon_protocol_before_loading_scores(tmp_path):
    from scripts.run_core_quality import run_risk

    config = {"horizons": [1, 6, 24], "risk": {"policy_target_end": 473}}
    # No panel or saved inputs exist: chronology must fail before either is read.
    with pytest.raises(ValueError, match="through 473.*origin 468"):
        run_risk(None, config, tmp_path, None)
