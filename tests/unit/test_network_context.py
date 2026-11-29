"""Causal feature examples and parity only: no fitting or scientific evaluation."""

import numpy as np
import pytest

from src.features.network_context import build_network_features, context_features, feature_names
from src.risk.alert_policy import decision_metrics, select_threshold
from src.utils.runtime import is_cloud_runtime

BEAMS = ("0_0_0", "0_0_1", "0_1_0", "1_0_0")


def panel():
    values = np.ones((210, 4, 4))
    values[:, :, 0] = [1, 3, 8, 20]
    return values


def test_hierarchy_hand_calculation_and_missing_share():
    values = panel()
    x = context_features(values, np.array([180]), BEAMS, "hier_h")
    names = feature_names("hier_h")[40:]
    assert x[0, names.index("cell_DLPRB_mean_now")] == 2
    assert x[0, names.index("bs_DLPRB_mean_now")] == 4
    assert x[0, names.index("cell_beam_share_now")] == 0.25
    values[180, 1, 0] = np.nan
    x = context_features(values, np.array([180]), BEAMS, "hier_h")
    assert x[0, names.index("cell_DLPRB_mean_now")] == 1
    assert np.isnan(x[0, names.index("cell_beam_share_now")])
    values[157:181, 1, 0] = 0
    values[180, 1, 0] = 3
    x = context_features(values, np.array([180]), BEAMS, "hier_h")
    np.testing.assert_allclose(x[:2, names.index("cell_active_24h")], 25 / 48)


@pytest.mark.parametrize("arm", ["hier_c0", "hier_h", "hier_a"])
def test_future_poisoning_all_groups_and_history_parity(arm):
    values = panel()
    values[180:, 0, 0] = 0
    values[170:175, 1, :] = np.nan
    origins = np.array([179, 180])
    batch = build_network_features(values, origins, 24, BEAMS, arm)
    expected = batch.reshape(2, len(BEAMS), -1)[1]
    poisoned = values.copy()
    poisoned[181:] = 999999
    single = build_network_features(poisoned, np.array([180]), 24, BEAMS, arm)
    local = build_network_features(values[13:181], np.array([167]), 24, BEAMS, arm,
                                   phase_origins=np.array([180]))
    np.testing.assert_array_equal(single, expected)
    np.testing.assert_array_equal(local, expected)
    assert len(feature_names(arm)) == single.shape[1]
    # Test-of-test: the deliberate future reader must fail this same canary.
    assert not np.array_equal(values[181], poisoned[181])


def test_activity_missing_distinct_from_zero_and_censoring():
    values = panel()
    values[:181, 0, 0] = np.nan
    values[:181, 1, 0] = 0
    values[179, 1, 0] = 3
    x = context_features(values, np.array([180]), BEAMS, "hier_a")
    names = feature_names("hier_a")[40:]
    assert np.isnan(x[0, names.index("beam_active_fraction_6h")])
    assert x[0, names.index("beam_observed_fraction_6h")] == 0
    assert x[0, names.index("hours_since_positive_168h")] == 168
    assert x[0, names.index("no_positive_168h")] == 1
    assert x[1, names.index("hours_since_positive_168h")] == 1
    assert x[1, names.index("no_positive_168h")] == 0


def test_decision_counts_missing_and_no_alerts():
    result = decision_metrics([1, 0, 1, 0, np.nan], [0.8, 0.8, 0.1, 0.1, 0.9], 0.8)
    assert [result[k] for k in ("TP", "FP", "FN", "TN")] == [1, 1, 1, 1]
    assert result["n_excluded"] == 1
    assert decision_metrics([1, 0], [0.2, 0.1], 0.5)["precision"] is None


def test_local_policy_selection_is_forbidden():
    if is_cloud_runtime():
        pytest.skip("Local boundary assertion")
    with pytest.raises(RuntimeError, match="Local model training is forbidden"):
        select_threshold([0, 1], [0.1, 0.9], 0.05)


@pytest.mark.cloud_training
def test_hosted_policy_ties_budget_and_degenerate_cases():
    # Even synthetic policy fitting stays hosted under the owner's boundary.
    threshold, counts = select_threshold([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.1], 0)
    assert threshold == 0.9 and counts["recall"] == 0.5 and counts["fpr"] == 0
    threshold, counts = select_threshold([1, 0], [0.4, 0.4], 0.05)
    assert threshold > 0.4 and counts["TP"] == counts["FP"] == 0
    with pytest.raises(ValueError, match="Both classes"):
        select_threshold([1, 1], [0.1, 0.2], 0.05)
