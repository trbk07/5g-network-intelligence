"""Hand-computed synthetic diagnostic contracts; no fitting or scientific run."""

import numpy as np
import pytest

from scripts.audit_core_forecastability import beam_table, column_correlation, main, peer_means, phase_profiles


def test_pairwise_correlation_flags_and_missing():
    left = np.array([[1, 3, np.nan], [2, 3, 1], [3, 3, np.nan], [4, 3, np.nan]])
    right = np.array([[4, 1, 2], [3, 2, np.nan], [2, 3, np.nan], [1, 4, np.nan]])
    values, counts, flags = column_correlation(left, right, min_pairs=3)
    assert values[0] == -1
    assert np.isnan(values[1:]).all()
    np.testing.assert_array_equal(counts, [4, 4, 0])
    np.testing.assert_array_equal(flags, ["ok", "constant_series", "insufficient_pairs"])


def test_peer_means_exclude_self_and_keep_missing():
    target = np.array([[1, 3, 7], [np.nan, 4, 8], [2, np.nan, 9]])
    peers = peer_means(target, np.array([0, 0, 1]))
    np.testing.assert_allclose(peers[:, :2], [[3, 1], [4, np.nan], [np.nan, 2]], equal_nan=True)
    assert np.isnan(peers[:, 2]).all()


def test_beam_counts_keep_zero_distinct_from_missing():
    target = np.ones((200, 3))
    target[:, 0] = np.nan
    target[:3, 1] = [0, np.nan, 2]
    frame = beam_table(target, np.array(["0_0_0", "0_0_1", "1_0_0"]))
    assert frame.loc[0, "missing_hours"] == 200
    assert np.isnan(frame.loc[0, "zero_fraction"])
    assert frame.loc[1, "zero_hours"] == 1
    assert frame.loc[1, "zero_to_active_count"] == 0
    assert frame.loc[1, "lag168_flag"] == "constant_series"


def test_profiles_use_observed_denominator_and_relative_phases():
    target = np.array([[0, np.nan], [2, 4]])
    profiles = phase_profiles(target, np.array(["Low", "High"]))
    first = profiles[(profiles.period_hours == 24) & (profiles.load_tier == "All")].iloc[0]
    assert first.n_observed == 1 and first.n_missing == 1
    assert first.mean_usage == 0 and first.zero_fraction == 1
    second = profiles[(profiles.period_hours == 24) & (profiles.load_tier == "All")].iloc[1]
    assert second.mean_usage == 3


def test_local_scientific_entrypoint_is_forbidden():
    with pytest.raises(RuntimeError, match="local scientific execution forbidden"):
        main()
