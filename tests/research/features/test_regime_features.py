"""Acceptance tests for research.features.regime_features (task-25, ADR-067).

Every expected value comes from a second method: counting patterns in a text for
the entropy, and one plain regression per window for SADF. All prices are made
up.

The module is imported inside a helper, never at the top, so a missing module
fails each test on its own instead of breaking collection.
"""
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

# -- Harness --------------------------------------------------------------------


def _module():
    import research.features.regime_features

    return research.features.regime_features


def _close(log_price):
    index = pd.date_range(
        "2026-01-01", periods=len(log_price), freq="h", tz="UTC", name="bar_end_ts"
    )
    return pd.Series(np.exp(log_price), index=index, name="close")


def _random_log_price(n=700, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n))


def _random_close(n=700, seed=0):
    return _close(_random_log_price(n, seed))


def _entropy_by_hand(close, row):
    prices = close.tolist()
    text = "".join(
        "1" if prices[i] > prices[i - 1] else "0" for i in range(row - 239, row + 1)
    )
    counts = Counter(text[i:i + 3] for i in range(238))
    assert sum(counts.values()) == 238
    return -sum(n / 238 * math.log2(n / 238) for n in counts.values()) / 3


def _adf_by_hand(y, row, n):
    rows = np.arange(row - n + 1, row + 1)
    change = y[rows] - y[rows - 1]
    X = np.column_stack([np.ones(n), y[rows - 1], y[rows - 1] - y[rows - 2]])
    beta, *_ = np.linalg.lstsq(X, change, rcond=None)
    residual = change - X @ beta
    covariance = residual @ residual / (n - 3) * np.linalg.inv(X.T @ X)
    return beta[1] / math.sqrt(covariance[1, 1])


def _adf_statistics(close, row):
    y = np.log(close.to_numpy())
    return {n: _adf_by_hand(y, row, n) for n in range(120, 481)}


def _sadf_by_hand(close, row):
    return max(_adf_statistics(close, row).values())


# -- Entropy --------------------------------------------------------------------


def test_entropy_of_simple_patterns():
    entropy = _module().entropy
    always_up = _close(0.01 * np.arange(300))
    assert entropy(always_up).iloc[-1] == pytest.approx(0, abs=1e-12)
    # Up, unchanged, up, unchanged: an unchanged close counts as 0.
    in_turn = _close(0.01 * ((np.arange(300) + 1) // 2))
    assert entropy(in_turn).iloc[-1] == pytest.approx(1 / 3, abs=1e-12)


def test_entropy_matches_a_plain_count():
    close = _random_close()
    got = _module().entropy(close)
    for row in (240, 241, 500, 699):
        assert got.iloc[row] == pytest.approx(
            _entropy_by_hand(close, row), rel=0, abs=1e-9
        )
    assert 0.95 < got.iloc[-1] < 1


# -- SADF -----------------------------------------------------------------------


def test_sadf_matches_plain_regressions():
    close = _random_close()
    got = _module().sadf(close)
    for row in (481, 598, 699):
        assert got.iloc[row] == pytest.approx(_sadf_by_hand(close, row), rel=1e-6)
    statistics = _adf_statistics(close, 598)
    assert max(statistics, key=statistics.get) == 120


def test_sadf_rises_in_a_bubble_and_ignores_the_price_level():
    sadf = _module().sadf
    log_price = _random_log_price(seed=1)
    bubble = log_price.copy()
    bubble[-150:] += np.cumsum(0.002 * np.exp(np.arange(150) / 75))
    calm, with_bubble = sadf(_close(log_price)), sadf(_close(bubble))
    assert with_bubble.iloc[-1] > calm.iloc[-1] + 3
    np.testing.assert_allclose(sadf(_close(bubble + 7)), with_bubble, rtol=1e-6)


# -- Timing ---------------------------------------------------------------------


def test_warm_up_rows_are_missing():
    features = _module().build_regime_features(_random_close())
    first = {
        name: int(np.flatnonzero(features[name].notna())[0]) for name in features
    }
    assert first == {"entropy": 240, "sadf": 481}
    assert features.iloc[481:].notna().all(axis=None)


def test_later_bars_never_change_a_feature():
    close = _random_close()
    build = _module().build_regime_features
    pd.testing.assert_frame_equal(
        build(close.iloc[:600]), build(close).iloc[:600], rtol=1e-9, atol=0,
        check_freq=False,
    )


# -- Shape ----------------------------------------------------------------------


def test_columns_index_and_input():
    module = _module()
    close = _random_close(n=500)
    before = close.copy()
    features = module.build_regime_features(close)

    assert module.REGIME_FEATURES == ["entropy", "sadf"]
    assert list(features.columns) == module.REGIME_FEATURES
    pd.testing.assert_index_equal(features.index, close.index)
    for name in module.REGIME_FEATURES:
        alone = getattr(module, name)(close)
        assert alone.name == name
        pd.testing.assert_series_equal(features[name], alone)
    pd.testing.assert_series_equal(close, before)
