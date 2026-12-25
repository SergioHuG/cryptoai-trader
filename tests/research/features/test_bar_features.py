"""Acceptance tests for research.features.bar_features (task-20, ADR-064).

Every expected number is worked out by hand or by a second method, never by
calling the new code.

The module is imported inside helpers and tests, never at the top, so a missing
module fails each test on its own instead of breaking collection.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.special import binom

from research.features.volatility import ewma_vol

DAY = 24
WEIGHTS = [(-1) ** k * binom(0.4, k) for k in range(56)]  # second method

FIRST_ROW = {
    "ffd_price": 1320,
    "trend_1d": 240,
    "trend_5d": 240,
    "trend_20d": 480,
    "vol_change": 240,
    "flow_1d": 23,
    "flow_5d": 119,
    "vpin": 49,
}


# -- Harness --------------------------------------------------------------------


def _build(bars):
    from research.features.bar_features import build_features

    return build_features(bars)


def _bars(close, dollars=1.0, buy=0.5):
    index = pd.date_range(
        "2026-01-01", periods=len(close), freq="h", tz="UTC", name="bar_end_ts"
    )
    return pd.DataFrame(
        {"close": close, "dollar_volume": dollars, "buy_dollar_volume": buy},
        index=index,
    )


def _random_bars(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    dollars = rng.uniform(1, 3, n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    buy = dollars * rng.uniform(0, 1, n)
    return _bars(close, dollars, buy)


# -- Shape ----------------------------------------------------------------------


def test_columns_are_the_eight_features_in_order():
    from research.features.bar_features import FLOW_FEATURES, PRICE_FEATURES

    assert PRICE_FEATURES == [
        "ffd_price", "trend_1d", "trend_5d", "trend_20d", "vol_change"
    ]
    assert FLOW_FEATURES == ["flow_1d", "flow_5d", "vpin"]

    bars = _random_bars()
    before = bars.copy()
    features = _build(bars)
    assert list(features.columns) == PRICE_FEATURES + FLOW_FEATURES
    pd.testing.assert_index_equal(features.index, bars.index)
    pd.testing.assert_frame_equal(bars, before)


# -- Fractional differencing ----------------------------------------------------


def test_ffd_weights_and_daily_steps():
    log_price = np.zeros(1500)
    log_price[100] = 1
    got = _build(_bars(np.exp(log_price)))["ffd_price"].to_numpy()

    expected = np.zeros(1500)
    for k in range(56):
        expected[100 + DAY * k] = WEIGHTS[k]
    np.testing.assert_allclose(got[1320:], expected[1320:], rtol=0, atol=1e-12)
    assert got[1420] == pytest.approx(-0.000988, abs=1e-6)


def test_ffd_of_a_steady_rise():
    close = np.exp(3 + 0.001 * np.arange(1400))
    expected = sum(WEIGHTS[k] * (3 + 0.001 * (1350 - DAY * k)) for k in range(56))
    got = _build(_bars(close))["ffd_price"].iloc[1350]
    assert got == pytest.approx(expected, rel=0, abs=1e-9)


# -- Trend and volatility -------------------------------------------------------


def test_trends_are_returns_over_expected_volatility():
    bars = _random_bars()
    features = _build(bars)
    close = bars["close"]
    vol = ewma_vol(close, span=240)
    for row in (600, 1499):
        for name, length in (("trend_1d", 24), ("trend_5d", 120), ("trend_20d", 480)):
            move = np.log(close.iloc[row] / close.iloc[row - length])
            expected = move / (vol.iloc[row] * np.sqrt(length))
            assert features[name].iloc[row] == pytest.approx(expected, rel=0, abs=1e-9)


def test_vol_change_is_short_over_long_volatility():
    bars = _random_bars()
    got = _build(bars)["vol_change"]
    expected = ewma_vol(bars["close"], span=24) / ewma_vol(bars["close"], span=240)
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())


# -- Order flow -----------------------------------------------------------------


def test_flow_weighs_bars_by_dollars_and_vpin_does_not():
    dollars = np.tile([1.0, 3.0], 100)
    buy = np.tile([1.0, 1.5], 100)  # all bought, then half bought
    last = _build(_bars(np.full(200, 100.0), dollars, buy)).iloc[-20:]
    np.testing.assert_allclose(last["flow_1d"], 0.25, rtol=0, atol=1e-12)
    np.testing.assert_allclose(last["flow_5d"], 0.25, rtol=0, atol=1e-12)
    np.testing.assert_allclose(last["vpin"], 0.5, rtol=0, atol=1e-12)


def test_flow_is_negative_when_sellers_lead():
    buy = np.r_[np.full(190, 0.75), np.zeros(10)]
    last = _build(_bars(np.full(200, 100.0), 1.0, buy)).iloc[-1]
    assert last["flow_1d"] == pytest.approx(-0.125, abs=1e-12)
    assert last["flow_5d"] == pytest.approx(0.375, abs=1e-12)
    assert last["vpin"] == pytest.approx(0.6, abs=1e-12)


# -- Timing ---------------------------------------------------------------------


def test_warm_up_rows_are_missing():
    features = _build(_random_bars())
    first = {
        name: int(np.flatnonzero(features[name].notna())[0]) for name in FIRST_ROW
    }
    assert first == FIRST_ROW
    assert features.iloc[1320:].notna().all(axis=None)


def test_later_bars_never_change_a_feature():
    bars = _random_bars()
    full = _build(bars).iloc[:1400]

    pd.testing.assert_frame_equal(
        _build(bars.iloc[:1400]), full, check_exact=True, check_freq=False
    )
    changed = bars.copy()
    changed.iloc[1400:] *= 7
    pd.testing.assert_frame_equal(
        _build(changed).iloc[:1400], full, check_exact=True, check_freq=False
    )


# -- Raises ---------------------------------------------------------------------


def test_bars_out_of_order_raise():
    bars = _random_bars(300)
    repeated = bars.set_axis(bars.index[[*range(299), 298]])
    for bad in (bars.iloc[::-1], repeated):
        with pytest.raises(ValueError, match="increasing"):
            _build(bad)


def test_impossible_bar_values_raise():
    bars = _bars(np.full(300, 100.0), 3.0, 1.5)
    _build(bars)

    cases = [
        {"close": np.nan},
        {"close": np.inf},
        {"close": 0.0},
        {"dollar_volume": np.nan},
        {"dollar_volume": np.inf},
        {"dollar_volume": 0.0},
        {"buy_dollar_volume": np.nan},
        {"buy_dollar_volume": -0.1},
        {"buy_dollar_volume": 3.1},
        {"dollar_volume": 0.0, "buy_dollar_volume": 0.0},
    ]
    for case in cases:
        bad = bars.copy()
        for column, value in case.items():
            bad.loc[bad.index[7], column] = value
        with pytest.raises(ValueError, match="impossible"):
            _build(bad)
