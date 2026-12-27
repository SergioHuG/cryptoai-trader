"""Acceptance tests for research.ema_benchmark (task-22, ADR-050).

Every expected value is fixed in docs/agent/specs/task-22.md. Times count from
2026-01-01 UTC, and candle i, counted from 0, closes at (i + 1) * 15 minutes.

The module is imported inside helpers, never at the top, so a missing module
fails each test on its own instead of breaking collection.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agents.coordinator import CANDLES_TO_FETCH
from agents.technical import TechnicalAnalyst
from backtest.config import BacktestConfig
from backtest.engine import run_cpcv
from data.kraken import DEFAULT_TIMEFRAME, Candle

T0 = pd.Timestamp("2026-01-01", tz="UTC")
QUARTER = pd.Timedelta(minutes=15)
MICROSECOND = pd.Timedelta(1, unit="us")


# -- Harness --------------------------------------------------------------------


def _module():
    import research.ema_benchmark

    return research.ema_benchmark


def _utc(times, name=None):
    return pd.DatetimeIndex(times, dtype="datetime64[ns, UTC]", name=name)


def _candles(close, volume=None):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.ones(len(close)) if volume is None else volume,
        },
        index=_utc([T0 + (i + 1) * QUARTER for i in range(len(close))], "close_time"),
    )


def _random_candles(n):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return _candles(close, rng.exponential(1, n))


def _script(monkeypatch, signals):
    """Replace the live rule: a signal where the last close is a key of
    ``signals``. Returns the list of windows it was given."""
    windows = []

    def analyze(self, candles):
        windows.append(candles)
        direction = signals.get(int(candles[-1].close))
        return direction and SimpleNamespace(direction=direction)

    monkeypatch.setattr(TechnicalAnalyst, "analyze", analyze)
    return windows


def _float_rule(candles):
    """Second version of the rule: floats, pandas and the whole history."""
    close, volume = candles["close"], candles["volume"]
    fast = close.ewm(span=9, adjust=False).mean()
    slow = close.ewm(span=21, adjust=False).mean()
    move = close.diff()
    gain = move.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-move).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    busy = volume > volume.rolling(20).mean()

    crossed_up = (fast.shift() < slow.shift()) & (fast > slow)
    crossed_down = (fast.shift() > slow.shift()) & (fast < slow)
    signal = pd.Series(np.nan, index=candles.index)
    signal[crossed_up & (rsi < 70) & busy] = 1
    signal[crossed_down & (rsi > 30) & busy] = -1
    signal.iloc[:99] = np.nan
    return signal.ffill().fillna(0).astype(int)


# -- Candles --------------------------------------------------------------------


def test_candles_worked_by_hand():
    seconds = [0, 5, 9, 899.9, 900, 901, 2700, 2701]
    trades = pd.DataFrame(
        {
            "price": [10.0, 12, 8, 9, 14, 13, 8, 7],
            "volume": [1.0, 2, 3, 4, 5, 6, 7, 8],
            "taker_buy": True,
        },
        index=_utc([T0 + pd.Timedelta(seconds=s) for s in seconds], "time"),
    )
    expected = pd.DataFrame(
        [
            [10.0, 12, 8, 9, 10],
            [14.0, 14, 13, 13, 11],
            [13.0, 13, 13, 13, 0],
            [8.0, 8, 7, 7, 15],
        ],
        columns=["open", "high", "low", "close", "volume"],
        index=_utc([T0 + i * QUARTER for i in (1, 2, 3, 4)], "close_time"),
        dtype=float,
    )
    for rows in (1, 3, 8):
        pieces = (trades.iloc[i:i + rows] for i in range(0, 8, rows))
        got = _module().build_candles(pieces)
        pd.testing.assert_frame_equal(got, expected, check_exact=True, check_freq=False)


# -- The rule and its standing side ---------------------------------------------


def test_rule_sees_the_last_100_closed_candles(monkeypatch):
    assert CANDLES_TO_FETCH == 100
    assert DEFAULT_TIMEFRAME == "15m"

    windows = _script(monkeypatch, {})
    candles = _candles(range(1000, 1103), np.arange(103) + 0.1)
    _module().ema_side(candles, candles.index)

    assert [len(window) for window in windows] == [100] * 4
    closes = [[int(candle.close) for candle in window] for window in windows]
    assert closes == [list(range(end - 99, end + 1)) for end in range(1099, 1103)]

    last = windows[-1][-1]
    assert isinstance(last, Candle)
    prices = (last.open, last.high, last.low, last.close, last.volume)
    assert [str(value) for value in prices] == [
        "1102.0", "1103.0", "1101.0", "1102.0", "102.1"
    ]
    assert last.timestamp == T0 + 102 * QUARTER
    assert last.timeframe == "15m"


def test_last_signal_stands_until_the_opposite_one(monkeypatch):
    signals = {1100: "long", 1103: "long", 1110: "short", 1120: "long"}
    _script(monkeypatch, signals)
    candles = _candles(range(1000, 1130))
    sides = _module().ema_side(candles, candles.index)
    assert sides.tolist() == [0] * 100 + [1] * 10 + [-1] * 10 + [1] * 10
    assert sides.name == "ema_side"
    assert np.issubdtype(sides.dtype, np.integer)
    pd.testing.assert_index_equal(sides.index, candles.index)


# -- Timing ---------------------------------------------------------------------


def test_event_uses_only_candles_closed_by_then(monkeypatch):
    _script(monkeypatch, {1100: "long", 1101: "short"})
    candles = _candles(range(1000, 1105))
    long_close, short_close = candles.index[100], candles.index[101]
    events = _utc([
        T0,
        long_close - MICROSECOND,
        long_close,
        long_close + pd.Timedelta(seconds=1),
        short_close - MICROSECOND,
        short_close,
    ])
    assert _module().ema_side(candles, events).tolist() == [0, 0, 1, 1, 1, -1]


def test_later_candles_never_change_a_side():
    candles = _random_candles(400)
    first = candles.iloc[:300]
    full = _module().ema_side(candles, candles.index)
    pd.testing.assert_series_equal(
        _module().ema_side(first, first.index), full.iloc[:300]
    )


def test_matches_the_live_rule_written_a_second_way():
    candles = _random_candles(1500)
    sides = _module().ema_side(candles, candles.index)
    assert sides.tolist() == _float_rule(candles).tolist()
    assert (sides == 1).sum() > 300
    assert (sides == -1).sum() > 300


def test_event_after_the_last_candle_raises(monkeypatch):
    _script(monkeypatch, {})
    candles = _candles(range(1000, 1100))
    last = candles.index[-1:]
    assert _module().ema_side(candles, last).tolist() == [0]
    with pytest.raises(ValueError, match="candles end"):
        _module().ema_side(candles, last + pd.Timedelta(seconds=1))


# -- Through the engine ---------------------------------------------------------


def test_benchmark_runs_through_the_engine():
    events = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    side = pd.Series([1, 0, -1] * 20, index=events, name="ema_side")
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.05, 60), index=events)
    config = BacktestConfig(
        n_groups=6,
        n_test_groups=2,
        n_wf_splits=2,
        embargo_pct=0.0,
        n_sims=1,
        seed=0,
        burn_in=0,
        pbo_partitions=2,
        psr_benchmark=0.0,
        gate_threshold=0.95,
        pbo_threshold=0.5,
        round_trip_cost=0.013,
        allow_short=False,
    )
    result = run_cpcv(
        _module().EmaBenchmark(),
        side.to_frame(),
        side,
        returns,
        pd.Series(events, index=events),
        config,
        sample_weight=pd.Series(1.0, index=events),
        register_trial=False,
    )
    assert result.paths.shape == (60, 5)
    expected = np.where(side == 1, returns - 0.013, 0.0)
    for path in result.paths.columns:
        np.testing.assert_allclose(result.paths[path], expected, rtol=0, atol=1e-12)
