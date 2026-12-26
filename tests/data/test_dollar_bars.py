"""Acceptance tests for data.dollar_bars (task-19, ADR-060).

Every expected value is fixed in docs/agent/specs/task-19.md. Trades are written
(day, seconds, price, volume, side), counting days from 2026-01-01 UTC. Prices
are 1 unless given, so a trade's volume is its dollars.

The module is imported inside helpers and tests, never at the top, so a missing
module fails each test on its own instead of breaking collection.
"""
import numpy as np
import pandas as pd
import pytest

from data.kraken_trades import read_trades
from research.features.bar_features import build_features

DAY_0 = pd.Timestamp("2026-01-01", tz="UTC")
COLUMNS = [
    "bar_start_ts", "open", "high", "low", "close", "volume", "dollar_volume",
    "buy_dollar_volume", "num_ticks",
]
NOON = 12 * 3600


# -- Harness --------------------------------------------------------------------


def _build(*pieces):
    from data.dollar_bars import build_bars

    return build_bars(iter(pieces))


def _time(day, seconds):
    return DAY_0 + pd.Timedelta(days=day) + pd.Timedelta(seconds=seconds)


def _trades(rows):
    """One frame, in the format read_trades yields."""
    days, seconds, prices, volumes, sides = zip(*rows)
    index = pd.DatetimeIndex(
        [_time(day, second) for day, second in zip(days, seconds)],
        dtype="datetime64[ns, UTC]",
        name="time",
    )
    return pd.DataFrame(
        {
            "price": np.array(prices, dtype=float),
            "volume": np.array(volumes, dtype=float),
            "taker_buy": np.array(sides) == "b",
        },
        index=index,
    )


def _warm_up(days=30, dollars=2400):
    """One trade a day at noon; makes the size on day 30 exactly 100."""
    return [(day, NOON, 1, dollars, "b") for day in range(days)]


def _one_second_apart(day, dollars):
    return [(day, second, 1, amount, "b") for second, amount in enumerate(dollars)]


def _pieces(trades, rows):
    return [trades.iloc[i:i + rows] for i in range(0, len(trades), rows)]


def _random_trades(days=36, per_day=300, seed=0):
    """Random trades at whole minutes, so many share a timestamp."""
    rng = np.random.default_rng(seed)
    n = days * per_day
    minutes = np.sort(rng.integers(0, days * 24 * 60, n))
    return pd.DataFrame(
        {
            "price": np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.001, n))), 2),
            "volume": np.round(rng.uniform(0.01, 2, n), 8),
            "taker_buy": rng.random(n) < 0.5,
        },
        index=pd.DatetimeIndex(
            DAY_0 + pd.to_timedelta(minutes, unit="min"),
            dtype="datetime64[ns, UTC]",
            name="time",
        ),
    )


def _count_by_hand(trades):
    """Second method: one trade at a time, no cumulative sums, no searching."""
    daily, bars, bar = {}, [], None
    rows = zip(trades.index, trades["price"], trades["volume"], trades["taker_buy"])
    for time, price, volume, taker_buy in rows:
        if bar and bar["dollar_volume"] >= bar["size"] and time != bar["end"]:
            bars.append(bar)
            bar = None
        day = (time - DAY_0).days
        dollars = price * volume
        daily[day] = daily.get(day, 0.0) + dollars
        if bar is None:
            if day < 30:
                continue
            bar = {
                "size": sum(daily[d] for d in range(day - 30, day)) / 30 / 24,
                "bar_start_ts": time.value // 10**6,
                "open": price, "high": price, "low": price,
                "volume": 0.0, "dollar_volume": 0.0, "buy_dollar_volume": 0.0,
                "num_ticks": 0,
            }
        bar["high"] = max(bar["high"], price)
        bar["low"] = min(bar["low"], price)
        bar["close"] = price
        bar["volume"] += volume
        bar["dollar_volume"] += dollars
        bar["buy_dollar_volume"] += dollars if taker_buy else 0.0
        bar["num_ticks"] += 1
        bar["end"] = time
    index = pd.DatetimeIndex([bar["end"] for bar in bars], name="bar_end_ts")
    return pd.DataFrame(bars, index=index)[COLUMNS]


def _assert_same_bars(got, expected):
    """Times and counts exactly, sums to 1e-9 relative."""
    pd.testing.assert_index_equal(got.index, expected.index)
    for name in ("bar_start_ts", "num_ticks"):
        assert got[name].tolist() == expected[name].tolist()
    pd.testing.assert_frame_equal(got, expected, rtol=1e-9, atol=0)


# -- One bar --------------------------------------------------------------------


def test_bar_columns_worked_by_hand():
    day_30 = [
        (30, 0.5, 10, 3, "b"), (30, 1, 12, 5, "s"), (30, 2.25, 11, 2, "b"),
        (30, 3, 50, 1, "s"),
    ]
    got = _build(_trades(_warm_up() + day_30))
    start = _time(30, 0).value // 10**6 + 500
    expected = pd.DataFrame(
        [[start, 10.0, 12.0, 10.0, 11.0, 10.0, 112.0, 52.0, 3]],
        columns=COLUMNS,
        index=pd.DatetimeIndex(
            [_time(30, 2.25)], dtype="datetime64[ns, UTC]", name="bar_end_ts"
        ),
    )
    pd.testing.assert_frame_equal(got, expected, check_exact=True)
    assert got["bar_start_ts"].dtype == got["num_ticks"].dtype == "int64"


def test_bar_closes_after_all_trades_at_the_same_time():
    day_30 = [
        (30, 0, 1, 60, "b"), (30, 1, 1, 50, "b"), (30, 1, 1, 70, "b"),
        (30, 1, 1, 5, "b"), (30, 2, 1, 100, "b"), (30, 3, 1, 1, "b"),
    ]
    trades = _trades(_warm_up() + day_30)
    for rows in (1, 2, 33, len(trades)):
        bars = _build(*_pieces(trades, rows))
        assert bars["dollar_volume"].tolist() == [185, 100]
        assert bars["num_ticks"].tolist() == [4, 1]


# -- Bar size -------------------------------------------------------------------


def test_size_is_the_mean_of_the_30_days_before():
    rising = [(day, NOON, 1, 720 * (day + 1), "b") for day in range(31)]
    day_31 = _one_second_apart(31, [494, 1, 494, 0.5, 0.5, 1])
    bars = _build(_trades(rising + day_31))
    assert bars["dollar_volume"].tolist() == [22320, 495, 495]
    assert bars["num_ticks"].tolist() == [1, 2, 3]


def test_bar_open_at_midnight_keeps_its_size():
    day_30 = [(30, 0, 1, 74350, "b"), (30, 86399, 1, 50, "b")]
    day_31 = _one_second_apart(31, [49, 1, 199, 1, 1])
    bars = _build(_trades(_warm_up() + day_30 + day_31))
    assert bars["dollar_volume"].tolist() == [74350, 100, 200]
    assert bars["num_ticks"].tolist() == [1, 3, 2]


# -- Start and end --------------------------------------------------------------


def test_no_bars_in_the_first_30_days():
    bars = _build(_trades(_warm_up() + _one_second_apart(30, [100, 100, 100])))
    assert bars.index[0] == _time(30, 0)


def test_last_open_bar_is_left_out():
    bars = _build(_trades(_warm_up() + _one_second_apart(30, [100, 500])))
    assert bars["dollar_volume"].tolist() == [100]


# -- Against a second method ----------------------------------------------------


def test_matches_a_trade_by_trade_count():
    trades = _random_trades()
    expected = _count_by_hand(trades)
    assert len(expected) > 100
    for rows in (50, 1000, len(trades)):
        _assert_same_bars(_build(*_pieces(trades, rows)), expected)


def test_buy_dollars_never_exceed_the_total():
    trades = _random_trades(per_day=3000)
    sell = np.random.default_rng(1).random(len(trades)) < 0.01
    trades["taker_buy"] = ~sell
    trades.loc[sell, "volume"] = 1e-18
    bars = _build(trades)
    assert (bars["buy_dollar_volume"] <= bars["dollar_volume"]).all()


# -- Raises ---------------------------------------------------------------------


def test_day_without_trades_raises():
    for missing, date in ((3, "2026-01-04"), (30, "2026-01-31")):
        trades = _trades([row for row in _warm_up(33) if row[0] != missing])
        for rows in (1, len(trades)):
            with pytest.raises(ValueError, match=date):
                _build(*_pieces(trades, rows))


def test_no_closed_bar_raises():
    almost = _warm_up() + _one_second_apart(30, [99])
    for pieces in ([], [_trades(_warm_up())], [_trades(almost)]):
        with pytest.raises(ValueError, match="no bar"):
            _build(*pieces)


# -- Storage and neighbours -----------------------------------------------------


def test_save_and_load_round_trip(tmp_path):
    from data.dollar_bars import load_bars, save_bars

    store = tmp_path / "bars.h5"
    btc, eth = _build(_random_trades()), _build(_random_trades(seed=1))
    save_bars(btc.iloc[:5], "BTC/USD", store)
    save_bars(eth, "ETH/USD", store)
    save_bars(btc, "BTC/USD", store)
    for symbol, bars in (("BTC/USD", btc), ("ETH/USD", eth)):
        pd.testing.assert_frame_equal(load_bars(symbol, store), bars, check_exact=True)
    with pytest.raises(KeyError):
        load_bars("SOL/USD", store)


def test_trade_file_to_features(tmp_path):
    trades = _random_trades()
    path = tmp_path / "XBTUSD.csv"
    lines = ["timestamp,price,volume,type,order_type,misc,trade_id"]
    for i, trade in enumerate(trades.itertuples(), start=1):
        side = "b" if trade.taker_buy else "s"
        seconds = trade.Index.value // 10**9
        lines.append(f"{seconds},{trade.price},{trade.volume},{side},l,,{i}")
    path.write_text("\n".join(lines) + "\n")

    end = DAY_0 + pd.Timedelta(days=36)
    bars = _build(*read_trades(path, DAY_0, end, chunk_rows=1000))
    _assert_same_bars(bars, _build(trades))
    assert len(build_features(bars)) == len(bars)
