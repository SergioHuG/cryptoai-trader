"""Acceptance tests for data.kraken_trades (task-18, ADR-060).

Every expected value is fixed in docs/agent/specs/task-18.md. The tests write
their own small files; none needs a real Kraken file.

read_trades is imported inside a helper, never at the top, so a missing module
fails each test on its own instead of breaking collection.
"""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

START = pd.Timestamp("2026-01-01", tz="UTC")
END = pd.Timestamp("2026-01-02", tz="UTC")
T0 = 1767225600  # START, in seconds
DAY = 86400
MICROSECOND = Decimal("0.000001")

HEADER = "timestamp,price,volume,type,order_type,misc,trade_id"


# -- Harness --------------------------------------------------------------------


def _file(tmp_path, rows, header=HEADER):
    path = tmp_path / "XBTUSD.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def _row(seconds, price="100.5", volume="0.25", side="b"):
    return f"{seconds},{price},{volume},{side},l,,1"


def _read(path, start=START, end=END, **kwargs):
    from data.kraken_trades import read_trades

    return list(read_trades(path, start, end, **kwargs))


def _offsets(frame):
    """Whole seconds after T0 of each trade in a frame."""
    return [int(offset.total_seconds()) for offset in frame.index - START]


# -- What it returns ------------------------------------------------------------


def test_returns_time_price_volume_and_taker_side(tmp_path):
    path = _file(
        tmp_path,
        [_row(f"{T0}.5"), _row(T0 + 60, price="99.0", volume="2", side="s")],
    )
    (got,) = _read(path)
    expected = pd.DataFrame(
        {
            "price": [100.5, 99.0],
            "volume": [0.25, 2.0],
            "taker_buy": [True, False],
        },
        index=pd.DatetimeIndex(
            ["2026-01-01 00:00:00.5", "2026-01-01 00:01:00"],
            dtype="datetime64[ns, UTC]",
            name="time",
        ),
    )
    pd.testing.assert_frame_equal(got, expected, check_exact=True)


def test_columns_are_found_by_name(tmp_path):
    path = _file(
        tmp_path,
        [f"s,1,{T0},new,l,2.5,,101.5"],
        header="type,trade_id,timestamp,extra,order_type,volume,misc,price",
    )
    (got,) = _read(path)
    assert got.index[0] == START
    assert got["price"].tolist() == [101.5]
    assert got["volume"].tolist() == [2.5]
    assert got["taker_buy"].tolist() == [False]

    renamed = _file(tmp_path, [_row(T0)], header=HEADER.replace("type", "side", 1))
    with pytest.raises(ValueError, match="(?i)usecols"):
        _read(renamed)
    no_header = _file(tmp_path, [_row(T0 + 1)], header=_row(T0))
    with pytest.raises(ValueError, match="(?i)usecols"):
        _read(no_header)


def test_window_includes_start_and_excludes_end(tmp_path):
    times = [T0 - MICROSECOND, T0, T0 + DAY - MICROSECOND, T0 + DAY]
    (got,) = _read(_file(tmp_path, [_row(time) for time in times]))
    assert list(got.index) == [START, END - pd.Timedelta(1, unit="us")]


def test_chunk_size_does_not_change_the_trades(tmp_path):
    offsets = [-9, -8, -7, 0, 5, 5, 5, 9]
    # A price per row shows that no trade is lost, repeated or moved.
    path = _file(
        tmp_path,
        [_row(T0 + offset, price=str(100 + i)) for i, offset in enumerate(offsets)],
    )
    whole = _read(path)
    single = _read(path, chunk_rows=1)
    threes = _read(path, chunk_rows=3)

    assert [_offsets(frame) for frame in whole] == [[0, 5, 5, 5, 9]]
    assert [len(frame) for frame in single] == [1, 1, 1, 1, 1]
    assert [len(frame) for frame in threes] == [3, 2]
    for frames in (single, threes):
        pd.testing.assert_frame_equal(pd.concat(frames), whole[0], check_exact=True)


def test_times_are_right_to_the_microsecond(tmp_path):
    rng = np.random.default_rng(0)
    ticks = np.sort(rng.integers(0, DAY * 10**7, 5000)).tolist()  # 0.1 microseconds
    text = [f"{T0 + tick // 10**7}.{tick % 10**7:07d}" for tick in ticks]
    (got,) = _read(_file(tmp_path, [_row(time) for time in text]))

    nanoseconds = got.index.asi8.tolist()
    errors = [
        abs(Decimal(ns) / 1000 - Decimal(time) * 10**6)
        for ns, time in zip(nanoseconds, text, strict=True)
    ]
    # Strictly below: rounding down instead misses by 0.9 or more.
    assert max(errors) < Decimal("0.9")
    assert all(ns % 1000 == 0 for ns in nanoseconds)
    assert got.index.is_monotonic_increasing


# -- What it reads and checks ---------------------------------------------------


def test_stops_reading_after_the_window(tmp_path):
    path = _file(tmp_path, [_row(T0), _row(T0 + DAY), _row(T0 - 5)])
    (got,) = _read(path, chunk_rows=2)
    assert _offsets(got) == [0]


def test_only_trades_in_the_window_are_checked(tmp_path):
    path = _file(
        tmp_path, [_row(T0 - 1, price="0"), _row(T0), _row(T0 + DAY, side="x")]
    )
    (got,) = _read(path)
    assert _offsets(got) == [0]


# -- Raises ---------------------------------------------------------------------


def test_time_going_back_or_missing_raises(tmp_path):
    for offsets in ([1, 0], [0, 5, 4], [None, 0], [0, None, 1]):
        path = _file(
            tmp_path,
            [_row("" if offset is None else T0 + offset) for offset in offsets],
        )
        for chunk_rows in (1, 2, 10):
            with pytest.raises(ValueError, match="time order"):
                _read(path, chunk_rows=chunk_rows)


def test_impossible_trades_raise(tmp_path):
    numbers = ("0", "-1", "", "inf")
    cases = [{name: bad} for name in ("price", "volume") for bad in numbers]
    cases += [{"side": "B"}, {"side": ""}]
    for case in cases:
        path = _file(tmp_path, [_row(T0), _row(T0 + 1, **case)])
        with pytest.raises(ValueError, match="impossible"):
            _read(path)


def test_no_trades_in_the_window_raises(tmp_path):
    outside = [T0 - 1, T0 + DAY, T0 * 10**3, T0 * 10**9]
    for rows in ([], *([_row(time)] for time in outside)):
        with pytest.raises(ValueError, match="no trades"):
            _read(_file(tmp_path, rows))
