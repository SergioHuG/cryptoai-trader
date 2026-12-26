"""Builds and stores the S3 dollar bars (ADR-060).

A bar closes when a set amount of dollars has traded. That amount follows recent
volume, so that there are 24 bars a day on average. ADR-060 fixes the rule:
any other number of bars a day is a trial.

Reads the frames that :func:`data.kraken_trades.read_trades` yields. The bars
feed the labels, weights and features in ``research/``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, NamedTuple

import numpy as np
import pandas as pd

from data.hdf5_keys import symbol_to_key

__all__ = ["build_bars", "save_bars", "load_bars"]

_BARS_PER_DAY = 24
_TRAILING_DAYS = 30

_DAY_NS = 24 * 3600 * 10**9
_FIRST_LOOK = 16     # trades first searched for a bar's end; doubled as needed

_HDF5_COMPLEVEL: int = 5
_HDF5_COMPLIB: str = "blosc"


class _Trades(NamedTuple):
    """Consecutive trades, one array per column."""

    time: np.ndarray          # epoch nanoseconds
    price: np.ndarray
    volume: np.ndarray
    dollars: np.ndarray
    buy_dollars: np.ndarray   # 0 where the seller was the taker

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> _Trades:
        price = frame["price"].to_numpy(dtype=float)
        volume = frame["volume"].to_numpy(dtype=float)
        dollars = price * volume
        return cls(
            time=frame.index.as_unit("ns").asi8,
            price=price,
            volume=volume,
            dollars=dollars,
            buy_dollars=np.where(frame["taker_buy"].to_numpy(), dollars, 0.0),
        )

    def rows(self, start: int, end: int | None = None) -> _Trades:
        return _Trades(*(column[start:end] for column in self))

    def then(self, later: _Trades) -> _Trades:
        return _Trades(*(np.concatenate(pair) for pair in zip(self, later)))


def build_bars(trades: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Build dollar bars from trades in time order, one row per bar.

    ``trades`` yields frames with ``price``, ``volume`` and ``taker_buy`` on a
    UTC index. They must start at midnight UTC, so that the first day is a full
    one. How they are split into frames does not matter.

    **Size.** A bar's size is set by the UTC day of its first trade: the dollars
    traded over the 30 days before that day, divided by 30 and by 24. A bar
    still open at midnight keeps its size.

    **Closing.** A bar takes trades until their dollars reach its size, then
    every other trade with that same timestamp. The next bar starts from zero.

    **Start and end.** The first 30 days only count towards sizes and have no
    bars. A bar closes only once a later trade has been seen, so the last bar is
    always missing, even if it reached its size.

    Raises
    ------
    ValueError
        If a whole UTC day between two trades has none, which would make the
        sizes after it too small, or if no bar closed.
    """
    first_day = 0
    daily: list[float] = []     # dollars traded, per day since the first
    held: _Trades | None = None  # trades of the bar that is still open
    bars: list[tuple] = []

    for frame in trades:
        new = _Trades.from_frame(frame)
        if held is None:
            held = new.rows(0, 0)
            first_day = int(new.time[0] // _DAY_NS)
            daily = [0.0]
        days = new.time // _DAY_NS - first_day
        _add_days(daily, days, new.dollars, first_day)

        held = held.then(new.rows(int(np.searchsorted(days, _TRAILING_DAYS))))
        start = 0
        while start < len(held.time):
            day = int(held.time[start] // _DAY_NS) - first_day
            size = sum(daily[day - _TRAILING_DAYS:day]) / _TRAILING_DAYS / _BARS_PER_DAY
            end = _bar_end(held, start, size)
            if end == len(held.time):
                break  # no later trade yet, so the bar is still open
            bars.append(_bar(held.rows(start, end)))
            start = end
        held = held.rows(start)

    if not bars:
        raise ValueError(
            f"build_bars: no bar closed -- the first {_TRAILING_DAYS} days have "
            f"none, and a bar needs a later trade to close."
        )
    ends, *columns = zip(*bars)
    names = (
        "bar_start_ts", "open", "high", "low", "close", "volume", "dollar_volume",
        "buy_dollar_volume", "num_ticks",
    )
    return pd.DataFrame(
        dict(zip(names, columns)),
        index=pd.DatetimeIndex(ends, dtype="datetime64[ns, UTC]", name="bar_end_ts"),
    )


def _add_days(
    daily: list[float], days: np.ndarray, dollars: np.ndarray, first_day: int
) -> None:
    """Add a frame's dollars to the daily totals, in place.

    Each day is summed in trade order, carrying on from the total so far, so the
    result has the same last digit however the trades were split."""
    last = len(daily) - 1
    before = np.concatenate([[last], days[:-1]])
    skipped = np.flatnonzero(days - before > 1)
    if len(skipped):
        empty = first_day + int(before[skipped[0]]) + 1
        raise ValueError(
            f"build_bars: there are no trades on "
            f"{pd.Timestamp(empty * _DAY_NS, tz='UTC').date()}, so the bar sizes "
            f"after it would be too small."
        )
    daily[last:] = np.bincount(
        np.concatenate([[0], days - last]),
        weights=np.concatenate([[daily[last]], dollars]),
    ).tolist()


def _bar_end(held: _Trades, start: int, size: float) -> int:
    """Row after the last trade of the bar that starts at ``start``, or the
    number of rows if no trade after the bar has been seen."""
    look = _FIRST_LOOK
    while True:
        total = np.cumsum(held.dollars[start:start + look])
        if total[-1] >= size or start + look >= len(held.time):
            break
        look *= 2
    reached = start + int(np.searchsorted(total, size))  # first total >= size
    if reached == len(held.time):
        return reached
    return int(np.searchsorted(held.time, held.time[reached], side="right"))


def _bar(trades: _Trades) -> tuple:
    """End time, then the columns in order.

    Both dollar sums have the same number of terms, and no buy term is larger
    than its total, so rounding cannot make the buy sum exceed the total."""
    return (
        int(trades.time[-1]),
        int(trades.time[0] // 10**6),
        float(trades.price[0]),
        float(trades.price.max()),
        float(trades.price.min()),
        float(trades.price[-1]),
        float(trades.volume.sum()),
        float(trades.dollars.sum()),
        float(trades.buy_dollars.sum()),
        len(trades.time),
    )


def _bars_key(symbol: str) -> str:
    """Store key, which names the bar rule: '/BTC_USD/daily_24_trailing_30d/bars'."""
    rule = f"daily_{_BARS_PER_DAY}_trailing_{_TRAILING_DAYS}d"
    return f"/{symbol_to_key(symbol)}/{rule}/bars"


def save_bars(bars: pd.DataFrame, symbol: str, store_path: Path) -> None:
    """Save a symbol's bars, replacing any saved before. Other symbols in the
    store are left alone."""
    with pd.HDFStore(
        store_path, mode="a", complevel=_HDF5_COMPLEVEL, complib=_HDF5_COMPLIB
    ) as store:
        store.put(_bars_key(symbol), bars, format="table")


def load_bars(symbol: str, store_path: Path) -> pd.DataFrame:
    """Return a symbol's bars exactly as saved. A missing file raises pandas'
    ``FileNotFoundError``, a missing symbol its ``KeyError``."""
    return pd.read_hdf(store_path, key=_bars_key(symbol))
