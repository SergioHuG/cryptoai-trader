"""The EMA benchmark that every S3 strategy must beat (ADR-050).

This is ADR-050's benchmark, never a strategy. It puts the live EMA 9/21 + RSI +
volume rule on S3's events, with the candidate's barriers. The rule itself lives
in ``agents/technical.py`` and is called from here, not written again.

    trades -> build_candles -> ema_side -> EmaBenchmark, given to the engine
"""
from __future__ import annotations

from decimal import Decimal
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from agents.technical import TechnicalAnalyst
from data.kraken import Candle

__all__ = ["build_candles", "ema_side", "EmaBenchmark"]

_CANDLE = pd.Timedelta(minutes=15)
_TIMEFRAME = "15m"
_WINDOW = 100     # candles the live coordinator fetches for the rule

# How trades, or candles that share a start, become one candle.
_COMBINE = {
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}


def build_candles(trades: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Build 15-minute candles from trades in time order.

    ``trades`` yields frames as :func:`data.kraken_trades.read_trades` does. Each
    candle covers 15 minutes from a quarter-hour, and a trade exactly on the
    quarter-hour belongs to the candle that starts then. The index,
    ``close_time``, is when the candle closes.

    There is one candle for every quarter-hour from the first trade to the last.
    One without trades repeats the last close, with volume 0.

    How the trades are split into frames does not matter, except that a volume
    added up in parts can differ in its last digit.
    """
    parts = []
    for frame in trades:
        price = frame["price"]
        as_candles = pd.DataFrame(
            {
                "open": price, "high": price, "low": price, "close": price,
                "volume": frame["volume"],
            }
        )
        parts.append(as_candles.groupby(frame.index.floor(_CANDLE)).agg(_COMBINE))
    candles = pd.concat(parts).groupby(level=0).agg(_COMBINE)

    starts = pd.date_range(candles.index[0], candles.index[-1], freq=_CANDLE)
    candles = candles.reindex(starts)
    candles["close"] = candles["close"].ffill()
    for name in ("open", "high", "low"):
        candles[name] = candles[name].fillna(candles["close"])
    candles["volume"] = candles["volume"].fillna(0.0)
    candles.index = pd.DatetimeIndex(
        starts + _CANDLE, dtype="datetime64[ns, UTC]", name="close_time"
    )
    return candles


def ema_side(candles: pd.DataFrame, events: pd.DatetimeIndex) -> pd.Series:
    """Return the benchmark's side at each event: 1 long, -1 short, 0 no signal
    yet.

    The live rule runs once per candle, on that candle and the 99 before it. It
    only signals on the candle where the averages cross, so its last signal
    stands until the opposite one, however old it is (ADR-050).

    Only candles that closed at or before the event are used. A full S3 run
    takes under a minute per asset.

    Raises
    ------
    ValueError
        If an event comes after the last candle's close, where an old signal
        would be left standing.
    """
    if (events > candles.index[-1]).any():
        raise ValueError(
            f"ema_side: the candles end at {candles.index[-1]}, before the last "
            f"event at {events.max()}."
        )
    history = _to_live_candles(candles)
    analyst = TechnicalAnalyst()
    side = 0
    standing = [0] * len(history)
    for i in range(_WINDOW - 1, len(history)):
        signal = analyst.analyze(history[i + 1 - _WINDOW:i + 1])
        if signal is not None:
            side = 1 if signal.direction == "long" else -1
        standing[i] = side

    # Candles closed by each event; none closed yet means no signal yet.
    closed = candles.index.searchsorted(events, side="right")
    return pd.Series(np.array([0, *standing])[closed], index=events, name="ema_side")


def _to_live_candles(candles: pd.DataFrame) -> list[Candle]:
    """Each row as the Candle the live rule reads, stamped with its start."""
    columns = [
        [Decimal(str(value)) for value in candles[name].tolist()] for name in _COMBINE
    ]
    starts = (candles.index - _CANDLE).to_pydatetime()
    return [
        Candle("S3", start, *values, _TIMEFRAME)
        for start, *values in zip(starts, *columns)
    ]


class EmaBenchmark(BaseEstimator):
    """Hands the sides from :func:`ema_side` to the backtest engine (ADR-050).

    ``X`` is ``ema_side(...).to_frame()``. Nothing is learned, so every training
    set gives the same sides. The engine blocks shorts and takes off costs
    (ADR-061).
    """

    def fit(self, X, y=None, sample_weight=None):
        """Learn nothing; return self."""
        self.fitted_ = True  # sklearn's Pipeline refuses to predict without one
        return self

    def predict(self, X):
        """Return the ``ema_side`` column of ``X``."""
        return X["ema_side"].to_numpy()
