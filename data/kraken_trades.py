"""Reads Kraken's downloadable trade files, the source of the S3 dollar bars
(ADR-060).

There is one CSV per pair, with a header row and one trade per line, sorted by
time. The files are gigabytes in size, so they are read in pieces. They stay
outside the repo.

The ``type`` column is the taker's side: ``b`` means the buyer was the taker,
``s`` the seller.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

__all__ = ["read_trades"]

_DTYPES = {"timestamp": "float64", "price": "float64", "volume": "float64", "type": str}


def read_trades(
    path: str | Path, start: pd.Timestamp, end: pd.Timestamp, chunk_rows: int = 2_000_000
) -> Iterator[pd.DataFrame]:
    """Yield the trades with ``start <= time < end``, in file order, one frame
    per piece of ``chunk_rows`` rows that holds any.

    Each frame has the columns ``price`` and ``volume`` (float64) and
    ``taker_buy`` (bool, True where the buyer was the taker), on a UTC
    ``DatetimeIndex`` named ``time``, right to the microsecond.

    Trades with the same time can be split between two frames. Do not treat the
    end of a frame as the end of a timestamp (ADR-060's closing rule).

    This is a generator, so it raises only once it is iterated. Reading stops
    at the first piece that reaches ``end``.

    Raises
    ------
    ValueError
        If a timestamp is missing or goes back, in or out of the window; if a
        trade in the window has a price or volume that is missing, infinite,
        zero or negative, or a ``type`` other than ``b`` or ``s``; or if no
        trade is in the window.
    """
    first, stop = start.timestamp(), end.timestamp()
    previous = -np.inf
    found = False
    with pd.read_csv(
        path, usecols=list(_DTYPES), dtype=_DTYPES, chunksize=chunk_rows
    ) as pieces:
        for piece in pieces:
            # Led by the last time of the piece before, so the order is checked
            # across pieces. A missing time makes the comparison false.
            times = np.concatenate([[previous], piece["timestamp"].to_numpy()])
            if not (np.diff(times) >= 0).all():
                raise ValueError(
                    f"read_trades: {path} is not in time order, or a timestamp is "
                    f"missing."
                )
            previous = times[-1]

            kept = piece[(piece["timestamp"] >= first) & (piece["timestamp"] < stop)]
            if len(kept):
                found = True
                yield _to_frame(kept, path)
            if previous >= stop:
                break
    if not found:
        raise ValueError(f"read_trades: {path} has no trades from {start} to {end}.")


def _to_frame(kept: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Check the trades in the window and convert them to the output format."""
    price, volume = kept["price"].to_numpy(), kept["volume"].to_numpy()
    possible = (
        np.isfinite(price) & (price > 0)
        & np.isfinite(volume) & (volume > 0)
        & kept["type"].isin(["b", "s"]).to_numpy()
    )
    if not possible.all():
        raise ValueError(
            f"read_trades: {path} has {int((~possible).sum())} trade(s) with an "
            f"impossible price, volume or type, the first at "
            f"{kept['timestamp'].to_numpy()[~possible][0]:.6f} seconds."
        )
    # A float64 holds these times to about a quarter of a microsecond, so finer
    # digits would be noise.
    microseconds = np.round(kept["timestamp"].to_numpy() * 1e6).astype("int64")
    return pd.DataFrame(
        {
            "price": price,
            "volume": volume,
            "taker_buy": kept["type"].to_numpy() == "b",
        },
        index=pd.DatetimeIndex(
            microseconds * 1000, dtype="datetime64[ns, UTC]", name="time"
        ),
    )
