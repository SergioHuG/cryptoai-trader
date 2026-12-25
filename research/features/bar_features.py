"""The eight S3 features, measured on dollar bars (ADR-064).

Strategy 1 uses ``PRICE_FEATURES``; strategy 2 uses ``PRICE_FEATURES +
FLOW_FEATURES``. Each is measured at a bar's close, from that bar and earlier
ones only.

ADR-064 fixes the list, the windows and every constant below. They are not
parameters: changing any of them is a new trial (ADR-063).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.features.volatility import ewma_vol

__all__ = ["PRICE_FEATURES", "FLOW_FEATURES", "build_features"]

PRICE_FEATURES = ["ffd_price", "trend_1d", "trend_5d", "trend_20d", "vol_change"]
FLOW_FEATURES = ["flow_1d", "flow_5d", "vpin"]

_DAY = 24             # bars in a day, on average (ADR-060)
_VOL_SPAN = 10 * _DAY
_VPIN_BARS = 50
_FFD_D = 0.4
_FFD_WEIGHTS = 56     # one per day; a fixed count, not a size cutoff


def _check_bars(bars: pd.DataFrame) -> None:
    """Raise ValueError unless bars are in strict time order with possible
    values. A bad bar would otherwise leave missing features that look like
    warm-up."""
    if not (bars.index.is_monotonic_increasing and bars.index.is_unique):
        raise ValueError(
            "build_features: bar times must be strictly increasing, with no "
            "repeats."
        )
    close, dollars, buy = (
        bars[name].to_numpy(dtype=float)
        for name in ("close", "dollar_volume", "buy_dollar_volume")
    )
    # Comparisons with NaN are false, so a missing value is never possible.
    possible = (
        np.isfinite(close) & (close > 0)
        & np.isfinite(dollars) & (dollars > 0)
        & (buy >= 0) & (buy <= dollars)
    )
    if not possible.all():
        raise ValueError(
            f"build_features: {int((~possible).sum())} bar(s) have an impossible "
            f"price or volume, the first at {bars.index[~possible][0]}."
        )


def _ffd(log_price: pd.Series) -> pd.Series:
    """Fractionally differenced log price: daily steps, d = 0.4, 56 weights
    ``w[0] = 1``, ``w[k] = w[k-1] * (k - 1 - d) / k``."""
    weight = 1.0
    total = log_price
    for k in range(1, _FFD_WEIGHTS):
        weight *= (k - 1 - _FFD_D) / k
        total = total + weight * log_price.shift(_DAY * k)
    return total


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Return the eight features, one row per bar, on the same index.

    ``bars`` needs the columns ``close``, ``dollar_volume`` and
    ``buy_dollar_volume`` (dollars traded where the buyer was the taker), on an
    index of bar end times. It is not changed.

    Each row uses only its own bar and earlier ones, so later bars never change
    it. A feature is NaN until it has enough bars; all eight have a value after
    a warm-up of 1,320 bars. Nothing is filled or dropped.

    Raises
    ------
    ValueError
        If bar times are not strictly increasing, or if a bar has an impossible
        price or volume: a ``close`` or ``dollar_volume`` that is missing,
        infinite, zero or negative, or a ``buy_dollar_volume`` that is missing,
        negative or above ``dollar_volume``.
    """
    _check_bars(bars)
    close, dollars = bars["close"], bars["dollar_volume"]
    log_price = np.log(close)
    vol = ewma_vol(close, span=_VOL_SPAN)
    net = 2 * bars["buy_dollar_volume"] - dollars  # buy dollars minus sell dollars

    def trend(days: int) -> pd.Series:
        length = days * _DAY
        return (log_price - log_price.shift(length)) / (vol * np.sqrt(length))

    def flow(days: int) -> pd.Series:
        length = days * _DAY
        return net.rolling(length).sum() / dollars.rolling(length).sum()

    return pd.DataFrame(
        {
            "ffd_price": _ffd(log_price),
            "trend_1d": trend(1),
            "trend_5d": trend(5),
            "trend_20d": trend(20),
            "vol_change": ewma_vol(close, span=_DAY) / vol,
            "flow_1d": flow(1),
            "flow_5d": flow(5),
            "vpin": (net.abs() / dollars).rolling(_VPIN_BARS).mean(),
        }
    )[PRICE_FEATURES + FLOW_FEATURES]
