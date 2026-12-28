"""Entropy and SADF, the two features strategy 3 adds (ADR-067).

Strategy 3 is strategy 2's eight features plus these two. ADR-067 fixes both,
with every window and constant below. They are not parameters: changing any of
them is a new trial (ADR-063).

Two differences from AFML, both deliberate:

  * Entropy is the plug-in estimate on patterns of 3 bars, not Lempel-Ziv.
  * SADF looks back over at most 480 bars, not over all history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["REGIME_FEATURES", "entropy", "sadf", "build_regime_features"]

REGIME_FEATURES = ["entropy", "sadf"]

_ENTROPY_BARS = 240
_PATTERN = 3                                     # bars in a pattern
_PATTERNS = _ENTROPY_BARS - _PATTERN + 1         # overlapping patterns, 238

_SHORTEST = 120
_LONGEST = 480
_LAGS = 1                                        # lagged price changes


def entropy(close: pd.Series) -> pd.Series:
    """How varied the last 240 bars are: 0 if one pattern repeats, close to 1 if
    the bars look random.

    Each bar is 1 if it closed above the bar before it, else 0. The value is the
    plug-in entropy, in bits per bar, of the overlapping patterns of 3 bars.
    NaN for the first 240 bars.
    """
    up = (close > close.shift()).to_numpy().astype(int)
    # The pattern that ends at each bar, as a number from 0 to 7.
    codes = sum(np.roll(up, lag) << lag for lag in range(_PATTERN))
    seen = pd.DataFrame(codes[:, None] == np.arange(2**_PATTERN), dtype=float)
    share = seen.rolling(_PATTERNS).sum().to_numpy() / _PATTERNS
    bits = np.zeros_like(share)
    np.log2(share, out=bits, where=share > 0)
    value = -(share * bits).sum(axis=1) / _PATTERN
    # The oldest bar of the window needs the close before it.
    value[:_ENTROPY_BARS] = np.nan
    return pd.Series(value, index=close.index, name="entropy")


def sadf(close: pd.Series) -> pd.Series:
    """The largest ADF statistic of the log price over the windows of 120 to 480
    bars that end at each bar. A high value points to a bubble.

    Each regression has a constant and one lagged change. NaN for the first 481
    bars, where the longest window does not fit.
    """
    y = np.log(close.to_numpy())
    change = np.diff(y, prepend=np.nan)
    value = np.full(len(y), np.nan)
    for row in range(_LONGEST + _LAGS, len(y)):
        value[row] = _largest_adf(y, change, row)
    return pd.Series(value, index=close.index, name="sadf")


def _largest_adf(y: np.ndarray, change: np.ndarray, row: int) -> float:
    """The largest of the 361 ADF statistics at ``row``.

    The windows are nested, so their sums of products are running sums from the
    newest bar to the oldest. Taking ``y[row]`` off the level keeps those sums
    accurate; the constant absorbs it.
    """
    rows = np.arange(row, row - _LONGEST, -1)
    data = np.stack(
        [np.ones(_LONGEST), y[rows - 1] - y[row], change[rows - 1], change[rows]]
    )
    products = np.cumsum(data[:, None] * data[None, :], axis=2)[:, :, _SHORTEST - 1:]
    products = np.moveaxis(products, 2, 0)       # one 4 x 4 table per window
    inverse = np.linalg.inv(products[:, :3, :3])
    moment = products[:, :3, 3]
    beta = np.einsum("wij,wj->wi", inverse, moment)
    residual = products[:, 3, 3] - np.einsum("wi,wi->w", beta, moment)
    freedom = np.arange(_SHORTEST, _LONGEST + 1) - 3
    error = np.sqrt(residual / freedom * inverse[:, 1, 1])
    return float((beta[:, 1] / error).max())


def build_regime_features(close: pd.Series) -> pd.DataFrame:
    """Return both features, one row per bar, on the same index.

    ``close`` is the ``close`` column of the S3 bars, and is not changed. Each row
    uses only its own bar and earlier ones. Rows are NaN for the first 481 bars;
    nothing is filled or dropped. A full S3 history takes about 15 seconds per
    asset, or up to about 40 where numpy's linear algebra uses many threads: the
    systems are too small to gain from them.
    """
    return pd.DataFrame({"entropy": entropy(close), "sadf": sadf(close)})[
        REGIME_FEATURES
    ]
