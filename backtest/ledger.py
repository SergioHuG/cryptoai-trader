"""backtest.ledger -- pure trial-record model and reductions (Phase 2,
Task 5).

A trial is one real-data backtest (WF or CPCV) of a distinct strategy
under a distinct :class:`~backtest.config.BacktestConfig` -- synthetic
runs never log here (Q11). This module owns the record shape and the pure statistical
reductions over a list of records (``n_trials``, ``sr_variance``,
``assemble_matrix``); ``storage.py`` owns the HDF5 append/load
mechanics. Nothing here touches disk.

Dedup is by ``(asset, strategy_id, config_hash)`` (ADR-037/038 as amended
by ADR-054 and ADR-058): benchmark records (``is_benchmark``, ADR-050) are
skipped, and of the records sharing one identity a single survivor is kept
-- CPCV outranks walk-forward whatever the dates (ADR-039), then the most recent
(``created_at``) wins. The rest are dropped before any reduction runs --
``N`` counts distinct (asset, strategy, config) identities, never raw
record count.

``N`` and ``V`` cover every asset in the ledger. The PBO matrix covers one
asset, with returns summed by UTC day, so trials on it need common dates
rather than common events (ADR-058).

PBO compares a candidate only with trials that cover at least
``MIN_PBO_COVERAGE`` of its days (:func:`comparable_trials`, ADR-059), so one
short trial cannot shrink the window for its whole asset. ``N`` and ``V``
still count the trials left out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "TrialRecord",
    "MIN_PBO_COVERAGE",
    "n_trials",
    "sr_variance",
    "comparable_trials",
    "assemble_matrix",
]

MIN_PBO_COVERAGE = 0.75     # share of the candidate's days a trial must cover (ADR-059)

_VALID_MODES = frozenset({"wf", "cpcv"})


@dataclass(frozen=True)
class TrialRecord:
    """One real-data backtest trial of a distinct config.

    Attributes:
        trial_id:    Unique identifier for this trial run (non-empty str).
        config_hash: The :class:`BacktestConfig` recipe hash this trial
                     ran -- part of the dedup key, with ``asset`` and
                     ``strategy_id`` (ADR-058).
        created_at:  Timestamp the trial was recorded (coerced to
                     ``pd.Timestamp``); breaks ties on dedup within a mode
                     (latest wins).
        mode:        ``"wf"`` or ``"cpcv"`` -- synthetic runs never
                     produce a ``TrialRecord`` at all.
        sharpe:      The trial's recorded Sharpe (WF: single-path Sharpe;
                     CPCV: median-path Sharpe per the gate composition
                     lock) -- must be finite.
        n_bets:      Number of bets in ``returns`` (>= 1); must equal
                     ``len(returns)``.
        returns:     OOS bet-return series indexed by event ``t0`` (WF:
                     the single path; CPCV: per-event mean across the phi
                     paths). Non-empty.
        strategy_id: Which strategy ran (``""`` = unnamed) -- part of
                     the dedup key, so strategies sharing a config count
                     separately.
        is_benchmark: ``True`` for an ADR-050 benchmark run, which is never
                     a candidate trial and is skipped by every reduction.
        asset:       Traded symbol, spelled as in the data layer
                     (``"BTC/USD"``; ``""`` = unnamed) -- part of the dedup
                     key, so one strategy on two assets is two trials
                     (ADR-058).
    """

    trial_id: str
    config_hash: str
    created_at: pd.Timestamp
    mode: str
    sharpe: float
    n_bets: int
    returns: pd.Series
    strategy_id: str = ""        # "" = unnamed
    is_benchmark: bool = False   # True = ADR-050 benchmark run, never a candidate trial
    asset: str = ""              # traded symbol, e.g. "BTC/USD"; "" = unnamed

    def __post_init__(self) -> None:
        if not self.trial_id:
            raise ValueError("TrialRecord.trial_id must be non-empty.")
        if not self.config_hash:
            raise ValueError("TrialRecord.config_hash must be non-empty.")
        # str(...) first: pytables round-trips string attrs as numpy.str_,
        # which pd.Timestamp's constructor rejects even though it behaves
        # like a plain str -- normalizing through str() handles that plus
        # datetime/Timestamp/ISO-string inputs uniformly.
        object.__setattr__(self, "created_at", pd.Timestamp(str(self.created_at)))
        if self.mode not in _VALID_MODES:
            raise ValueError(
                f"TrialRecord.mode must be one of {sorted(_VALID_MODES)!r}, "
                f"got {self.mode!r}."
            )
        if not np.isfinite(self.sharpe):
            raise ValueError(
                f"TrialRecord.sharpe must be finite, got {self.sharpe!r}."
            )
        if self.n_bets < 1:
            raise ValueError(
                f"TrialRecord.n_bets must be >= 1, got {self.n_bets!r}."
            )
        if len(self.returns) == 0:
            raise ValueError("TrialRecord.returns must be non-empty.")
        if len(self.returns) != self.n_bets:
            raise ValueError(
                f"TrialRecord: len(returns)={len(self.returns)!r} must "
                f"equal n_bets={self.n_bets!r}."
            )


def _rank(record) -> tuple:
    """Order records that share an identity: CPCV before walk-forward, then latest."""
    return (record.mode == "cpcv", record.created_at)


def _dedup_trials(records: list) -> list:
    """Skip benchmark records, then keep one record per
    ``(asset, strategy_id, config_hash)`` (ADR-058): the highest
    :func:`_rank` (CPCV before walk-forward, then latest ``created_at``; on an exact tie the
    first seen stays). The result is empty when every record is a
    benchmark. Survivors are sorted by that key, not by the order the store
    returns them in, which follows the random ``trial_id``: PBO breaks ties by
    column order, so the order must be fixed (ADR-059).

    Raises
    ------
    ValueError
        If ``records`` is empty.
    """
    if not records:
        raise ValueError("ledger: records must be non-empty.")
    by_identity: dict = {}
    for record in records:
        if record.is_benchmark:
            continue
        key = (record.asset, record.strategy_id, record.config_hash)
        existing = by_identity.get(key)
        if existing is None or _rank(record) > _rank(existing):
            by_identity[key] = record
    return [by_identity[key] for key in sorted(by_identity)]


def n_trials(records: list) -> int:
    """Distinct trial count (``N``) -- records are deduped by
    ``(asset, strategy_id, config_hash)``, benchmarks skipped, before
    counting, so every asset counts (ADR-058).
    ``0`` for a benchmark-only ledger.

    Raises
    ------
    ValueError
        If ``records`` is empty.
    """
    return len(_dedup_trials(records))


def sr_variance(records: list) -> float:
    """Sample variance (``ddof=1``) of trial Sharpes across distinct
    trials (``V``) -- the DSR multiple-testing correction's variance
    term, fed into :func:`backtest.metrics.expected_max_sharpe`.

    Raises
    ------
    ValueError
        If ``records`` is empty, or fewer than 2 distinct trials remain
        after dedup (a sample variance needs at least 2 points).
    """
    deduped = _dedup_trials(records)
    if len(deduped) < 2:
        raise ValueError(
            f"sr_variance: need >= 2 distinct trial configs, got "
            f"{len(deduped)!r}."
        )
    sharpes = np.array([r.sharpe for r in deduped], dtype=float)
    return float(np.var(sharpes, ddof=1))


def _utc_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The UTC day of each timestamp, as timezone-naive midnights. A naive
    index is read as UTC."""
    return pd.to_datetime(index, utc=True).tz_convert(None).normalize()


def _daily_returns(returns: pd.Series) -> pd.Series:
    """Sum ``returns`` by the UTC day of the event start (ADR-058, ADR-059)."""
    return returns.groupby(_utc_days(returns.index)).sum()


def _day_range(record: TrialRecord) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The UTC days of a record's first and last event start."""
    days = _utc_days(record.returns.index)
    return days.min(), days.max()


def comparable_trials(records: list, candidate: TrialRecord) -> list:
    """The trials PBO may compare with ``candidate``, itself included
    (ADR-059).

    Takes the records on the candidate's asset, dedups them (benchmarks
    skipped), and keeps those whose days cover at least ``MIN_PBO_COVERAGE``
    of the candidate's days; exactly that share is enough. The result is in
    dedup order, sorted by key.

    A record's days run from the UTC day of its first event start to the UTC
    day of its last, both included, so days without bets count. Shared days
    are the overlap of two such ranges.

    The candidate represents itself: it takes the place of whichever record
    survived dedup for its own strategy and config, even if a later run had
    replaced it.

    Parameters
    ----------
    records:
        The full ledger, any assets.
    candidate:
        The record being gated; one of ``records``.
    """
    first, last = _day_range(candidate)
    needed = MIN_PBO_COVERAGE * ((last - first).days + 1)
    trials = []
    for record in _dedup_trials([r for r in records if r.asset == candidate.asset]):
        if (record.strategy_id, record.config_hash) == (
            candidate.strategy_id, candidate.config_hash
        ):
            record = candidate
        start, end = _day_range(record)
        # Zero or negative for disjoint ranges, which is always below needed.
        shared = (min(last, end) - max(first, start)).days + 1
        if shared >= needed:
            trials.append(record)
    return trials


def assemble_matrix(records: list, min_overlap: int) -> pd.DataFrame:
    """Assemble the ``(T, N)`` PBO trial matrix for one asset: one column per
    distinct trial (deduped by ``(asset, strategy_id, config_hash)``,
    benchmarks skipped), one row per UTC day (ADR-058).

    Each trial's returns are summed by the UTC day of the event start. Rows
    run daily from the latest first day to the earliest last day among the
    trials, both included; a day without bets holds ``0.0``.

    Parameters
    ----------
    records:
        Trial records (deduped internally), all on one asset once
        benchmarks are skipped.
    min_overlap:
        The minimum required number of common days (``T``) -- callers pass
        the CSCV partition count ``S`` here, since :func:`backtest.metrics.pbo`
        itself requires ``T >= S``.

    Returns
    -------
    pd.DataFrame
        Shape ``(T, N)``, columns labelled ``"{strategy_id}:{config_hash}"``
        (just ``config_hash`` when ``strategy_id`` is ``""``), index the
        common days as timezone-naive UTC midnights.

    Raises
    ------
    ValueError
        If ``records`` is empty, fewer than 2 distinct trials remain
        after dedup, they hold more than one asset, or they have fewer than
        ``min_overlap`` days in common.
    """
    deduped = _dedup_trials(records)
    if len(deduped) < 2:
        raise ValueError(
            f"assemble_matrix: need >= 2 distinct trial configs, got "
            f"{len(deduped)!r}."
        )
    # Labels leave the asset out, so two assets could overwrite each other.
    assets = {r.asset for r in deduped}
    if len(assets) > 1:
        raise ValueError(
            f"assemble_matrix: trials must all be on one asset, got "
            f"{sorted(assets)!r}."
        )
    # Unique per identity; labelling by hash alone would silently drop
    # strategies that share a config.
    daily_by_label = {
        (f"{r.strategy_id}:{r.config_hash}" if r.strategy_id else r.config_hash):
            _daily_returns(r.returns)
        for r in deduped
    }
    days = pd.date_range(
        max(daily.index.min() for daily in daily_by_label.values()),
        min(daily.index.max() for daily in daily_by_label.values()),
        freq="D",
    )
    if len(days) < min_overlap:
        raise ValueError(
            f"assemble_matrix: overlap ({len(days)!r} common days) is below "
            f"the required minimum ({min_overlap!r})."
        )
    return pd.DataFrame(
        {
            label: daily.reindex(days, fill_value=0.0)
            for label, daily in daily_by_label.items()
        }
    )
