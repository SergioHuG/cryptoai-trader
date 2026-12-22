"""backtest.ledger -- pure trial-record model and reductions (Phase 2,
Task 5).

A trial is one real-data backtest (WF or CPCV) of a distinct strategy
under a distinct :class:`~backtest.config.BacktestConfig` -- synthetic
runs never log here (Q11). This module owns the record shape and the pure statistical
reductions over a list of records (``n_trials``, ``sr_variance``,
``assemble_matrix``); ``storage.py`` owns the HDF5 append/load
mechanics. Nothing here touches disk.

Dedup is by ``(strategy_id, config_hash)`` (task-12; ADR-037/038 as
amended): benchmark records (``is_benchmark``, ADR-050) are skipped, and
of the records sharing one identity a single survivor is kept -- CPCV
outranks walk-forward whatever the dates (ADR-039), then the most recent
(``created_at``) wins. The rest are dropped before any reduction runs --
``N`` counts distinct (strategy, config) identities, never raw record
count.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["TrialRecord", "n_trials", "sr_variance", "assemble_matrix"]

_VALID_MODES = frozenset({"wf", "cpcv"})


@dataclass(frozen=True)
class TrialRecord:
    """One real-data backtest trial of a distinct config.

    Attributes:
        trial_id:    Unique identifier for this trial run (non-empty str).
        config_hash: The :class:`BacktestConfig` recipe hash this trial
                     ran -- half of the dedup key, with ``strategy_id``.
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
        strategy_id: Which strategy ran (``""`` = unnamed) -- the other
                     half of the dedup key, so strategies sharing a config
                     count separately.
        is_benchmark: ``True`` for an ADR-050 benchmark run, which is never
                     a candidate trial and is skipped by every reduction.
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
    ``(strategy_id, config_hash)``: the highest :func:`_rank` (CPCV
    before walk-forward, then latest ``created_at``; on an exact tie the
    first seen stays). The result is empty when every record is a
    benchmark. Order of the returned list is not significant -- callers
    reduce over it, never index positionally.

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
        key = (record.strategy_id, record.config_hash)
        existing = by_identity.get(key)
        if existing is None or _rank(record) > _rank(existing):
            by_identity[key] = record
    return list(by_identity.values())


def n_trials(records: list) -> int:
    """Distinct trial count (``N``) -- records are deduped by
    ``(strategy_id, config_hash)``, benchmarks skipped, before counting.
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


def assemble_matrix(records: list, min_overlap: int) -> pd.DataFrame:
    """Assemble the ``(T, N)`` PBO trial matrix: one column per distinct
    trial (deduped by ``(strategy_id, config_hash)``, benchmarks
    skipped), inner-joined on
    their common ``t0`` index.

    Parameters
    ----------
    records:
        Trial records (deduped internally by ``(strategy_id, config_hash)``).
    min_overlap:
        The minimum required post-join row count (``T``) -- callers pass
        the CSCV partition count ``S`` here, since :func:`backtest.metrics.pbo`
        itself requires ``T >= S``.

    Returns
    -------
    pd.DataFrame
        Shape ``(T, N)``, columns labelled ``"{strategy_id}:{config_hash}"``
        (just ``config_hash`` when ``strategy_id`` is ``""``), index the
        inner-joined ``t0`` timeline.

    Raises
    ------
    ValueError
        If ``records`` is empty, fewer than 2 distinct trials remain
        after dedup, or the inner-joined overlap is smaller than
        ``min_overlap``.
    """
    deduped = _dedup_trials(records)
    if len(deduped) < 2:
        raise ValueError(
            f"assemble_matrix: need >= 2 distinct trial configs, got "
            f"{len(deduped)!r}."
        )
    # Unique per identity; labelling by hash alone would silently drop
    # strategies that share a config.
    series_by_label = {
        (f"{r.strategy_id}:{r.config_hash}" if r.strategy_id else r.config_hash):
            r.returns
        for r in deduped
    }
    matrix = pd.concat(series_by_label, axis=1, join="inner")
    if len(matrix) < min_overlap:
        raise ValueError(
            f"assemble_matrix: inner-joined overlap ({len(matrix)!r} rows) "
            f"is below the required minimum ({min_overlap!r})."
        )
    return matrix