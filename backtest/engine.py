"""Backtest engine -- shared fit/predict seam, walk-forward and CPCV (Phase 2,
task-07 and task-08).

Built additively across three tasks (DEC-2): this file holds the result types,
the single ``_fit_predict_returns`` seam every evaluation mode routes through
(Q14), the anchored walk-forward entry point (task-07) and the CPCV entry
point ``run_cpcv`` (task-08). ``run_synthetic``, gate assembly and ledger
integration arrive in task-09.

Flagged AFML divergences (both deliberate, see backtest/CLAUDE.md):
  * per-fold ``sklearn.base.clone`` instead of ``cv_score``'s re-fit posture;
  * ``predict()`` only -- never ``predict_proba`` (signed-unit primary, Q4).
"""
import itertools
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone

from research.validation.purge import _purge_embargo  # private, deliberate (Q6)
from research.validation.cv import MyPipeline  # public (Q14)
from research.validation.cpcv import CombinatorialPurgedKFold  # public (Q5)
from backtest.config import BacktestConfig
from backtest.metrics import sharpe, psr
from backtest.paths import reconstruct_paths

__all__ = [
    "GateState",
    "GateResult",
    "BacktestResult",
    "run_walk_forward",
    "run_cpcv",
]


class GateState(Enum):
    """Tri-state hard-gate outcome (Q13). Defined here; populated in task-09."""

    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class GateResult:
    """Assembled hard-gate verdict (Q13). Shape fixed here; populated in task-09."""

    psr: GateState
    dsr: GateState
    pbo: GateState
    verdict: str


@dataclass(frozen=True)
class BacktestResult:
    """Public verdict object returned by every run_* entry point.

    Type identity is fixed in task-07. task-08 and task-09 may ADD fields, but
    every added field must be optional with a default so task-07 construction
    sites and tests never break.
    """

    config_hash: str
    created_at: pd.Timestamp
    paths: pd.DataFrame
    sharpe: float
    psr: float
    gates: GateResult | None


def _check_aligned(X: pd.DataFrame, **others) -> None:
    """Fail loud unless every non-None Series' index exactly equals X.index
    (same labels, same order) -- Behavior §1."""
    for name, obj in others.items():
        if obj is not None and not obj.index.equals(X.index):
            raise ValueError(
                f"{name}.index must exactly equal X.index (same labels, same "
                f"order); got a misaligned {name}."
            )


def _fit_predict_returns(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    train_pos,
    test_pos,
    position_fn: Callable,
    sample_weight: pd.Series | None = None,
) -> pd.Series:
    """Clone the estimator, fit on train_pos, predict on test_pos, map predictions
    to positions via position_fn, and return position * event_returns over test_pos
    as a bet-return Series indexed by the test events' t0."""
    _check_aligned(
        X, y=y, event_returns=event_returns, sample_weight=sample_weight
    )
    pipe = MyPipeline([("clf", clone(estimator))])
    train_weight = None if sample_weight is None else sample_weight.iloc[train_pos]
    pipe.fit(X.iloc[train_pos], y.iloc[train_pos], sample_weight=train_weight)
    sides = pipe.predict(X.iloc[test_pos])
    positions = np.asarray(position_fn(sides), dtype=float)
    return pd.Series(
        positions * event_returns.iloc[test_pos].to_numpy(dtype=float),
        index=X.index[test_pos],
        name="bet_return",
    )


def _default_position_fn(sides):
    """Signed-unit primary (Q4): predicted side in {-1, 0, +1} is used directly
    as the position, unchanged."""
    return sides


def run_walk_forward(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    t1: pd.Series,
    config: "BacktestConfig",
    position_fn: Callable | None = None,
    sample_weight: pd.Series | None = None,
) -> BacktestResult:
    """Anchored, past-only walk-forward over config.n_wf_splits test blocks.
    t1 holds each event's end time, indexed by t0 exactly like X (as cv_score
    takes it: an explicit, required Series, never derived or defaulted).
    Returns a thin BacktestResult: dense single-column paths, the single-path
    sharpe and psr scalars, config_hash, created_at, and gates=None."""
    _check_aligned(
        X, y=y, event_returns=event_returns, t1=t1, sample_weight=sample_weight
    )
    if position_fn is None:
        position_fn = _default_position_fn

    # n_wf_splits + 1 contiguous groups; group 0 is the train-only seed (§3).
    groups = np.array_split(np.arange(len(X)), config.n_wf_splits + 1)

    pieces = []
    for split, test_pos in enumerate(groups[1:], start=1):
        start = test_pos[0]
        # One row per contiguous test block: block start -> block max t1 (§4).
        test_times = pd.Series([t1.iloc[test_pos].max()], index=[X.index[start]])
        survivors = _purge_embargo(t1, test_times, X.index, config.embargo_pct)
        # Engine-applied strictly-before anchoring, intersected with the kernel.
        candidates = X.index[:start]
        train_pos = np.flatnonzero(candidates.isin(survivors))
        if len(train_pos) == 0:
            raise ValueError(
                f"run_walk_forward: split {split} has an empty train set after "
                f"purge/embargo -- purging consumed every strictly-before event."
            )
        pieces.append(
            _fit_predict_returns(
                estimator, X, y, event_returns, train_pos, test_pos,
                position_fn, sample_weight,
            )
        )

    dense = pd.concat(pieces)
    values = dense.to_numpy()
    return BacktestResult(
        config_hash=config.config_hash(),
        created_at=pd.Timestamp.now(tz="UTC"),
        paths=pd.DataFrame({0: dense}),
        sharpe=sharpe(values),
        psr=psr(values, sr_star=config.psr_benchmark),
        gates=None,
    )


def run_cpcv(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    t1: pd.Series,
    config: "BacktestConfig",
    position_fn: Callable | None = None,
    sample_weight: pd.Series | None = None,
) -> BacktestResult:
    """Combinatorial purged cross-validation (AFML Ch.12) over
    C(config.n_groups, config.n_test_groups) splits, driven by
    CombinatorialPurgedKFold. t1 holds each event's end time, indexed by t0
    exactly like X: an explicit, required Series, never derived or defaulted.
    Returns a thin BacktestResult: the dense phi-column paths matrix from
    reconstruct_paths, the median per-path sharpe and median per-path psr
    scalars, config_hash, created_at, and gates=None.

    For CPCV, ``sharpe`` and ``psr`` mean "median across the phi paths"
    (np.median: the midpoint of the two middle paths when phi is even; the
    two medians are taken independently and may come from different paths).
    For walk-forward the same fields mean "the single path"."""
    _check_aligned(
        X, y=y, event_returns=event_returns, t1=t1, sample_weight=sample_weight
    )
    if position_fn is None:
        position_fn = _default_position_fn

    splitter = CombinatorialPurgedKFold(
        n_groups=config.n_groups,
        n_test_groups=config.n_test_groups,
        t1=t1,
        embargo_pct=config.embargo_pct,
    )
    # Group-space re-split, inline (Q5); paired by index with the splitter's
    # canonical combination order (§6).
    group_positions = np.array_split(np.arange(len(X)), config.n_groups)
    combos = itertools.combinations(range(config.n_groups), config.n_test_groups)

    per_split_group_returns = {}
    for split_idx, ((train_pos, test_pos), combo) in enumerate(
        zip(splitter.split(X), combos)
    ):
        if len(train_pos) == 0:
            raise ValueError(
                f"run_cpcv: split {split_idx} (test groups {combo}) has an empty "
                f"train set after purge/embargo -- purging consumed every event."
            )
        bet_returns = _fit_predict_returns(
            estimator, X, y, event_returns, train_pos, test_pos,
            position_fn, sample_weight,
        )
        per_split_group_returns[split_idx] = {
            g: bet_returns.loc[X.index[group_positions[g]]] for g in combo
        }

    paths = reconstruct_paths(
        per_split_group_returns, config.n_groups, config.n_test_groups
    )
    path_sharpes = [sharpe(paths[j].to_numpy()) for j in paths.columns]
    path_psrs = [
        psr(paths[j].to_numpy(), sr_star=config.psr_benchmark)
        for j in paths.columns
    ]
    return BacktestResult(
        config_hash=config.config_hash(),
        created_at=pd.Timestamp.now(tz="UTC"),
        paths=paths,
        sharpe=float(np.median(path_sharpes)),
        psr=float(np.median(path_psrs)),
        gates=None,
    )
