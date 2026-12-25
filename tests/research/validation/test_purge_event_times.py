"""Acceptance tests for the purge kernel when t1 falls between events
(Phase 2, task-11, ADR-056).

Every oracle below is fixed in docs/agent/specs/task-11.md and worked out by
hand from the fixture, except the labels-pipeline test, which compares against
a plain-Python reference that never calls purge.py.

Fixture H: 12 hourly events, t1 = start + 30 min, so no t1 is an event start.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from backtest.config import BacktestConfig
from backtest.engine import run_walk_forward
from research.labels.config import LabelConfig
from research.labels.pipeline import build_triple_barrier_labels
from research.validation.cpcv import CombinatorialPurgedKFold
from research.validation.purge import _purge_embargo
from research.validation.splitters import PurgedKFold

T = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
HALF_HOUR = pd.Timedelta(minutes=30)

NOT_UNIQUE_INCREASING = "unique and strictly increasing"
SPLITTER_ORDER = "strictly monotonic"


# -- Fixtures -------------------------------------------------------------------


def _t1(moved=None, starts=T):
    """t1 = start + 30 min, with the positions in ``moved`` overridden."""
    values = list(starts + HALF_HOUR)
    for position, end in (moved or {}).items():
        values[position] = end
    return pd.Series(pd.DatetimeIndex(values), index=starts)


def _kernel(t1, *blocks, embargo_pct=0.0):
    """Surviving positions after purging the inclusive position blocks (a, b)."""
    test_times = pd.Series(
        {t1.index[a]: t1.iloc[a:b + 1].max() for a, b in blocks}
    )
    survivors = _purge_embargo(t1, test_times, t1.index, embargo_pct)
    return list(np.flatnonzero(t1.index.isin(survivors)))


class SpyEstimator(BaseEstimator):
    """No constructor parameters (clone-safe); logs each fit's training rows."""

    fits = []

    def fit(self, X, y, sample_weight=None):
        self.fits.append([int(value) for value in X["f"]])
        self.fitted_ = True  # sklearn's pipeline refuses to predict without one
        return self

    def predict(self, X):
        return np.ones(len(X))


def _features(t1):
    return pd.DataFrame({"f": np.arange(len(t1), dtype=float)}, index=t1.index)


def _walk_forward(t1):
    """Run walk-forward unregistered; return the training rows of each fit."""
    SpyEstimator.fits.clear()
    config = BacktestConfig(
        n_groups=4,
        n_test_groups=2,
        n_wf_splits=2,
        embargo_pct=0.0,
        n_sims=1,
        seed=0,
        burn_in=0,
        pbo_partitions=2,
        psr_benchmark=0.0,
        gate_threshold=0.95,
        pbo_threshold=0.5,
        round_trip_cost=0.0,
        allow_short=True,
    )
    event_returns = [0.01, -0.02, 0.03, 0.01, -0.01, 0.02,
                     0.03, -0.02, 0.01, 0.02, -0.03, 0.01]
    run_walk_forward(
        SpyEstimator(),
        _features(t1),
        pd.Series(1, index=t1.index),
        pd.Series(event_returns, index=t1.index),
        t1,
        config,
        register_trial=False,
    )
    return list(SpyEstimator.fits)


def _purged_kfold(t1):
    return list(PurgedKFold(3, t1=t1).split(_features(t1)))


def _cpcv(t1):
    return list(CombinatorialPurgedKFold(4, 2, t1=t1).split(_features(t1)))


def _assert_all_callers_raise(t1, match, splitter_match=None):
    """The kernel, both splitters and walk-forward all reject the same bad t1."""
    with pytest.raises(ValueError, match=match):
        _kernel(t1, (4, 6))
    for split in (_purged_kfold, _cpcv):
        with pytest.raises(ValueError, match=splitter_match or match):
            split(t1)
    with pytest.raises(ValueError, match=match):
        _walk_forward(t1)


# -- Kernel ---------------------------------------------------------------------


def test_kernel_purges_block_ending_between_events():
    assert _kernel(_t1(), (4, 6)) == [0, 1, 2, 3, 7, 8, 9, 10, 11]


def test_kernel_embargo_counts_events_after_block_end():
    assert _kernel(_t1(), (4, 6), embargo_pct=0.2) == [0, 1, 2, 3, 9, 10, 11]
    # Clamped at the last event.
    assert _kernel(_t1(), (8, 10), embargo_pct=0.2) == [0, 1, 2, 3, 4, 5, 6, 7]


def test_kernel_uses_latest_t1_in_block():
    t1 = _t1({5: T[8] + HALF_HOUR})
    assert _kernel(t1, (4, 6)) == [0, 1, 2, 3, 9, 10, 11]
    assert _kernel(t1, (4, 6), embargo_pct=0.2) == [0, 1, 2, 3, 11]


def test_kernel_mixes_on_and_off_event_blocks():
    t1 = _t1({8: T[8]})
    assert _kernel(t1, (2, 3), (7, 8), embargo_pct=0.1) == [0, 1, 5, 6, 10, 11]


# -- Callers --------------------------------------------------------------------


def test_splitters_exclude_own_test_rows():
    t1 = _t1()
    X = _features(t1)

    folds = [
        (list(train), list(test))
        for train, test in PurgedKFold(3, t1=t1, embargo_pct=0.1).split(X)
    ]
    assert folds == [
        ([5, 6, 7, 8, 9, 10, 11], [0, 1, 2, 3]),
        ([0, 1, 2, 3, 9, 10, 11], [4, 5, 6, 7]),
        ([0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11]),
    ]

    splits = _cpcv(t1)
    assert len(splits) == 6
    for train, test in splits:
        assert list(train) == sorted(set(range(12)) - set(test))


def test_walk_forward_purges_overlap_before_block():
    fits = _walk_forward(_t1({3: T[4] + HALF_HOUR}))
    assert fits == [[0, 1, 2], [0, 1, 2, 3, 4, 5, 6, 7]]


# -- Raises ---------------------------------------------------------------------


def test_missing_t1_raises():
    _assert_all_callers_raise(_t1({11: pd.NaT}), "missing t1")


def test_t1_before_t0_raises():
    _assert_all_callers_raise(_t1({9: T[9] - HALF_HOUR}), "earlier than its t0")


def test_duplicate_t0_raises():
    starts = T[[0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 10, 11]]
    _assert_all_callers_raise(_t1(starts=starts), NOT_UNIQUE_INCREASING)


def test_unsorted_t0_raises():
    starts = T[[0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 11]]
    _assert_all_callers_raise(
        _t1(starts=starts), NOT_UNIQUE_INCREASING, splitter_match=SPLITTER_ORDER
    )


# -- The real producer of t1 ----------------------------------------------------


def _pipeline_t1():
    """t1 from the labels pipeline on irregular synthetic bars."""
    rng = np.random.default_rng(0)
    gaps = rng.integers(1, 1200, 1500)
    index = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(
        np.cumsum(gaps), unit="s"
    )
    close = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.002, 1500))), index=index
    )
    config = LabelConfig(
        kappa=2.0, ewma_span=50, pt_mult=1.5, sl_mult=1.5, max_hp=20, min_ret=0.0
    )
    return build_triple_barrier_labels(close, config)["t1"]


def _reference_train(t1, blocks, step):
    """Training positions by plain loops: purge each block, then its embargo."""
    events = list(t1.items())
    dropped = set()
    for block in blocks:
        start = events[block[0]][0]
        end = max(events[position][1] for position in block)
        after = []
        for position, (t0, event_end) in enumerate(events):
            if t0 <= end and event_end >= start:
                dropped.add(position)
            if t0 > end:
                after.append(position)
        dropped.update(after[:step])
    return [position for position in range(len(events)) if position not in dropped]


def test_labels_pipeline_output_matches_reference():
    t1 = _pipeline_t1()
    n = len(t1)
    step = int(n * 0.02)
    assert n >= 100
    assert not t1.isin(t1.index).all()
    assert step >= 1

    X = _features(t1)
    folds = [[block] for block in np.array_split(np.arange(n), 5)]
    combos = itertools.combinations(np.array_split(np.arange(n), 6), 2)
    cases = [
        (PurgedKFold(5, t1=t1, embargo_pct=0.02), folds),
        (CombinatorialPurgedKFold(6, 2, t1=t1, embargo_pct=0.02), list(combos)),
    ]
    for splitter, block_sets in cases:
        splits = list(splitter.split(X))
        assert len(splits) == len(block_sets)
        for (train, test), blocks in zip(splits, block_sets):
            assert list(test) == list(np.concatenate(blocks))
            assert list(train) == _reference_train(t1, blocks, step)
            assert not set(train) & set(test)
