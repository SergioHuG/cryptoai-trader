"""Acceptance tests for backtest.engine -- shared seam + walk-forward (Phase 2, task-07).

Every oracle below is the design-time value fixed in docs/agent/specs/task-07.md
(rev 3). Two fixtures:

* Fixture S (seam): 5 events, train_pos=[0, 1], test_pos=[2, 3, 4], stub sides
  [+1, 0, -1].
* Fixture A (walk-forward): 9 events, t1 = t0 exactly (on the bar grid),
  n_wf_splits=2, embargo_pct=0.0 -> groups [0,1,2] (train-only seed),
  [3,4,5] (split 1 test), [6,7,8] (split 2 test). Stub predicts +1 everywhere.

The engine exposes no train positions, so every train-set assertion reads the
X.index / sample_weight captured by a class-level spy, in fit-call order
(call 1 = split 1, call 2 = split 2). Recording is class-level because
sklearn.base.clone builds a fresh instance per fold.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from backtest import metrics
from backtest.config import BacktestConfig
from backtest.engine import (
    BacktestResult,
    GateResult,
    GateState,
    _default_position_fn,
    _fit_predict_returns,
    run_walk_forward,
)
from research.validation.purge import _purge_embargo


# -- Spy estimator --------------------------------------------------------------


class SpyEstimator(BaseEstimator):
    """Stub estimator: predict() returns a known side vector.

    ``sides=None`` predicts +1 for every row (Fixture A); otherwise ``sides``
    is returned verbatim (Fixture S). Each fit appends
    ``(id(self), X.index.copy(), sample_weight)`` to the class-level log.
    """

    fit_log: list = []

    def __init__(self, sides=None):
        self.sides = sides

    def fit(self, X, y, sample_weight=None):
        SpyEstimator.fit_log.append((id(self), X.index.copy(), sample_weight))
        self.fitted_ = True
        return self

    def predict(self, X):
        if self.sides is None:
            return np.ones(len(X))
        return np.asarray(self.sides, dtype=float)


@pytest.fixture(autouse=True)
def _reset_spy_log():
    SpyEstimator.fit_log = []
    yield
    SpyEstimator.fit_log = []


# -- Fixtures -------------------------------------------------------------------


def _times(n):
    return pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")


def _fixture_s():
    t0 = _times(5)
    X = pd.DataFrame({"f": np.arange(5, dtype=float)}, index=t0)
    y = pd.Series([1, -1, 1, 1, -1], index=t0)
    event_returns = pd.Series([0.02, -0.01, 0.03, 0.05, -0.04], index=t0)
    return X, y, event_returns, [0, 1], [2, 3, 4]


def _fixture_a():
    t0 = _times(9)
    X = pd.DataFrame({"f": np.arange(9, dtype=float)}, index=t0)
    y = pd.Series([1, -1, 1, 1, -1, 1, 1, -1, 1], index=t0)
    event_returns = pd.Series(
        [0.02, -0.01, 0.03, 0.05, -0.04, 0.01, 0.02, -0.03, 0.04], index=t0
    )
    t1 = pd.Series(t0, index=t0)  # t1_k = t0_k: on-grid, zero-length
    config = BacktestConfig(
        n_groups=2,
        n_test_groups=1,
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
    return X, y, event_returns, t1, config


def _shifted(series):
    return series.set_axis(series.index + pd.Timedelta("1h"))


# -- _fit_predict_returns (Fixture S) -------------------------------------------


def test_fit_predict_returns_exact_bet_returns():
    X, y, er, train_pos, test_pos = _fixture_s()
    out = _fit_predict_returns(
        SpyEstimator(sides=(1, 0, -1)), X, y, er, train_pos, test_pos,
        _default_position_fn,
    )
    assert isinstance(out, pd.Series)
    assert out.index.equals(X.index[[2, 3, 4]])
    np.testing.assert_allclose(out.to_numpy(), [0.03, 0.00, 0.04], atol=1e-12)


def test_fit_predict_returns_clones_estimator():
    X, y, er, train_pos, test_pos = _fixture_s()
    est = SpyEstimator(sides=(1, 0, -1))
    _fit_predict_returns(est, X, y, er, train_pos, test_pos, _default_position_fn)
    assert len(SpyEstimator.fit_log) == 1
    assert SpyEstimator.fit_log[0][0] != id(est)
    assert not hasattr(est, "fitted_")


def test_fit_predict_returns_applies_sample_weight():
    X, y, er, train_pos, test_pos = _fixture_s()
    sw = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=X.index)
    _fit_predict_returns(
        SpyEstimator(sides=(1, 0, -1)), X, y, er, train_pos, test_pos,
        _default_position_fn, sample_weight=sw,
    )
    captured = SpyEstimator.fit_log[0][2]
    np.testing.assert_array_equal(np.asarray(captured), [1.0, 2.0])


def test_fit_predict_returns_none_sample_weight():
    X, y, er, train_pos, test_pos = _fixture_s()
    out = _fit_predict_returns(
        SpyEstimator(sides=(1, 0, -1)), X, y, er, train_pos, test_pos,
        _default_position_fn, sample_weight=None,
    )
    assert SpyEstimator.fit_log[0][2] is None
    assert out.index.equals(X.index[[2, 3, 4]])
    np.testing.assert_allclose(out.to_numpy(), [0.03, 0.00, 0.04], atol=1e-12)


def test_fit_predict_returns_custom_position_fn():
    X, y, er, train_pos, test_pos = _fixture_s()
    out = _fit_predict_returns(
        SpyEstimator(sides=(1, 0, -1)), X, y, er, train_pos, test_pos,
        lambda sides: sides * 2,
    )
    assert out.index.equals(X.index[[2, 3, 4]])
    np.testing.assert_allclose(out.to_numpy(), [0.06, 0.00, 0.08], atol=1e-12)


def test_fit_predict_returns_raises_on_index_misalignment():
    X, y, er, train_pos, test_pos = _fixture_s()
    with pytest.raises(ValueError, match="index"):
        _fit_predict_returns(
            SpyEstimator(sides=(1, 0, -1)), X, y, _shifted(er), train_pos,
            test_pos, _default_position_fn,
        )
    assert SpyEstimator.fit_log == []


def test_default_position_fn_signed_unit():
    sides = np.array([1, -1, 0, 1])
    np.testing.assert_array_equal(_default_position_fn(sides), [1, -1, 0, 1])


# -- run_walk_forward (Fixture A) -----------------------------------------------


def test_walk_forward_anchoring_past_only():
    X, y, er, t1, config = _fixture_a()
    run_walk_forward(SpyEstimator(), X, y, er, t1, config)
    log = SpyEstimator.fit_log
    assert len(log) == 2
    assert log[0][1].equals(X.index[[0, 1, 2]])
    assert log[1][1].equals(X.index[[0, 1, 2, 3, 4, 5]])


def test_walk_forward_purge_equivalence():
    X, y, er, t1, config = _fixture_a()
    run_walk_forward(SpyEstimator(), X, y, er, t1, config)
    test_times = pd.Series({X.index[6]: t1.iloc[[6, 7, 8]].max()})
    kernel = _purge_embargo(t1, test_times, X.index, 0.0)
    candidates = X.index[:6]
    expected = candidates[candidates.isin(kernel)]
    assert SpyEstimator.fit_log[1][1].equals(expected)


def test_walk_forward_single_dense_path():
    X, y, er, t1, config = _fixture_a()
    result = run_walk_forward(SpyEstimator(), X, y, er, t1, config)
    assert result.paths.shape == (6, 1)
    assert not result.paths.isna().any().any()
    assert result.paths.index.equals(X.index[3:])


def test_walk_forward_forwards_sample_weight():
    X, y, er, t1, config = _fixture_a()
    sw = pd.Series(np.arange(1, 10, dtype=float), index=X.index)
    run_walk_forward(SpyEstimator(), X, y, er, t1, config, sample_weight=sw)
    captured = SpyEstimator.fit_log[1][2]
    np.testing.assert_array_equal(np.asarray(captured), [1, 2, 3, 4, 5, 6])


def test_walk_forward_thin_result():
    X, y, er, t1, config = _fixture_a()
    result = run_walk_forward(SpyEstimator(), X, y, er, t1, config)
    assert isinstance(result, BacktestResult)
    assert result.gates is None
    assert result.config_hash == config.config_hash()
    assert isinstance(result.created_at, pd.Timestamp)


def test_walk_forward_scalars_exact():
    X, y, er, t1, config = _fixture_a()
    result = run_walk_forward(SpyEstimator(), X, y, er, t1, config)
    dense_path_values = np.array([0.05, -0.04, 0.01, 0.02, -0.03, 0.04])
    assert result.sharpe == pytest.approx(0.2279330, abs=1e-6)
    assert result.psr == pytest.approx(
        metrics.psr(dense_path_values, sr_star=0.0), abs=1e-12
    )


def test_walk_forward_raises_on_misalignment():
    X, y, er, t1, config = _fixture_a()
    with pytest.raises(ValueError, match="index"):
        run_walk_forward(SpyEstimator(), X, _shifted(y), er, t1, config)
    with pytest.raises(ValueError, match="index"):
        run_walk_forward(SpyEstimator(), X, y, er, _shifted(t1), config)
    assert SpyEstimator.fit_log == []


def test_walk_forward_raises_on_empty_train():
    X, y, er, t1, config = _fixture_a()
    t1 = t1.copy()
    t1.iloc[[0, 1, 2]] = X.index[3]  # events 0-2 end at T3, inside split 1's [T3, T5]
    with pytest.raises(ValueError, match="empty"):
        run_walk_forward(SpyEstimator(), X, y, er, t1, config)
    assert SpyEstimator.fit_log == []


def test_result_dataclasses_frozen():
    gates = GateResult(
        psr=GateState.PASS,
        dsr=GateState.FAIL,
        pbo=GateState.UNAVAILABLE,
        verdict="provisional",
    )
    result = BacktestResult(
        config_hash="abc123def456",
        created_at=pd.Timestamp("2026-01-01", tz="UTC"),
        paths=pd.DataFrame(),
        sharpe=0.0,
        psr=0.5,
        gates=None,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.sharpe = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        gates.verdict = "final"
