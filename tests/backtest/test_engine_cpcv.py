"""Acceptance tests for backtest.engine.run_cpcv (Phase 2, task-08).

Every oracle below is the design-time value fixed in docs/agent/specs/task-08.md
(rev 1). Two fixtures:

* Fixture C (core): 12 events, t1 = t0 exactly (on the bar grid), n_groups=4,
  n_test_groups=2, embargo_pct=0.0, psr_benchmark=0.1 -> C(4,2)=6 splits,
  phi=C(3,1)=3 paths. Groups g0=[0,1,2] g1=[3,4,5] g2=[6,7,8] g3=[9,10,11].
* Fixture D (even phi): 6 events, n_groups=3, n_test_groups=2,
  psr_benchmark=0.0 -> 3 splits, phi=2 paths.

The engine exposes no train positions, so every train-set assertion reads the
X.index / sample_weight captured by a class-level sign spy, in fit-call order
(call i+1 = split i, canonical combination order). Recording is class-level
because sklearn.base.clone builds a fresh instance per split.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import backtest.engine
from backtest import metrics
from backtest.config import BacktestConfig
from backtest.engine import run_cpcv
from research.validation.cpcv import CombinatorialPurgedKFold


# -- Sign spy -------------------------------------------------------------------


class SignSpy(BaseEstimator):
    """Stub estimator with no constructor parameters (clone-safe).

    fit() logs ``(id(self), X.index.copy(), sample_weight)`` to the class-level
    list and stores ``side_ = sign(y.sum())``; predict() returns that side for
    every row.
    """

    fit_log: list = []

    def fit(self, X, y, sample_weight=None):
        SignSpy.fit_log.append((id(self), X.index.copy(), sample_weight))
        self.side_ = float(np.sign(y.sum()))
        return self

    def predict(self, X):
        return np.full(len(X), self.side_)


@pytest.fixture(autouse=True)
def _reset_spy_log():
    SignSpy.fit_log = []
    yield
    SignSpy.fit_log = []


# -- Fixtures -------------------------------------------------------------------


def _times(n):
    return pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")


def _config(**overrides):
    base = dict(
        n_groups=4,
        n_test_groups=2,
        n_wf_splits=1,
        embargo_pct=0.0,
        n_sims=1,
        seed=0,
        burn_in=0,
        pbo_partitions=2,
        psr_benchmark=0.1,
        gate_threshold=0.95,
        pbo_threshold=0.5,
        round_trip_cost=0.0,
        allow_short=True,
    )
    base.update(overrides)
    return BacktestConfig(**base)


def _fixture_c():
    t0 = _times(12)
    X = pd.DataFrame({"f": np.arange(12, dtype=float)}, index=t0)
    y = pd.Series([1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1], index=t0)
    event_returns = pd.Series(
        [0.02, -0.01, 0.03, 0.05, -0.04, 0.01,
         0.02, -0.03, 0.04, -0.02, 0.03, 0.01],
        index=t0,
    )
    t1 = pd.Series(t0, index=t0)  # t1_k = t0_k: on-grid, zero-length
    return X, y, event_returns, t1, _config()


def _fixture_d():
    t0 = _times(6)
    X = pd.DataFrame({"f": np.arange(6, dtype=float)}, index=t0)
    y = pd.Series([1, 1, -1, -1, 1, 1], index=t0)
    event_returns = pd.Series([0.02, -0.01, 0.03, 0.05, -0.04, 0.01], index=t0)
    t1 = pd.Series(t0, index=t0)
    config = _config(n_groups=3, n_test_groups=2, psr_benchmark=0.0)
    return X, y, event_returns, t1, config


# Fixture C split table: split i -> train positions (embargo 0, t1 = t0).
FIXTURE_C_TRAIN = [
    [6, 7, 8, 9, 10, 11],
    [3, 4, 5, 9, 10, 11],
    [3, 4, 5, 6, 7, 8],
    [0, 1, 2, 9, 10, 11],
    [0, 1, 2, 6, 7, 8],
    [0, 1, 2, 3, 4, 5],
]

# Fixture C expected paths, rows T0..T11, columns 0, 1, 2.
FIXTURE_C_PATHS = np.array(
    [
        [0.02, -0.02, 0.02],
        [-0.01, 0.01, -0.01],
        [0.03, -0.03, 0.03],
        [0.05, 0.05, 0.05],
        [-0.04, -0.04, -0.04],
        [0.01, 0.01, 0.01],
        [-0.02, 0.02, 0.02],
        [0.03, -0.03, -0.03],
        [-0.04, 0.04, 0.04],
        [-0.02, -0.02, -0.02],
        [0.03, 0.03, 0.03],
        [0.01, 0.01, 0.01],
    ]
)


def _shifted(series):
    return series.set_axis(series.index + pd.Timedelta("1h"))


# -- Tests ----------------------------------------------------------------------


def test_cpcv_one_fit_per_split_cloned():
    X, y, er, t1, config = _fixture_c()
    est = SignSpy()
    run_cpcv(est, X, y, er, t1, config)
    assert len(SignSpy.fit_log) == 6
    assert all(entry[0] != id(est) for entry in SignSpy.fit_log)
    assert not hasattr(est, "side_")


def test_cpcv_train_sets_exact():
    X, y, er, t1, config = _fixture_c()
    run_cpcv(SignSpy(), X, y, er, t1, config)
    assert len(SignSpy.fit_log) == len(FIXTURE_C_TRAIN)
    for i, expected in enumerate(FIXTURE_C_TRAIN):
        assert SignSpy.fit_log[i][1].equals(X.index[expected]), f"split {i}"


def test_cpcv_splitter_equivalence():
    X, y, er, t1, config = _fixture_c()
    config = dataclasses.replace(config, embargo_pct=0.1)
    run_cpcv(SignSpy(), X, y, er, t1, config)
    direct = CombinatorialPurgedKFold(
        n_groups=4, n_test_groups=2, t1=t1, embargo_pct=0.1
    ).split(X)
    direct_train = [train_pos for train_pos, _ in direct]
    assert len(SignSpy.fit_log) == len(direct_train) == 6
    for i, train_pos in enumerate(direct_train):
        assert SignSpy.fit_log[i][1].equals(X.index[train_pos]), f"split {i}"
    assert SignSpy.fit_log[0][1].equals(X.index[[7, 8, 9, 10, 11]])
    assert SignSpy.fit_log[1][1].equals(X.index[[4, 5, 10, 11]])


def test_cpcv_paths_exact():
    X, y, er, t1, config = _fixture_c()
    paths = run_cpcv(SignSpy(), X, y, er, t1, config).paths
    assert paths.shape == (12, 3)
    assert list(paths.columns) == [0, 1, 2]
    assert paths.index.equals(X.index)
    assert not paths.isna().any().any()
    np.testing.assert_allclose(paths.to_numpy(), FIXTURE_C_PATHS, atol=1e-12)


def test_cpcv_scalars_median():
    X, y, er, t1, config = _fixture_c()
    result = run_cpcv(SignSpy(), X, y, er, t1, config)
    assert result.sharpe == pytest.approx(0.1403737, abs=1e-6)
    expected_psr = np.median(
        [metrics.psr(result.paths[j].to_numpy(), sr_star=0.1) for j in range(3)]
    )
    assert result.psr == pytest.approx(expected_psr, abs=1e-12)


def test_cpcv_median_even_phi():
    X, y, er, t1, config = _fixture_d()
    result = run_cpcv(SignSpy(), X, y, er, t1, config)
    assert result.paths.shape == (6, 2)
    assert result.sharpe == pytest.approx(0.4973468, abs=1e-6)
    psr_0 = metrics.psr(result.paths[0].to_numpy(), sr_star=0.0)
    psr_1 = metrics.psr(result.paths[1].to_numpy(), sr_star=0.0)
    assert result.psr == pytest.approx((psr_0 + psr_1) / 2, abs=1e-12)


def test_cpcv_forwards_sample_weight():
    X, y, er, t1, config = _fixture_c()
    sw = pd.Series(np.arange(1.0, 13.0), index=X.index)
    run_cpcv(SignSpy(), X, y, er, t1, config, sample_weight=sw)
    captured = SignSpy.fit_log[0][2]
    np.testing.assert_array_equal(
        np.asarray(captured, dtype=float), [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    )


def test_cpcv_custom_position_fn():
    X, y, er, t1, config = _fixture_c()
    paths = run_cpcv(
        SignSpy(), X, y, er, t1, config, position_fn=lambda sides: sides * 2
    ).paths
    np.testing.assert_allclose(paths.to_numpy(), 2 * FIXTURE_C_PATHS, atol=1e-12)


def test_cpcv_thin_result():
    X, y, er, t1, config = _fixture_c()
    result = run_cpcv(SignSpy(), X, y, er, t1, config)
    assert result.gates is None
    assert result.config_hash == config.config_hash()
    assert isinstance(result.created_at, pd.Timestamp)
    assert "run_cpcv" in backtest.engine.__all__


def test_cpcv_raises_on_misalignment():
    X, y, er, t1, config = _fixture_c()
    with pytest.raises(ValueError, match="must exactly equal"):
        run_cpcv(SignSpy(), X, _shifted(y), er, t1, config)
    with pytest.raises(ValueError, match="must exactly equal"):
        run_cpcv(SignSpy(), X, y, er, _shifted(t1), config)
    assert SignSpy.fit_log == []


def test_cpcv_raises_on_empty_train():
    X, y, er, t1, config = _fixture_c()
    t1_late = pd.Series(X.index[11], index=X.index)  # every t1 = T11, on grid
    with pytest.raises(ValueError, match="empty train"):
        run_cpcv(SignSpy(), X, y, er, t1_late, config)
    assert SignSpy.fit_log == []


def test_cpcv_raises_on_non_monotonic_index():
    X, y, er, t1, config = _fixture_c()
    with pytest.raises(ValueError, match="monotonic"):
        run_cpcv(
            SignSpy(), X.iloc[::-1], y.iloc[::-1], er.iloc[::-1], t1.iloc[::-1],
            config,
        )
    assert SignSpy.fit_log == []
