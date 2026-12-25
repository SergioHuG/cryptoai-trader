"""Acceptance tests for the PSR overlap factor (Phase 2, task-14, ADR-057).

Every oracle below is fixed in docs/agent/specs/task-14.md. New names are
reached through the ``metrics`` and ``engine`` modules, never imported
directly, so a missing one fails its own test instead of breaking collection.

PSR values are never pinned (ADR-048); they are compared with other
``metrics`` calls. The factors are checked against a plain-Python double loop.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.base import BaseEstimator

import backtest.engine as engine
from backtest import metrics
from backtest.config import BacktestConfig
from research.labels.config import LabelConfig
from research.labels.pipeline import build_triple_barrier_labels

HALF_HOUR = pd.Timedelta(minutes=30)


# -- Reference ------------------------------------------------------------------


def _reference(returns, t1):
    """max(1, 1 + 2 * sum of z_i z_j over overlapping pairs / sum of z^2)."""
    starts, ends = list(returns.index), list(t1)
    mean = sum(returns) / len(returns)
    z = [value - mean for value in returns]
    pairs = 0.0
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            if starts[j] < ends[i]:
                pairs += z[i] * z[j]
    return max(1.0, 1 + 2 * pairs / sum(value * value for value in z))


# -- Fixture V: 6 hourly events -------------------------------------------------

T = pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC")
R = pd.Series([0.03, 0.02, 0.02, -0.02, -0.01, 0.02], index=T)


def _ends(values):
    return pd.Series(pd.DatetimeIndex(values), index=T)


# -- Fixture W: 12 daily events with overlapping labels -------------------------


class SignStub(BaseEstimator):
    """No constructor parameters (clone-safe); predicts sign(sum of train y)."""

    def fit(self, X, y, sample_weight=None):
        self.side_ = float(np.sign(y.sum()))
        return self

    def predict(self, X):
        return np.full(len(X), self.side_)


def _negate(sides):
    return -sides


def _clip(sides):
    return np.clip(sides, 0, None)


def _config():
    return BacktestConfig(
        n_groups=4,
        n_test_groups=2,
        n_wf_splits=2,
        embargo_pct=0.0,
        n_sims=50,
        seed=7,
        burn_in=10,
        pbo_partitions=2,
        psr_benchmark=0.1,
        gate_threshold=0.5,
        pbo_threshold=0.5,
        round_trip_cost=0.0,
        allow_short=True,
    )


def _data(overlap=True):
    t0 = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
    X = pd.DataFrame({"f": np.arange(12, dtype=float)}, index=t0)
    y = pd.Series([1, -1, -1, -1, -1, 1, 1, 1, -1, -1, 1, -1], index=t0)
    event_returns = pd.Series(
        [0.03, 0.02, 0.04, 0.01, -0.02, -0.03,
         -0.01, -0.02, 0.03, 0.01, 0.02, 0.04],
        index=t0,
    )
    hours = [36, 60, 36, 36, 36, 60, 36, 36, 36, 60, 36, 36]
    held = pd.to_timedelta(hours if overlap else [0] * 12, unit="h")
    return X, y, event_returns, pd.Series(t0 + held, index=t0)


def _run(run, overlap=True, **kwargs):
    return run(SignStub(), *_data(overlap), _config(), **kwargs)


def _reference_per_path(result):
    t1 = _data()[3]
    return [
        _reference(result.paths[j], t1.loc[result.paths.index])
        for j in result.paths.columns
    ]


# -- overlap_inflation ----------------------------------------------------------


def test_inflation_counts_only_overlapping_pairs():
    t1 = _ends(
        [T[2] + HALF_HOUR, T[2], T[2], T[4] + HALF_HOUR, T[5], T[5] + HALF_HOUR]
    )
    assert metrics.overlap_inflation(R, t1) == pytest.approx(2.0, abs=1e-12)


def test_inflation_is_one_without_overlap():
    assert metrics.overlap_inflation(R, _ends(T)) == 1.0
    next_start = T + pd.Timedelta(hours=1)
    assert metrics.overlap_inflation(R, _ends(next_start)) == 1.0


def test_inflation_never_below_one():
    t1 = _ends([T[0], T[1], T[3] + HALF_HOUR, T[3], T[4], T[5]])
    assert metrics.overlap_inflation(R, t1) == 1.0


def test_inflation_rejects_bad_input():
    t1 = _ends(T + HALF_HOUR)
    swapped = [0, 2, 1, 3, 4, 5]
    duplicated = T[[0, 1, 1, 3, 4, 5]]
    bad = [
        (R, t1.iloc[:-1]),
        (R.iloc[swapped], t1.iloc[swapped]),
        (R.set_axis(duplicated), t1.set_axis(duplicated)),
    ]
    for returns, ends in bad:
        with pytest.raises(ValueError, match="unique, increasing index"):
            metrics.overlap_inflation(returns, ends)
    with pytest.raises(ValueError, match="zero variance"):
        metrics.overlap_inflation(pd.Series(0.5, index=T), t1)


def test_inflation_matches_reference_on_labels():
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
    t1 = build_triple_barrier_labels(close, config)["t1"]
    assert not t1.isin(t1.index).all()

    entry = close.loc[t1.index].to_numpy()
    exit_ = close.loc[pd.DatetimeIndex(t1)].to_numpy()
    returns = pd.Series(exit_ / entry - 1, index=t1.index)
    expected = _reference(returns, t1)
    assert expected > 1.1
    assert metrics.overlap_inflation(returns, t1) == pytest.approx(expected, abs=1e-9)


def test_false_pass_rate_with_heavy_overlap():
    """Every event overlaps the next nine, so the true factor is 10."""
    rng = np.random.default_rng(0)
    t0 = pd.date_range("2026-01-01", periods=1000, freq="h", tz="UTC")
    t1 = pd.Series(t0 + pd.Timedelta(hours=10), index=t0)
    factors, unadjusted, adjusted = [], [], []
    for _ in range(400):
        s = np.concatenate([[0.0], np.cumsum(rng.normal(0, 0.01, 1009))])
        returns = pd.Series(s[10:] - s[:-10], index=t0)
        factor = metrics.overlap_inflation(returns, t1)
        factors.append(factor)
        unadjusted.append(metrics.psr(returns) >= 0.95)
        adjusted.append(metrics.psr(returns, inflation=factor) >= 0.95)
    assert np.mean(factors) == pytest.approx(10, abs=0.5)
    assert np.mean(unadjusted) > 0.20
    assert np.mean(adjusted) < 0.09


# -- psr and deflated_sharpe ----------------------------------------------------


def test_psr_divides_its_sample_size_by_inflation():
    default = metrics.psr(R, sr_star=0.1)
    assert metrics.psr(R, sr_star=0.1, inflation=1.0) == default
    halved = metrics.psr(R, sr_star=0.1, inflation=4.0)
    assert norm.ppf(halved) == pytest.approx(norm.ppf(default) / 2, abs=1e-12)


def test_psr_rejects_inflation_below_one():
    for bad in (0.99, 0.0, float("nan")):
        with pytest.raises(ValueError, match="inflation"):
            metrics.psr(R, inflation=bad)


def test_deflated_sharpe_passes_inflation_on():
    value = metrics.deflated_sharpe(R, 0.04, 5, inflation=4.0)
    sr_star = metrics.expected_max_sharpe(0.04, 5)
    assert value == metrics.psr(R, sr_star=sr_star, inflation=4.0)
    assert value != metrics.deflated_sharpe(R, 0.04, 5)


# -- Engine ---------------------------------------------------------------------


def test_walk_forward_uses_overlap_inflation():
    result = _run(engine.run_walk_forward)
    assert result.inflation == pytest.approx((2.1815789474,), abs=1e-6)
    assert result.inflation == pytest.approx(_reference_per_path(result), abs=1e-12)
    assert result.psr == metrics.psr(
        result.paths[0], 0.1, inflation=result.inflation[0]
    )


def test_cpcv_uses_one_inflation_per_path():
    result = _run(engine.run_cpcv)
    assert result.inflation == pytest.approx(
        (1.9971387697, 1.8133333333, 1.7052932761), abs=1e-9
    )
    assert result.inflation == pytest.approx(_reference_per_path(result), abs=1e-12)
    adjusted = [
        metrics.psr(result.paths[j], 0.1, inflation=result.inflation[j])
        for j in range(3)
    ]
    unadjusted = [metrics.psr(result.paths[j], 0.1) for j in range(3)]
    assert result.psr == np.median(adjusted)
    assert result.psr != np.median(unadjusted)


def test_engine_inflation_is_one_without_overlap():
    assert _run(engine.run_cpcv, overlap=False).inflation == (1.0, 1.0, 1.0)
    assert _run(engine.run_walk_forward, overlap=False).inflation == (1.0,)


def test_gates_use_the_candidates_inflation(monkeypatch):
    a = _run(engine.run_cpcv, strategy_id="a")
    _run(engine.run_cpcv, strategy_id="b", position_fn=_negate)
    ema = _run(
        engine.run_cpcv, strategy_id="ema", position_fn=_clip, is_benchmark=True
    )
    assert ema.inflation != a.inflation

    min_path, paired, deflated = [], [], []

    def psr_stub(returns, sr_star=0.0, inflation=1.0):
        (min_path if sr_star == 0.1 else paired).append(inflation)
        return 0.9

    def deflated_stub(returns, v, n, inflation=1.0):
        deflated.append(inflation)
        return 0.9

    monkeypatch.setattr(engine, "psr", psr_stub)
    monkeypatch.setattr(engine, "deflated_sharpe", deflated_stub)
    engine.evaluate_gates(a, _config(), benchmark=ema)
    assert min_path == list(a.inflation)
    assert deflated == list(a.inflation)
    assert paired == list(a.inflation)


def test_reloaded_run_keeps_inflation():
    for run in (engine.run_cpcv, engine.run_walk_forward):
        result = _run(run, strategy_id="a")
        loaded, _ = engine.load_run(result.trial_id)
        assert isinstance(loaded.inflation, tuple)
        assert loaded.inflation == result.inflation


def test_synthetic_run_has_no_inflation():
    result = _run(engine.run_synthetic)
    assert result.inflation is None
    expected = [metrics.psr(result.paths[j], 0.1) for j in result.paths.columns]
    assert result.psr == np.median(expected)
