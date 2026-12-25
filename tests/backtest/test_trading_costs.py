"""Acceptance tests for trading costs and the long-only switch (Phase 2,
task-17, ADR-061).

Every oracle below is fixed in docs/agent/specs/task-17.md. Expected returns
are written in hundredths, so 1 is 0.01.

conftest.py redirects backtest.engine.DEFAULT_LEDGER_PATH to a per-test tmp
file.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import backtest.engine as engine
import backtest.ledger as ledger
import backtest.storage as storage
from backtest import metrics
from backtest.config import BacktestConfig

# -- Run data: 12 daily events --------------------------------------------------

SIDES = [1, -1, 0, 1, 1, -1, 1, 0, -1, 1, 1, -1]
EVENT_RETURNS = [2, -1, 3, 5, -4, 1, 2, -3, 4, -2, 6, -5]
BOTH_SIDES = [1, 0, 0, 4, -5, -2, 1, 0, -5, -3, 5, 4]  # net, shorts on
LONG_ONLY = [1, 0, 0, 4, -5, 0, 1, 0, 0, -3, 5, 0]     # net, shorts off


class SideStub(BaseEstimator):
    """Predicts the ``side`` column of X, whatever it was trained on."""

    def fit(self, X, y, sample_weight=None):
        self.fitted_ = True  # sklearn's pipeline refuses to predict without one
        return self

    def predict(self, X):
        return X["side"].to_numpy()


def _kwargs(**overrides):
    base = dict(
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
        round_trip_cost=0.01,
        allow_short=True,
    )
    base.update(overrides)
    return base


def _config(**overrides):
    return BacktestConfig(**_kwargs(**overrides))


def _data(sides, returns):
    """X, y, event_returns; y is all 1 and never used by the stub."""
    t0 = pd.date_range("2026-01-01", periods=len(sides), freq="D", tz="UTC")
    X = pd.DataFrame({"side": np.array(sides, dtype=float)}, index=t0)
    event_returns = pd.Series(np.array(returns) / 100, index=t0)
    return X, pd.Series(1, index=t0), event_returns


def _run(run, config, sides=SIDES, **kwargs):
    X, y, event_returns = _data(sides, EVENT_RETURNS)
    t1 = pd.Series(X.index, index=X.index)
    return run(SideStub(), X, y, event_returns, t1, config, **kwargs)


def _seam(round_trip_cost=0.01, allow_short=True, position_fn=lambda sides: sides):
    """The shared function on 5 events: train on 0-1, test on 2-4."""
    X, y, event_returns = _data([0, 0, 1, 0, -1], [2, -1, 3, 5, -4])
    return engine._fit_predict_returns(
        SideStub(), X, y, event_returns, [0, 1], [2, 3, 4], position_fn,
        round_trip_cost=round_trip_cost, allow_short=allow_short,
    )


def _assert_returns(got, hundredths):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.array(hundredths) / 100, rtol=0, atol=1e-12
    )


# -- Config ---------------------------------------------------------------------


def test_cost_and_short_switch_have_no_default():
    for name in ("round_trip_cost", "allow_short"):
        kwargs = _kwargs()
        del kwargs[name]
        with pytest.raises(TypeError, match=name):
            BacktestConfig(**kwargs)


def test_cost_must_be_zero_or_more_and_below_one():
    for good in (0.0, 0.999):
        assert _config(round_trip_cost=good).round_trip_cost == good
    for bad in (-0.001, 1.0, float("nan")):
        with pytest.raises(ValueError, match="round_trip_cost"):
            _config(round_trip_cost=bad)


def test_short_switch_must_be_a_bool():
    assert _config(allow_short=False).allow_short is False
    for bad in (0, 1, "False", None, np.True_):
        with pytest.raises(ValueError, match="allow_short"):
            _config(allow_short=bad)


def test_cost_and_short_switch_change_the_hash():
    hashes = {
        _config(round_trip_cost=cost, allow_short=short).config_hash()
        for cost in (0.01, 0.013)
        for short in (True, False)
    }
    assert len(hashes) == 4


# -- The shared function --------------------------------------------------------


def test_each_trade_pays_the_cost_and_flat_pays_nothing():
    _assert_returns(_seam(), [2, 0, 3])


def test_cost_scales_with_position_size():
    _assert_returns(_seam(position_fn=lambda sides: sides * 0.5), [1, 0, 1.5])
    _assert_returns(_seam(position_fn=lambda sides: sides * 2), [4, 0, 6])


def test_long_only_makes_shorts_flat_and_free():
    _assert_returns(_seam(allow_short=False), [2, 0, 0])


def test_long_only_applies_after_position_fn():
    _assert_returns(_seam(allow_short=False, position_fn=np.negative), [0, 0, -5])


# -- Runs -----------------------------------------------------------------------


def test_walk_forward_returns_are_net():
    for short, expected in ((True, BOTH_SIDES), (False, LONG_ONLY)):
        config = _config(allow_short=short)
        result = _run(engine.run_walk_forward, config, register_trial=False)
        _assert_returns(result.paths[0], expected[4:])


def test_cpcv_paths_and_scalars_are_net():
    for short, expected in ((True, BOTH_SIDES), (False, LONG_ONLY)):
        config = _config(allow_short=short)
        result = _run(engine.run_cpcv, config, register_trial=False)
        assert list(result.paths.columns) == [0, 1, 2]
        for j in result.paths.columns:
            _assert_returns(result.paths[j], expected)
        path = result.paths[0].to_numpy()
        assert result.sharpe == metrics.sharpe(path)
        assert result.psr == metrics.psr(path, sr_star=0.1)


def test_synthetic_null_is_fitted_to_net_returns(monkeypatch):
    fitted = []
    real_fit = engine.fit_ou

    def recording_fit(returns):
        fitted.append(returns)
        return real_fit(returns)

    monkeypatch.setattr(engine, "fit_ou", recording_fit)
    _run(engine.run_synthetic, _config(allow_short=False))
    (returns,) = fitted
    _assert_returns(returns, LONG_ONLY[4:])


# -- Ledger, run store and gates ------------------------------------------------


def test_registered_run_keeps_net_returns_and_settings():
    config = _config(allow_short=False)
    result = _run(engine.run_cpcv, config, strategy_id="a")

    (record,) = storage.load_ledger(engine.DEFAULT_LEDGER_PATH)
    _assert_returns(record.returns, LONG_ONLY)

    loaded, loaded_config = engine.load_run(result.trial_id)
    assert loaded_config == config
    assert loaded_config.allow_short is False
    assert loaded.config_hash == result.config_hash


def test_changing_the_cost_is_a_new_trial():
    for cost in (0.01, 0.013, 0.013):
        _run(engine.run_cpcv, _config(round_trip_cost=cost), strategy_id="a")
    records = storage.load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert len(records) == 3
    assert ledger.n_trials(records) == 2


def test_benchmark_must_pay_the_same_cost():
    config = _config()
    candidate = _run(engine.run_cpcv, config, strategy_id="a")
    for other in (_config(round_trip_cost=0.0), _config(allow_short=False)):
        benchmark = _run(
            engine.run_cpcv, other, strategy_id="ema", is_benchmark=True
        )
        with pytest.raises(ValueError, match="same config_hash"):
            engine.evaluate_gates(candidate, config, benchmark=benchmark)


def test_long_only_run_that_never_trades_raises_unrecorded():
    config = _config(allow_short=False)
    for run in (engine.run_walk_forward, engine.run_cpcv):
        with pytest.raises(ValueError, match="zero variance"):
            _run(run, config, sides=[-1] * 12, strategy_id="a")
    assert not engine.DEFAULT_LEDGER_PATH.exists()
