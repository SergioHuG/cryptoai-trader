"""Acceptance tests for backtest.engine -- trial registration, run_synthetic and
evaluate_gates (Phase 2, task-09).

Every oracle below is the design-time value fixed in docs/agent/specs/task-09.md.

Fixture G is task-08's Fixture C data (12 daily events, t1 = t0 on the grid)
with n_wf_splits=2, n_sims=50, seed=7, burn_in=10, gate_threshold=0.5. Trial
"a" is the candidate (default position_fn); trial "b" is a second candidate
with position_fn = -sides. G- is Fixture G with event_returns[6:] negated.

conftest.py redirects backtest.engine.DEFAULT_LEDGER_PATH to a per-test tmp
file. Scenarios that need their own trial population pass an explicit
ledger_path under tmp_path, so configs and data variants never share a ledger.

PSR and DSR are wiring assertions (ADR-048): the tests that pin their
arguments and reductions replace backtest.engine.psr / deflated_sharpe with
stubs after the runs, and never assert a PSR value.
"""
import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import backtest.engine as engine
from backtest import metrics
from backtest.config import BacktestConfig
from backtest.engine import (
    DEFAULT_LEDGER_PATH as BOUND_DEFAULT_LEDGER_PATH,
    GateState,
    evaluate_gates,
    run_cpcv,
    run_synthetic,
    run_walk_forward,
)
from backtest.ledger import n_trials
from backtest.storage import load_ledger
from backtest.synthetic import OUParams, simulate

P, F, U = GateState.PASS, GateState.FAIL, GateState.UNAVAILABLE

EVENT_RETURNS = [0.02, -0.01, 0.03, 0.05, -0.04, 0.01,
                 0.02, -0.03, 0.04, -0.02, 0.03, 0.01]
CPCV_EVENT_MEAN = [1 / 150, -1 / 300, 1 / 100, 1 / 20, -1 / 25, 1 / 100,
                   1 / 150, -1 / 100, 1 / 75, -1 / 50, 3 / 100, 1 / 100]
CLIP_PATH_SHARPES = [0.2749570, 0.2150771, 0.3224157]
WF_SHARPE = 0.0857492926

# AR(1) fit to the walk-forward path, exact rationals from the spec.
_PHI = -223 / 412
OU_FIT = OUParams(
    c=77 / 8240,
    phi=_PHI,
    sigma=0.020791381709690634,
    mu=77 / 12700,
    half_life=math.log(2) / -math.log(abs(_PHI)),
)


# -- Sign stub ------------------------------------------------------------------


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


# -- Fixtures -------------------------------------------------------------------


def _config(**overrides):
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
        round_trip_cost=0.0,
        allow_short=True,
    )
    base.update(overrides)
    return BacktestConfig(**base)


def _data(negated=False, shift=None):
    t0 = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
    if shift is not None:
        t0 = t0 + pd.Timedelta(shift)
    values = np.array(EVENT_RETURNS)
    if negated:
        values[6:] = -values[6:]
    X = pd.DataFrame({"f": np.arange(12, dtype=float)}, index=t0)
    y = pd.Series([1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1], index=t0)
    event_returns = pd.Series(values, index=t0)
    t1 = pd.Series(t0, index=t0)
    return X, y, event_returns, t1


def _cpcv(config, ledger_path=None, data=None, **kwargs):
    X, y, er, t1 = data if data is not None else _data()
    return run_cpcv(SignStub(), X, y, er, t1, config, ledger_path=ledger_path, **kwargs)


def _population(config, ledger_path, data=None, benchmark_fn=None):
    """Register candidates "a" and "b" (and optionally a benchmark) in one ledger."""
    a = _cpcv(config, ledger_path, data, strategy_id="a")
    _cpcv(config, ledger_path, data, strategy_id="b", position_fn=_negate)
    bench = None
    if benchmark_fn is not None:
        bench = _cpcv(
            config, ledger_path, data, strategy_id="ema", position_fn=benchmark_fn,
            is_benchmark=True,
        )
    return a, bench


class _Sequence:
    """Stub that returns queued values in order and records its arguments."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.values.pop(0)


# -- Registration ---------------------------------------------------------------


def test_cpcv_registers_candidate_trial():
    result = _cpcv(_config(), strategy_id="a")
    records = load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert len(records) == 1
    rec = records[0]
    assert rec.mode == "cpcv"
    assert rec.trial_id == result.trial_id
    assert rec.created_at == result.created_at
    assert rec.is_benchmark is False
    assert rec.strategy_id == "a"
    assert rec.sharpe == pytest.approx(0.1403737, abs=1e-6)
    assert rec.n_bets == 12
    np.testing.assert_allclose(rec.returns.to_numpy(), CPCV_EVENT_MEAN, atol=1e-12)


def test_walk_forward_registers_candidate_trial():
    X, y, er, t1 = _data()
    result = run_walk_forward(SignStub(), X, y, er, t1, _config())
    records = load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert len(records) == 1
    rec = records[0]
    assert rec.mode == "wf"
    assert rec.trial_id == result.trial_id
    assert rec.sharpe == pytest.approx(0.0857493, abs=1e-6)
    assert rec.n_bets == 8
    np.testing.assert_allclose(rec.returns.to_numpy(), er.to_numpy()[4:], atol=1e-12)
    assert rec.returns.index.equals(X.index[4:])


def test_register_trial_false_appends_nothing():
    X, y, er, t1 = _data()
    config = _config()
    wf = run_walk_forward(SignStub(), X, y, er, t1, config, register_trial=False)
    cpcv = run_cpcv(SignStub(), X, y, er, t1, config, register_trial=False)
    assert wf.trial_id is None
    assert cpcv.trial_id is None
    assert not engine.DEFAULT_LEDGER_PATH.exists()


def test_rerun_appends_but_counts_once():
    first = _cpcv(_config(), strategy_id="a")
    second = _cpcv(_config(), strategy_id="a")
    records = load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert len(records) == 2
    assert first.trial_id != second.trial_id
    assert {r.trial_id for r in records} == {first.trial_id, second.trial_id}
    assert n_trials(records) == 1


def test_default_strategy_id_names_estimator_and_features():
    _cpcv(_config(), strategy_id=None)
    (rec,) = load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert rec.strategy_id == "SignStub() on ['f']"


def test_default_ledger_path_is_repo_relative():
    expected = Path(engine.__file__).resolve().parent / "results" / "ledger.h5"
    assert BOUND_DEFAULT_LEDGER_PATH == expected
    real_before = (expected.exists(), expected.stat().st_mtime_ns if expected.exists() else None)

    config = _config()
    result = _cpcv(config, strategy_id="a")  # no ledger_path
    records = load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert [r.trial_id for r in records] == [result.trial_id]
    gated = evaluate_gates(result, config)  # no ledger_path
    assert gated.gates is not None

    real_after = (expected.exists(), expected.stat().st_mtime_ns if expected.exists() else None)
    assert real_after == real_before


# -- Gates: PSR -----------------------------------------------------------------


def test_gates_psr_threshold_inclusive():
    config = _config(gate_threshold=0.95)
    result = _cpcv(config, strategy_id="a")
    at = evaluate_gates(dataclasses.replace(result, psr=0.95), config)
    below = evaluate_gates(
        dataclasses.replace(result, psr=float(np.nextafter(0.95, 0.0))), config
    )
    assert at.gates.psr is P
    assert below.gates.psr is F


def test_gates_min_path_psr_reported_not_gating(monkeypatch):
    config = _config(gate_threshold=0.95)
    result = dataclasses.replace(_cpcv(config, strategy_id="a"), psr=0.96)
    stub = _Sequence([0.96, 0.30, 0.97])
    monkeypatch.setattr(engine, "psr", stub)
    gated = evaluate_gates(result, config)
    assert gated.gates.psr_min_path == pytest.approx(0.30)
    assert gated.gates.psr is P
    assert len(stub.calls) == 3
    for j, (args, kwargs) in enumerate(stub.calls):
        np.testing.assert_allclose(np.asarray(args[0]), result.paths[j].to_numpy())
        assert kwargs["sr_star"] == pytest.approx(0.1)


def test_gates_single_trial_is_provisional(tmp_path):
    for threshold, verdict in [(0.5, "provisional_pass"), (0.95, "provisional_fail")]:
        config = _config(gate_threshold=threshold)
        ledger = tmp_path / f"ledger_{threshold}.h5"
        result = _cpcv(config, ledger, strategy_id="a")
        gated = evaluate_gates(result, config, ledger_path=ledger)
        assert gated.gates.dsr is U
        assert gated.gates.pbo is U
        assert gated.gates.benchmark is U
        assert gated.gates.verdict == verdict
        assert result.gates is None


# -- Gates: DSR and PBO ---------------------------------------------------------


def test_gates_dsr_uses_candidate_v_and_n(tmp_path, monkeypatch):
    config = _config()
    ledger = tmp_path / "ledger.h5"
    a, bench = _population(config, ledger, benchmark_fn=_negate)
    stub = _Sequence([0.99, 0.99, 0.99])
    monkeypatch.setattr(engine, "deflated_sharpe", stub)
    evaluate_gates(a, config, benchmark=bench, ledger_path=ledger)
    assert len(stub.calls) == 3
    for j, (args, kwargs) in enumerate(stub.calls):
        np.testing.assert_allclose(np.asarray(args[0]), a.paths[j].to_numpy())
        assert args[1] == pytest.approx(0.0394095729, abs=1e-9)
        assert args[2] == 2


def test_gates_dsr_median_rule(tmp_path, monkeypatch):
    config = _config(gate_threshold=0.95)
    ledger = tmp_path / "ledger.h5"
    a, _ = _population(config, ledger)
    monkeypatch.setattr(engine, "deflated_sharpe", _Sequence([0.10, 0.95, 0.97]))
    assert evaluate_gates(a, config, ledger_path=ledger).gates.dsr is P
    monkeypatch.setattr(engine, "deflated_sharpe", _Sequence([0.00, 0.94, 1.0]))
    assert evaluate_gates(a, config, ledger_path=ledger).gates.dsr is F


def test_gates_pbo_pass_and_fail(tmp_path):
    config_g = _config(pbo_threshold=0.0)
    ledger_g = tmp_path / "g.h5"
    a_g, _ = _population(config_g, ledger_g)
    assert evaluate_gates(a_g, config_g, ledger_path=ledger_g).gates.pbo is P

    config_neg = _config(pbo_threshold=0.5)
    ledger_neg = tmp_path / "g_neg.h5"
    a_neg, _ = _population(config_neg, ledger_neg, data=_data(negated=True))
    assert evaluate_gates(a_neg, config_neg, ledger_path=ledger_neg).gates.pbo is F


# -- Gates: benchmark and verdict -----------------------------------------------


def test_gates_benchmark_paired_median(tmp_path, monkeypatch):
    config = _config(gate_threshold=0.95)
    ledger = tmp_path / "ledger.h5"
    a = _cpcv(config, ledger, strategy_id="a")
    bench = _cpcv(
        config, ledger, strategy_id="ema", position_fn=_clip, is_benchmark=True
    )

    def make_stub(values):
        queued = list(values)
        received = []

        def stub(returns, sr_star=0.0, inflation=1.0):
            if sr_star == 0.1:
                return 0.5
            received.append(sr_star)
            return queued.pop(0)

        return stub, received

    stub, received = make_stub([0.95, 0.10, 0.97])
    monkeypatch.setattr(engine, "psr", stub)
    assert evaluate_gates(a, config, benchmark=bench, ledger_path=ledger).gates.benchmark is P
    assert received == pytest.approx(CLIP_PATH_SHARPES, abs=1e-6)

    stub, received = make_stub([0.94, 0.00, 1.0])
    monkeypatch.setattr(engine, "psr", stub)
    assert evaluate_gates(a, config, benchmark=bench, ledger_path=ledger).gates.benchmark is F
    assert received == pytest.approx(CLIP_PATH_SHARPES, abs=1e-6)


def test_gates_missing_benchmark_stays_provisional(tmp_path):
    config = _config()
    ledger = tmp_path / "ledger.h5"
    a, _ = _population(config, ledger)
    gates = evaluate_gates(a, config, ledger_path=ledger).gates
    assert (gates.psr, gates.dsr, gates.pbo) == (P, P, P)
    assert gates.benchmark is U
    assert gates.verdict == "provisional_pass"


def test_gates_final_pass_and_fail(tmp_path):
    config = _config()
    for negated, verdict in [(False, "pass"), (True, "fail")]:
        ledger = tmp_path / f"ledger_{negated}.h5"
        a, bench = _population(
            config, ledger, data=_data(negated=negated), benchmark_fn=_negate
        )
        gates = evaluate_gates(a, config, benchmark=bench, ledger_path=ledger).gates
        assert U not in (gates.psr, gates.dsr, gates.pbo, gates.benchmark)
        assert gates.verdict == verdict


# -- Gates: raises --------------------------------------------------------------


def test_gates_raises_on_config_mismatch():
    config = _config()
    result = _cpcv(config, strategy_id="a")
    with pytest.raises(ValueError, match="config"):
        evaluate_gates(result, dataclasses.replace(config, gate_threshold=0.9))


def test_gates_raises_on_unregistered_trial():
    config = _config()
    X, y, er, t1 = _data()
    candidate = _cpcv(config, strategy_id="a")
    unregistered = _cpcv(config, strategy_id="a", register_trial=False)
    synthetic = run_synthetic(SignStub(), X, y, er, t1, config)
    walk_forward = run_walk_forward(SignStub(), X, y, er, t1, config, strategy_id="a")
    benchmark = _cpcv(config, strategy_id="ema", position_fn=_clip, is_benchmark=True)

    for bad in (unregistered, synthetic, walk_forward, benchmark):
        with pytest.raises(ValueError, match="registered CPCV candidate"):
            evaluate_gates(bad, config)

    unregistered_bench = _cpcv(
        config, strategy_id="ema", position_fn=_clip, is_benchmark=True,
        register_trial=False,
    )
    for bad in (unregistered_bench, candidate):
        with pytest.raises(ValueError, match="registered CPCV benchmark"):
            evaluate_gates(candidate, config, benchmark=bad)


def test_gates_raises_on_benchmark_path_mismatch():
    config = _config()
    candidate = _cpcv(config, strategy_id="a")
    other_seed = _cpcv(
        dataclasses.replace(config, seed=8), strategy_id="ema", position_fn=_clip,
        is_benchmark=True,
    )
    shifted = _cpcv(
        config, data=_data(shift="1h"), strategy_id="ema", position_fn=_clip,
        is_benchmark=True,
    )
    for bad in (other_seed, shifted):
        with pytest.raises(ValueError, match="same paths"):
            evaluate_gates(candidate, config, benchmark=bad)


def test_gates_raises_on_insufficient_pbo_overlap(tmp_path):
    config = _config(pbo_partitions=14)
    ledger = tmp_path / "ledger.h5"
    a, _ = _population(config, ledger)
    with pytest.raises(ValueError, match="overlap"):
        evaluate_gates(a, config, ledger_path=ledger)


# -- run_synthetic --------------------------------------------------------------


def _expected_null():
    return simulate(OU_FIT, n_obs=8, n_sims=50, seed=7, burn_in=10)


def test_synthetic_matches_direct_simulation():
    X, y, er, t1 = _data()
    result = run_synthetic(SignStub(), X, y, er, t1, _config())
    assert result.paths.shape == (8, 50)
    assert result.paths.index.equals(X.index[4:])
    np.testing.assert_allclose(
        result.paths.to_numpy(), _expected_null().to_numpy(), atol=1e-12
    )


def test_synthetic_scalars_and_null_percentile():
    X, y, er, t1 = _data()
    result = run_synthetic(SignStub(), X, y, er, t1, _config())
    expected = _expected_null()
    sharpes = np.array([metrics.sharpe(expected[j].to_numpy()) for j in expected.columns])
    psrs = [metrics.psr(expected[j].to_numpy(), sr_star=0.1) for j in expected.columns]
    assert result.sharpe == pytest.approx(float(np.median(sharpes)), abs=1e-9)
    assert result.psr == pytest.approx(float(np.median(psrs)), abs=1e-9)
    assert result.null_percentile == pytest.approx(float(np.mean(sharpes < WF_SHARPE)))
    assert result.gates is None


def test_synthetic_deterministic_in_seed():
    X, y, er, t1 = _data()
    config = _config()
    first = run_synthetic(SignStub(), X, y, er, t1, config)
    second = run_synthetic(SignStub(), X, y, er, t1, config)
    third = run_synthetic(SignStub(), X, y, er, t1, dataclasses.replace(config, seed=8))
    pd.testing.assert_frame_equal(first.paths, second.paths)
    assert not np.allclose(first.paths.to_numpy(), third.paths.to_numpy())


def test_synthetic_never_registers():
    X, y, er, t1 = _data()
    result = run_synthetic(SignStub(), X, y, er, t1, _config())
    assert result.trial_id is None
    assert not engine.DEFAULT_LEDGER_PATH.exists()


# -- Single seam ----------------------------------------------------------------


def test_all_modes_route_through_single_seam(monkeypatch):
    X, y, er, t1 = _data()
    config = _config()
    calls = []
    real = engine._fit_predict_returns

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "_fit_predict_returns", counting)
    counts = []
    for run in (run_walk_forward, run_cpcv, run_synthetic):
        before = len(calls)
        run(SignStub(), X, y, er, t1, config)
        counts.append(len(calls) - before)
    assert counts == [2, 6, 2]
    for name in ("run_synthetic", "evaluate_gates", "DEFAULT_LEDGER_PATH"):
        assert name in engine.__all__
