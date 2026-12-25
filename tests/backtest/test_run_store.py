"""Acceptance tests for the run store and verdict snapshots (Phase 2, task-13).

Every oracle below is fixed in docs/agent/specs/task-13.md. New names are
reached through the ``engine`` and ``storage`` modules, never imported
directly, so a missing one fails its own test instead of breaking collection.

conftest.py redirects backtest.engine.DEFAULT_LEDGER_PATH to a per-test tmp
file, and the run store sits beside the ledger in use, so it follows along.

PSR and DSR values are never asserted (ADR-048). Where a value is pinned,
engine.psr / engine.deflated_sharpe is replaced after the runs.
"""
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import backtest.engine as engine
import backtest.storage as storage
from backtest import metrics
from backtest.config import BacktestConfig
from backtest.ledger import assemble_matrix

PASS, FAIL = engine.GateState.PASS, engine.GateState.FAIL
UNAVAILABLE = engine.GateState.UNAVAILABLE

TS1 = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(1, unit="us")
TS2 = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(2, unit="us")


# -- Fixtures: task-10's Fixture P, the trio, the entry paths -------------------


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


def _data():
    t0 = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
    X = pd.DataFrame({"f": np.arange(12, dtype=float)}, index=t0)
    y = pd.Series([1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1], index=t0)
    event_returns = pd.Series(
        [0.02, -0.01, 0.03, 0.05, -0.04, 0.01,
         0.02, -0.03, 0.04, -0.02, 0.03, 0.01],
        index=t0,
    )
    t1 = pd.Series(t0, index=t0)
    return X, y, event_returns, t1


def _run(run, **kwargs):
    return run(SignStub(), *_data(), _config(), **kwargs)


def _trio():
    """Candidate "a", candidate "b" and benchmark "ema", all registered."""
    a = _run(engine.run_cpcv, strategy_id="a")
    b = _run(engine.run_cpcv, strategy_id="b", position_fn=_negate)
    ema = _run(
        engine.run_cpcv, strategy_id="ema", position_fn=_clip, is_benchmark=True
    )
    return a, b, ema


def _entry_paths():
    index = pd.date_range("2026-01-01", periods=2, freq="D", tz="UTC")
    return pd.DataFrame({0: [0.1, 0.2], 1: [1 / 3, -0.4]}, index=index)


def _assert_same_frame(got, expected):
    """Exact values; HDF5 does not keep the index freq."""
    pd.testing.assert_frame_equal(got, expected, check_exact=True, check_freq=False)


def _in_turn(values):
    """Stub returning queued values in order, whatever its arguments."""
    queued = list(values)
    return lambda *args, **kwargs: queued.pop(0)


# -- Storage --------------------------------------------------------------------


def test_run_entry_round_trips_exactly(tmp_path):
    store = tmp_path / "backtest.h5"
    payload = {
        "sharpe": 0.1 + 0.2,
        "psr": 0.5,
        "config": {"seed": 7, "embargo_pct": 0.0},
        "none": None,
    }
    storage.append_run("t1", _entry_paths(), payload, store)

    paths, loaded = storage.load_run_entry("t1", store)
    _assert_same_frame(paths, _entry_paths())
    assert all(isinstance(column, int) for column in paths.columns)
    assert loaded == payload
    assert type(loaded["config"]["seed"]) is int


def test_run_entries_are_append_only(tmp_path):
    store = tmp_path / "backtest.h5"
    storage.append_run("t1", _entry_paths(), {"v": 1}, store)
    storage.append_run("t2", _entry_paths() * 2, {"v": 2}, store)
    with pytest.raises(KeyError, match="append-only"):
        storage.append_run("t1", _entry_paths() * 3, {"v": 3}, store)

    paths, payload = storage.load_run_entry("t1", store)
    _assert_same_frame(paths, _entry_paths())
    assert payload == {"v": 1}


def test_load_run_entry_missing_raises(tmp_path):
    store = tmp_path / "backtest.h5"
    with pytest.raises(FileNotFoundError):
        storage.load_run_entry("t1", store)
    assert not store.exists()

    storage.append_run("t1", _entry_paths(), {}, store)
    with pytest.raises(KeyError, match="t2"):
        storage.load_run_entry("t2", store)


def test_verdict_entries_append_only_in_time_order(tmp_path):
    store = tmp_path / "backtest.h5"
    storage.append_verdict("t1", TS2, {"v": 2}, store)
    storage.append_verdict("t1", TS1, {"v": 1}, store)
    storage.append_verdict("t10", TS1, {"v": 10}, store)
    with pytest.raises(KeyError, match="append-only"):
        storage.append_verdict("t1", TS1, {"v": 3}, store)
    assert storage.load_verdict_entries("t1", store) == [{"v": 1}, {"v": 2}]


def test_load_verdict_entries_missing_raises(tmp_path):
    store = tmp_path / "backtest.h5"
    with pytest.raises(FileNotFoundError):
        storage.load_verdict_entries("t1", store)
    assert not store.exists()

    storage.append_run("t1", _entry_paths(), {}, store)
    with pytest.raises(KeyError, match="t1"):
        storage.load_verdict_entries("t1", store)


def test_config_keyed_result_functions_are_gone():
    assert not hasattr(storage, "save_result")
    assert not hasattr(storage, "load_result")
    assert set(storage.__all__) == {
        "append_trial",
        "load_ledger",
        "append_run",
        "load_run_entry",
        "append_verdict",
        "load_verdict_entries",
    }


# -- Engine: saving and reloading runs ------------------------------------------


def test_registered_runs_reload_equal():
    walk_forward = _run(engine.run_walk_forward, strategy_id="a")
    a, _, ema = _trio()
    assert a.config_hash == ema.config_hash

    for run in (walk_forward, a, ema):
        loaded, config = engine.load_run(run.trial_id)
        assert config == _config()
        _assert_same_frame(loaded.paths, run.paths)
        assert loaded.config_hash == run.config_hash
        assert loaded.created_at == run.created_at
        assert loaded.sharpe == run.sharpe
        assert loaded.psr == run.psr
        assert loaded.trial_id == run.trial_id
        assert loaded.gates is None
        assert loaded.null_percentile is None


def test_unregistered_and_synthetic_runs_are_not_saved():
    _run(engine.run_cpcv, register_trial=False)
    _run(engine.run_walk_forward, register_trial=False)
    _run(engine.run_synthetic)
    assert list(engine.DEFAULT_LEDGER_PATH.parent.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        engine.load_run("t1")


def test_results_file_sits_beside_the_ledger_in_use(tmp_path):
    real_results = Path(engine.__file__).resolve().parent / "results"

    def real_state():
        return {p.name: p.stat().st_mtime_ns for p in real_results.iterdir()}

    before = real_state()
    other = tmp_path / "other"
    other.mkdir()

    default_run = _run(engine.run_cpcv, strategy_id="a")
    other_run = _run(
        engine.run_cpcv, strategy_id="a", ledger_path=other / "ledger.h5"
    )

    assert (tmp_path / "backtest.h5").exists()
    assert {p.name for p in other.iterdir()} == {"ledger.h5", "backtest.h5"}
    loaded, _ = engine.load_run(other_run.trial_id, ledger_path=other / "ledger.h5")
    assert loaded.trial_id == other_run.trial_id
    with pytest.raises(KeyError):
        engine.load_run(default_run.trial_id, ledger_path=other / "ledger.h5")
    assert real_state() == before


def test_failed_run_save_leaves_the_trial_on_record(monkeypatch):
    def full_disk(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(engine, "append_run", full_disk)
    with pytest.raises(OSError, match="disk full"):
        _run(engine.run_cpcv, strategy_id="a")
    (record,) = storage.load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert record.strategy_id == "a"


def test_regating_reloaded_runs_matches_live():
    a, _, ema = _trio()
    live = engine.evaluate_gates(a, _config(), benchmark=ema).gates

    loaded_a, config = engine.load_run(a.trial_id)
    loaded_ema, _ = engine.load_run(ema.trial_id)
    again = engine.evaluate_gates(loaded_a, config, benchmark=loaded_ema).gates
    assert dataclasses.replace(again, evaluated_at=live.evaluated_at) == live


# -- Engine: gate evidence ------------------------------------------------------


def test_gate_evidence_recorded(monkeypatch):
    a, _, ema = _trio()
    paired = _in_turn([0.20, 0.80, 0.90])
    monkeypatch.setattr(engine, "deflated_sharpe", _in_turn([0.10, 0.95, 0.97]))
    monkeypatch.setattr(
        engine,
        "psr",
        lambda returns, sr_star=0.0, inflation=1.0: 0.5 if sr_star == 0.1 else paired(),
    )

    before = pd.Timestamp.now(tz="UTC")
    gates = engine.evaluate_gates(a, _config(), benchmark=ema).gates
    after = pd.Timestamp.now(tz="UTC")

    records = storage.load_ledger(engine.DEFAULT_LEDGER_PATH)
    matrix = assemble_matrix(records, min_overlap=2)
    assert gates.n_trials == 2
    assert gates.sr_variance == pytest.approx(0.0394095729, abs=1e-9)
    assert gates.dsr_value == 0.95
    assert gates.benchmark_psr == 0.80
    assert gates.pbo_value == metrics.pbo(matrix, n_partitions=2)[0]
    assert gates.benchmark_trial_id == ema.trial_id
    assert before <= gates.evaluated_at <= after


def test_gate_evidence_none_when_unavailable():
    a = _run(engine.run_cpcv, strategy_id="a")
    gates = engine.evaluate_gates(a, _config()).gates
    assert gates.n_trials == 1
    assert gates.evaluated_at is not None
    assert gates.sr_variance is None
    assert gates.dsr_value is None
    assert gates.pbo_value is None
    assert gates.benchmark_psr is None
    assert gates.benchmark_trial_id is None


# -- Engine: verdict snapshots --------------------------------------------------


def test_save_verdict_requires_assembled_gates():
    a = _run(engine.run_cpcv, strategy_id="a")
    by_hand = engine.GateResult(psr=PASS, dsr=PASS, pbo=PASS, verdict="pass")
    for result in (a, dataclasses.replace(a, gates=by_hand)):
        with pytest.raises(ValueError, match="evaluate_gates"):
            engine.save_verdict(result)


def test_verdict_snapshots_round_trip():
    a, _, ema = _trio()
    first = engine.evaluate_gates(a, _config())
    engine.save_verdict(first)
    second = engine.evaluate_gates(a, _config(), benchmark=ema)
    engine.save_verdict(second)

    assert engine.load_verdicts(a.trial_id) == [first.gates, second.gates]
    assert first.gates.benchmark is UNAVAILABLE
    with pytest.raises(KeyError, match="append-only"):
        engine.save_verdict(second)


def test_snapshot_keeps_the_verdict_a_growing_ledger_changes(monkeypatch):
    a, _, _ = _trio()
    monkeypatch.setattr(
        engine, "deflated_sharpe", lambda returns, v, n, inflation=1.0: 0.9 if n == 2 else 0.1
    )
    monkeypatch.setattr(engine, "pbo", lambda *args, **kwargs: (0.0, None))
    engine.save_verdict(engine.evaluate_gates(a, _config()))

    _run(engine.run_cpcv, strategy_id="c", position_fn=_clip)
    reloaded, config = engine.load_run(a.trial_id)
    assert reloaded.gates is None
    current = engine.evaluate_gates(reloaded, config).gates

    (snapshot,) = engine.load_verdicts(a.trial_id)
    assert snapshot.dsr is PASS
    assert snapshot.n_trials == 2
    assert current.dsr is FAIL
    assert current.n_trials == 3
