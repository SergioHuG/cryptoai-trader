"""Acceptance tests for the asset on every trial and daily PBO (Phase 2,
task-15, ADR-058).

Every oracle below is fixed in docs/agent/specs/task-15.md. conftest.py
redirects backtest.engine.DEFAULT_LEDGER_PATH to a per-test tmp file.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import backtest.engine as engine
import backtest.ledger as ledger
import backtest.storage as storage
from backtest import metrics
from backtest.config import BacktestConfig

BTC, ETH = "BTC/USD", "ETH/USD"
PASS, FAIL = engine.GateState.PASS, engine.GateState.FAIL
UNAVAILABLE = engine.GateState.UNAVAILABLE

_ids = itertools.count()


# -- Records --------------------------------------------------------------------


def _series(events):
    """{"day hour:minute": return} in January 2026, UTC."""
    index = pd.DatetimeIndex([f"2026-01-{when}" for when in events], tz="UTC")
    return pd.Series(list(events.values()), index=index, dtype=float)


A = _series({"01 10:00": 0.01, "01 15:00": 0.02, "03 09:00": -0.01, "05 12:00": 0.04})
B = _series({"02 01:00": 0.03, "03 23:59": 0.01, "04 00:00": 0.02, "06 05:00": 0.05})


def _record(strategy_id, returns=A, **overrides):
    fields = dict(
        trial_id=f"t{next(_ids)}",
        config_hash="abc",
        created_at="2026-01-10",
        mode="cpcv",
        sharpe=1.0,
        n_bets=len(returns),
        returns=returns,
        strategy_id=strategy_id,
        asset=BTC,
    )
    return ledger.TrialRecord(**{**fields, **overrides})


def _days(first, last):
    return list(pd.date_range(f"2026-01-{first:02d}", f"2026-01-{last:02d}", freq="D"))


# -- Engine data: test_run_store.py's -------------------------------------------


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


def _data(shift="0h"):
    t0 = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
    t0 = t0 + pd.Timedelta(shift)
    X = pd.DataFrame({"f": np.arange(12, dtype=float)}, index=t0)
    y = pd.Series([1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1], index=t0)
    event_returns = pd.Series(
        [0.02, -0.01, 0.03, 0.05, -0.04, 0.01,
         0.02, -0.03, 0.04, -0.02, 0.03, 0.01],
        index=t0,
    )
    t1 = pd.Series(t0, index=t0)
    return X, y, event_returns, t1


def _run(run, shift="0h", **kwargs):
    return run(SignStub(), *_data(shift), _config(), **kwargs)


def _records():
    return storage.load_ledger(engine.DEFAULT_LEDGER_PATH)


# -- Identity and storage -------------------------------------------------------


def test_asset_round_trips_through_storage(tmp_path):
    store = tmp_path / "ledger.h5"
    named = _record("a")
    unnamed = ledger.TrialRecord(
        trial_id="unnamed",
        config_hash="abc",
        created_at="2026-01-10",
        mode="cpcv",
        sharpe=1.0,
        n_bets=len(A),
        returns=A,
    )
    assert unnamed.asset == ""

    for record in (named, unnamed):
        storage.append_trial(record, store)
    loaded = {record.trial_id: record.asset for record in storage.load_ledger(store)}
    assert loaded == {named.trial_id: BTC, "unnamed": ""}
    assert all(type(asset) is str for asset in loaded.values())


def test_same_strategy_on_two_assets_counts_twice():
    records = [
        _record("a", sharpe=100.0, created_at="2026-01-09"),
        _record("a", sharpe=1.0),
        _record("a", sharpe=3.0, asset=ETH),
    ]
    assert ledger.n_trials(records) == 2
    assert ledger.sr_variance(records) == pytest.approx(2.0)


# -- Daily matrix ---------------------------------------------------------------


def test_matrix_sums_returns_by_utc_day():
    matrix = ledger.assemble_matrix([_record("a"), _record("b", B)], min_overlap=4)
    assert list(matrix.index) == _days(2, 5)
    np.testing.assert_allclose(matrix["a:abc"], [0, -0.01, 0, 0.04], atol=1e-12)
    np.testing.assert_allclose(matrix["b:abc"], [0.03, 0.01, 0.02, 0], atol=1e-12)

    more = pd.concat([A, _series({"03 11:00": 0.05})]).sort_index()
    matrix = ledger.assemble_matrix([_record("a"), _record("b", more)], min_overlap=5)
    assert list(matrix.index) == _days(1, 5)
    np.testing.assert_allclose(matrix["a:abc"], [0.03, 0, -0.01, 0, 0.04], atol=1e-12)
    np.testing.assert_allclose(matrix["b:abc"], [0.03, 0, 0.04, 0, 0.04], atol=1e-12)


def test_matrix_day_ignores_the_index_timezone():
    local = B.tz_convert("America/Chicago")
    utc = ledger.assemble_matrix([_record("a"), _record("b", B)], min_overlap=4)
    mixed = ledger.assemble_matrix([_record("a"), _record("b", local)], min_overlap=4)
    pd.testing.assert_frame_equal(mixed, utc)


def test_matrix_needs_enough_common_days():
    late = _series({"20 01:00": 0.01, "21 01:00": 0.02})
    for other, min_overlap in ((B, 5), (late, 1)):
        with pytest.raises(ValueError, match="overlap"):
            ledger.assemble_matrix([_record("a"), _record("b", other)], min_overlap)


def test_matrix_rejects_mixed_assets():
    with pytest.raises(ValueError, match="one asset"):
        ledger.assemble_matrix([_record("a"), _record("a", asset=ETH)], min_overlap=1)


# -- PBO with flat trials -------------------------------------------------------


def test_pbo_flat_trial_scores_zero_out_of_sample():
    rows = [[0.02, 0.01, 0.01], [0.01, -0.01, -0.02], [0, 0.02, 0.01], [0, 0.01, -0.005]]
    value, lambdas = metrics.pbo(rows, n_partitions=2)
    np.testing.assert_allclose(lambdas, [np.log(1 / 3), 0], atol=1e-12)
    assert value == 1.0


def test_pbo_flat_trial_scores_zero_in_sample():
    rows = [[0, -0.01], [0, -0.02], [0.01, -0.01], [0.02, -0.03]]
    value, lambdas = metrics.pbo(rows, n_partitions=2)
    np.testing.assert_allclose(lambdas, [np.log(2), np.log(2)], atol=1e-12)
    assert value == 0.0


# -- Engine ---------------------------------------------------------------------


def test_runs_record_their_asset():
    for run in (engine.run_cpcv, engine.run_walk_forward):
        _run(run, asset=BTC)
        _run(run)
    pairs = sorted((record.mode, record.asset) for record in _records())
    assert pairs == [("cpcv", ""), ("cpcv", BTC), ("wf", ""), ("wf", BTC)]


def test_one_trial_per_asset_gates_without_pbo():
    btc = _run(engine.run_cpcv, strategy_id="a", asset=BTC)
    eth = _run(engine.run_cpcv, shift="400D", strategy_id="a", asset=ETH)
    for result in (btc, eth):
        gates = engine.evaluate_gates(result, _config()).gates
        assert gates.n_trials == 2
        assert gates.dsr in (PASS, FAIL)
        assert gates.dsr_value is not None
        assert gates.pbo is UNAVAILABLE
        assert gates.pbo_value is None
        assert gates.verdict.startswith("provisional_")


def test_pbo_uses_only_the_candidates_asset(monkeypatch):
    btc = _run(engine.run_cpcv, strategy_id="a", asset=BTC)
    _run(engine.run_cpcv, strategy_id="b", position_fn=_negate, asset=BTC)
    eth = _run(engine.run_cpcv, strategy_id="a", asset=ETH)
    _run(
        engine.run_cpcv, strategy_id="ema", position_fn=_clip, is_benchmark=True,
        asset=ETH,
    )
    matrices = []

    def recording_pbo(matrix, n_partitions):
        matrices.append(matrix)
        return metrics.pbo(matrix, n_partitions=n_partitions)

    monkeypatch.setattr(engine, "pbo", recording_pbo)
    records = _records()

    gates = engine.evaluate_gates(btc, _config()).gates
    assert gates.n_trials == 3
    assert gates.sr_variance == ledger.sr_variance(records)
    assert gates.pbo_value is not None
    (matrix,) = matrices
    btc_records = [record for record in records if record.asset == BTC]
    pd.testing.assert_frame_equal(
        matrix, ledger.assemble_matrix(btc_records, min_overlap=2)
    )

    gates = engine.evaluate_gates(eth, _config()).gates
    assert gates.n_trials == 3
    assert gates.pbo is UNAVAILABLE
    assert len(matrices) == 1


def test_trials_without_shared_events_still_gate():
    a = _run(engine.run_cpcv, strategy_id="a", asset=BTC)
    b = _run(
        engine.run_cpcv, shift="1h", strategy_id="b", position_fn=_negate, asset=BTC
    )
    assert a.paths.index.intersection(b.paths.index).empty
    assert engine.evaluate_gates(a, _config()).gates.pbo_value is not None
