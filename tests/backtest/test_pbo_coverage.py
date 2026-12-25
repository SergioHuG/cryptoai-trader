"""Acceptance tests for which trials PBO compares (Phase 2, task-16, ADR-059).

Every oracle below is fixed in docs/agent/specs/task-16.md. New names are
reached through the ``ledger`` and ``engine`` modules, never imported directly,
so a missing one fails its own test instead of breaking collection.

conftest.py redirects backtest.engine.DEFAULT_LEDGER_PATH to a per-test tmp
file.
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
UNAVAILABLE = engine.GateState.UNAVAILABLE

_ids = itertools.count()


# -- Records --------------------------------------------------------------------


def _at(day, hour=12):
    """Day 1 is 2026-01-01; other days run into the neighbouring months."""
    return pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(
        days=int(day) - 1, hours=hour
    )


def _span(first, last):
    """Two events only, at 12:00 UTC on the first and the last day."""
    return pd.Series([0.01, -0.02], index=pd.DatetimeIndex([_at(first), _at(last)]))


def _record(strategy_id, returns, **overrides):
    fields = dict(
        trial_id=f"t{next(_ids)}",
        config_hash="abc",
        created_at="2026-02-01",
        mode="cpcv",
        sharpe=1.0,
        n_bets=len(returns),
        returns=returns,
        strategy_id=strategy_id,
        asset=BTC,
    )
    return ledger.TrialRecord(**{**fields, **overrides})


def _compared(records, candidate):
    """trial_ids of the comparable trials."""
    return {r.trial_id for r in ledger.comparable_trials(records, candidate)}


def _trial_ids(*records):
    return {record.trial_id for record in records}


# -- Engine runs: test_run_store.py's data, 12 events from 2026-01-03 -----------


class SignStub(BaseEstimator):
    """No constructor parameters (clone-safe); predicts sign(sum of train y)."""

    def fit(self, X, y, sample_weight=None):
        self.side_ = float(np.sign(y.sum()))
        return self

    def predict(self, X):
        return np.full(len(X), self.side_)


def _negate(sides):
    return -sides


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


def _run(strategy_id, step="1D", **kwargs):
    """A registered BTC CPCV run whose 12 events are ``step`` apart."""
    t0 = pd.date_range("2026-01-03", periods=12, freq=step, tz="UTC")
    X = pd.DataFrame({"f": np.arange(12, dtype=float)}, index=t0)
    y = pd.Series([1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1], index=t0)
    event_returns = pd.Series(
        [0.02, -0.01, 0.03, 0.05, -0.04, 0.01,
         0.02, -0.03, 0.04, -0.02, 0.03, 0.01],
        index=t0,
    )
    return engine.run_cpcv(
        SignStub(), X, y, event_returns, pd.Series(t0, index=t0), _config(),
        strategy_id=strategy_id, asset=BTC, **kwargs,
    )


def _full_pair():
    return _run("a"), _run("b", position_fn=_negate)


def _gates(result):
    return engine.evaluate_gates(result, _config()).gates


def _record_matrices(monkeypatch):
    """Wrap engine.pbo so that it records each matrix it is given."""
    matrices = []

    def recording_pbo(matrix, n_partitions):
        matrices.append(matrix)
        return metrics.pbo(matrix, n_partitions=n_partitions)

    monkeypatch.setattr(engine, "pbo", recording_pbo)
    return matrices


# -- comparable_trials ----------------------------------------------------------


def test_trial_must_cover_three_quarters_of_the_candidates_days():
    candidate = _record("candidate", _span(11, 18))  # 8 days, so 6 are needed
    spans = [
        (11, 16), (11, 15), (5, 25), (13, 20), (14, 21), (9, 16), (8, 15), (25, 40)
    ]
    others = {span: _record(f"{span}", _span(*span)) for span in spans}
    kept = [others[span] for span in [(11, 16), (5, 25), (13, 20), (9, 16)]]
    assert _compared([candidate, *others.values()], candidate) == _trial_ids(
        candidate, *kept
    )

    candidate = _record("candidate", _span(11, 19))  # 9 days, so 7 are needed
    six, seven = _record("six", _span(11, 16)), _record("seven", _span(11, 17))
    assert _compared([candidate, six, seven], candidate) == _trial_ids(
        candidate, seven
    )


def test_coverage_counts_utc_days():
    candidate = _record("candidate", _span(1, 4))  # 4 days, so 3 are needed
    two_days = pd.Series([0.01, -0.02], index=pd.DatetimeIndex([_at(3, 5), _at(4)]))
    chicago = "America/Chicago"
    short = _record("short", two_days.tz_convert(chicago))
    enough = _record("enough", _span(2, 4).tz_convert(chicago))
    assert _compared([candidate, short, enough], candidate) == _trial_ids(
        candidate, enough
    )


def test_candidate_represents_itself():
    full = _record("a", _span(1, 20))
    short = _record("a", _span(1, 3), created_at="2026-02-02")
    b = _record("b", _span(1, 20))
    records = [full, short, b]
    assert _compared(records, full) == _trial_ids(full, b)
    assert _compared(records, short) == _trial_ids(short, b)
    assert _compared(records, b) == _trial_ids(b)


def test_other_assets_and_benchmarks_are_not_compared():
    returns = _span(1, 20)
    candidate = _record("a", returns)
    records = [
        candidate,
        _record("a", returns, asset=ETH),
        _record("b", returns, asset=ETH),
        _record("ema", returns, is_benchmark=True),
    ]
    assert _compared(records, candidate) == _trial_ids(candidate)


def test_trial_order_ignores_the_random_trial_ids():
    trials = [_record(name, _span(1, 20)) for name in "cab"]
    candidate = trials[0]
    for records in itertools.permutations(trials):
        compared = ledger.comparable_trials(list(records), candidate)
        assert [record.strategy_id for record in compared] == ["a", "b", "c"]
        matrix = ledger.assemble_matrix(list(records), min_overlap=20)
        assert list(matrix.columns) == ["a:abc", "b:abc", "c:abc"]


def test_comparable_trials_share_half_the_candidates_days():
    rng = np.random.default_rng(0)
    kept = 0
    for _ in range(100):
        candidate = _record("candidate", _span(1, 32))
        records = [candidate]
        for i in range(8):
            first = rng.integers(-15, 25)
            last = first + rng.integers(5, 60)
            records.append(_record(f"other{i}", _span(first, last)))
        trials = ledger.comparable_trials(records, candidate)
        kept += len(trials) - 1
        if len(trials) >= 2:
            ledger.assemble_matrix(trials, min_overlap=16)
    assert kept > 100


# -- evaluate_gates -------------------------------------------------------------


def test_short_trial_does_not_block_its_asset():
    a, b = _full_pair()
    before = _gates(a)
    short = _run("short", step="1h")
    after = _gates(a)

    assert after.pbo_value is not None
    assert after.pbo_value == before.pbo_value
    assert (before.pbo_trials, after.pbo_trials) == (2, 2)
    assert (before.n_trials, after.n_trials) == (2, 3)
    records = storage.load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert after.sr_variance == ledger.sr_variance(records)

    assert _gates(b).pbo_trials == 2
    with pytest.raises(ValueError, match="overlap"):
        _gates(short)


def test_short_trial_does_not_shrink_the_pbo_window(monkeypatch):
    a, _ = _full_pair()
    _run("short", step="8h")
    matrices = _record_matrices(monkeypatch)
    gates = _gates(a)
    (matrix,) = matrices
    assert matrix.shape == (12, 2)
    assert gates.pbo_trials == 2
    assert gates.n_trials == 3


def test_rerun_on_a_short_range_keeps_the_candidates_own_paths(monkeypatch):
    a, _ = _full_pair()
    matrices = _record_matrices(monkeypatch)
    before = _gates(a)
    _run("a", step="8h")
    after = _gates(a)

    first, second = matrices
    pd.testing.assert_frame_equal(second, first)
    assert after.pbo_value == before.pbo_value
    assert after.pbo_trials == 2
    assert after.n_trials == 2


def test_pbo_unavailable_without_a_comparable_trial():
    a = _run("a")
    _run("short", step="8h")
    gates = _gates(a)
    assert gates.pbo is UNAVAILABLE
    assert gates.pbo_value is None
    assert gates.pbo_trials == 1
    assert gates.n_trials == 2
    assert gates.dsr_value is not None
    assert gates.verdict.startswith("provisional_")


def test_pbo_trials_is_kept_in_a_snapshot():
    a, _ = _full_pair()
    gated = engine.evaluate_gates(a, _config())
    engine.save_verdict(gated)
    (snapshot,) = engine.load_verdicts(a.trial_id)
    assert snapshot == gated.gates
    assert snapshot.pbo_trials == 2
