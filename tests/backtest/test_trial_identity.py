"""Acceptance tests for trial identity and the benchmark tag (Phase 2, task-12).

Every oracle below is the design-time value fixed in docs/agent/specs/task-12.md.
Records share config_hash "abc123def456" and, unless a test says otherwise,
mode="cpcv", created_at="2026-01-01" and returns [0.01, -0.02, 0.03, 0.01] on
four daily UTC timestamps from 2026-01-01. Trials are deduped by
(strategy_id, config_hash); CPCV outranks walk-forward ("wf"), then latest wins;
benchmark records are excluded from every reduction.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from backtest.ledger import TrialRecord, assemble_matrix, n_trials, sr_variance
from backtest.storage import append_trial, load_ledger

CONFIG_HASH = "abc123def456"
BASE_RETURNS = [0.01, -0.02, 0.03, 0.01]

_ids = itertools.count()


def _returns(values=BASE_RETURNS):
    return pd.Series(
        values, index=pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")
    )


def _record(
    sharpe=0.5,
    created_at="2026-01-01",
    mode="cpcv",
    returns=None,
    **identity,
):
    if returns is None:
        returns = _returns()
    return TrialRecord(
        trial_id=f"t{next(_ids)}",
        config_hash=CONFIG_HASH,
        created_at=created_at,
        mode=mode,
        sharpe=sharpe,
        n_bets=len(returns),
        returns=returns,
        **identity,
    )


def test_identity_fields_default_to_unnamed_candidate():
    rec = _record()
    assert rec.strategy_id == ""
    assert rec.is_benchmark is False


def test_strategies_sharing_a_config_count_separately():
    records = [_record(sharpe=float(i), strategy_id=f"s{i}") for i in range(1, 6)]
    assert n_trials(records) == 5
    assert sr_variance(records) == pytest.approx(2.5)


def test_rerun_of_same_strategy_and_config_keeps_latest():
    old = _record(sharpe=100.0, created_at="2026-01-01", strategy_id="a")
    new = _record(sharpe=1.0, created_at="2026-01-02", strategy_id="a")
    other = _record(sharpe=3.0, strategy_id="b")
    for records in ([old, new, other], [new, old, other]):
        assert n_trials(records) == 2
        assert sr_variance(records) == pytest.approx(2.0)


def test_cpcv_outranks_later_walk_forward():
    cpcv = _record(sharpe=1.0, created_at="2026-01-01", mode="cpcv", strategy_id="a")
    wf = _record(sharpe=100.0, created_at="2026-01-02", mode="wf", strategy_id="a")
    other = _record(sharpe=3.0, strategy_id="b")
    for records in ([cpcv, wf, other], [wf, cpcv, other]):
        assert n_trials(records) == 2
        assert sr_variance(records) == pytest.approx(2.0)


def test_walk_forward_only_strategy_still_counts():
    records = [
        _record(sharpe=100.0, created_at="2026-01-01", mode="wf", strategy_id="a"),
        _record(sharpe=1.0, created_at="2026-01-02", mode="wf", strategy_id="a"),
        _record(sharpe=3.0, mode="cpcv", strategy_id="b"),
    ]
    assert n_trials(records) == 2
    assert sr_variance(records) == pytest.approx(2.0)


def test_benchmarks_excluded_from_every_reduction():
    records = [
        _record(sharpe=1.0, strategy_id="a"),
        _record(sharpe=3.0, strategy_id="b"),
        _record(sharpe=50.0, strategy_id="ema", is_benchmark=True),
        _record(
            sharpe=70.0, created_at="2026-06-01", strategy_id="a", is_benchmark=True
        ),
    ]
    assert n_trials(records) == 2
    assert sr_variance(records) == pytest.approx(2.0)
    matrix = assemble_matrix(records, min_overlap=1)
    assert set(matrix.columns) == {f"a:{CONFIG_HASH}", f"b:{CONFIG_HASH}"}


def test_benchmark_only_ledger_has_zero_trials():
    records = [_record(strategy_id="ema", is_benchmark=True)]
    assert n_trials(records) == 0
    with pytest.raises(ValueError, match="need >= 2"):
        sr_variance(records)
    with pytest.raises(ValueError, match="need >= 2"):
        assemble_matrix(records, min_overlap=1)


def test_matrix_columns_labelled_by_strategy_and_config():
    unnamed = _record()
    doubled = _record(
        strategy_id="a", returns=_returns([2 * v for v in BASE_RETURNS])
    )
    matrix = assemble_matrix([unnamed, doubled], min_overlap=4)
    assert matrix.shape == (4, 2)
    assert set(matrix.columns) == {CONFIG_HASH, f"a:{CONFIG_HASH}"}
    np.testing.assert_allclose(
        matrix[CONFIG_HASH].to_numpy(), [0.01, -0.02, 0.03, 0.01], atol=1e-12
    )
    np.testing.assert_allclose(
        matrix[f"a:{CONFIG_HASH}"].to_numpy(), [0.02, -0.04, 0.06, 0.02], atol=1e-12
    )


def test_identity_round_trips_through_storage(tmp_path):
    store = tmp_path / "ledger.h5"
    written = [
        _record(sharpe=1.0, strategy_id="RF(max_depth=5) on ['f']"),
        _record(sharpe=2.0, strategy_id="ema", is_benchmark=True),
        _record(sharpe=3.0),
    ]
    for rec in written:
        append_trial(rec, store)
    loaded = load_ledger(store)
    by_id = {rec.trial_id: rec for rec in loaded}
    assert len(loaded) == 3
    for rec in written:
        got = by_id[rec.trial_id]
        assert got.strategy_id == rec.strategy_id
        assert got.is_benchmark == rec.is_benchmark
        assert type(got.strategy_id) is str
        assert type(got.is_benchmark) is bool
    assert n_trials(loaded) == 2
