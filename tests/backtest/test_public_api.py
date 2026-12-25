"""Acceptance tests for the backtest package's public API (Phase 2, task-10).

Every oracle below is fixed in docs/agent/specs/task-10.md. The package and its
owning modules are imported as modules, never ``from backtest import <name>``,
so a missing export fails its own test instead of breaking collection.

conftest.py redirects backtest.engine.DEFAULT_LEDGER_PATH to this test's
tmp_path; the ledger test proves the re-exported functions follow it.
"""
import ast
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import backtest
import backtest.config
import backtest.engine
import backtest.ledger
import backtest.storage

REPO_ROOT = Path(__file__).resolve().parents[2]

# Exported name -> owning module: the oracle for the first three tests.
OWNERS = {
    "BacktestConfig": backtest.config,
    "BacktestResult": backtest.engine,
    "GateResult": backtest.engine,
    "GateState": backtest.engine,
    "evaluate_gates": backtest.engine,
    "load_run": backtest.engine,
    "load_verdicts": backtest.engine,
    "run_cpcv": backtest.engine,
    "run_synthetic": backtest.engine,
    "run_walk_forward": backtest.engine,
    "save_verdict": backtest.engine,
    "TrialRecord": backtest.ledger,
    "append_trial": backtest.storage,
    "load_ledger": backtest.storage,
}

# Runs in a fresh interpreter; prints every forbidden module that got loaded.
IMPORT_PROBE = """
import sys
import backtest

backtest.run_cpcv
live = {"agents", "execution", "notifications", "database", "api"}
print(*[
    name for name in sorted(sys.modules)
    if name == "research.seam" or name.split(".")[0] in live
])
"""


# -- Fixture P (the task-09 Fixture G data) -------------------------------------


class SignStub(BaseEstimator):
    """No constructor parameters (clone-safe); predicts sign(sum of train y)."""

    def fit(self, X, y, sample_weight=None):
        self.side_ = float(np.sign(y.sum()))
        return self

    def predict(self, X):
        return np.full(len(X), self.side_)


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


def _file_state(path):
    """(exists, st_mtime_ns), with None for the mtime of a missing file."""
    return (True, path.stat().st_mtime_ns) if path.exists() else (False, None)


# -- Export list ----------------------------------------------------------------


def test_all_is_the_locked_export_list():
    assert len(backtest.__all__) == 14
    assert set(backtest.__all__) == set(OWNERS)


def test_exports_are_the_owning_module_objects():
    for name, owner in OWNERS.items():
        assert getattr(backtest, name) is getattr(owner, name), name


def test_nothing_else_is_public():
    public = {
        name
        for name, value in vars(backtest).items()
        if not name.startswith("_")
        and not (
            isinstance(value, types.ModuleType)
            and value.__name__.startswith("backtest.")
        )
    }
    assert public == set(OWNERS)


# -- Ledger redirect (Behavior §2) ----------------------------------------------


def test_package_run_follows_engine_ledger_redirect(tmp_path):
    ledger = tmp_path / "ledger.h5"
    assert backtest.engine.DEFAULT_LEDGER_PATH == ledger

    real_ledger = (
        Path(backtest.engine.__file__).resolve().parent / "results" / "ledger.h5"
    )
    before = _file_state(real_ledger)

    config = backtest.BacktestConfig(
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
    X, y, event_returns, t1 = _data()
    result = backtest.run_cpcv(
        SignStub(), X, y, event_returns, t1, config, strategy_id="a"
    )

    records = backtest.load_ledger(ledger)
    assert len(records) == 1
    record = records[0]
    assert isinstance(record, backtest.TrialRecord)
    assert record.trial_id == result.trial_id
    assert record.mode == "cpcv"
    assert record.strategy_id == "a"
    assert record.n_bets == 12
    assert record.sharpe == pytest.approx(0.1403737, abs=1e-6)

    gates = backtest.evaluate_gates(result, config).gates
    assert gates.dsr is backtest.GateState.UNAVAILABLE
    assert gates.pbo is backtest.GateState.UNAVAILABLE
    assert gates.benchmark is backtest.GateState.UNAVAILABLE
    assert gates.verdict.startswith("provisional_")

    assert _file_state(real_ledger) == before


# -- Import boundary (Behavior §4) ----------------------------------------------


def test_import_loads_no_seam_or_live_stack():
    child = subprocess.run(
        [sys.executable, "-c", IMPORT_PROBE],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == ""


def test_live_stack_does_not_import_backtest():
    files = [
        path
        for directory in ("agents", "execution")
        for path in sorted((REPO_ROOT / directory).rglob("*.py"))
    ]
    assert files

    hits = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            else:
                continue
            hits += [
                f"{path.relative_to(REPO_ROOT)}: {module}"
                for module in modules
                if module.split(".")[0] == "backtest"
            ]
    assert hits == []
