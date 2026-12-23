"""Backtest package: the AFML statistical evaluation layer (ADR-029).

One import point for running a backtest, gating it and reading the trial
ledger. Exported names by group:

  * Configuration: ``BacktestConfig``.
  * Runs: ``run_walk_forward``, ``run_cpcv``, ``run_synthetic``, all returning
    ``BacktestResult``.
  * Gates: ``evaluate_gates``, ``GateResult``, ``GateState``.
  * Run store: ``load_run``, ``save_verdict``, ``load_verdicts``. A loaded run
    has no gates; ``evaluate_gates`` gives the current verdict.
  * Trial ledger: ``TrialRecord``, ``append_trial``, ``load_ledger``.

Statistics (Sharpe, PSR, DSR, PBO) are imported from ``backtest.metrics`` and
are not re-exported here.

The default ledger path is ``backtest.engine.DEFAULT_LEDGER_PATH``. It is
deliberately not re-exported: the engine reads its own global at call time, so
a copy on this package would not follow a redirect of that global, and patching
the copy would leave runs writing to the real, git-tracked ledger.

``append_trial`` and ``load_ledger`` take the store path explicitly.
``run_walk_forward`` and ``run_cpcv`` register their own trials by default, so
``append_trial`` is not needed after them.
"""

from backtest.config import BacktestConfig
from backtest.engine import (
    BacktestResult,
    GateResult,
    GateState,
    evaluate_gates,
    load_run,
    load_verdicts,
    run_cpcv,
    run_synthetic,
    run_walk_forward,
    save_verdict,
)
from backtest.ledger import TrialRecord
from backtest.storage import append_trial, load_ledger

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "run_walk_forward",
    "run_cpcv",
    "run_synthetic",
    "evaluate_gates",
    "load_run",
    "save_verdict",
    "load_verdicts",
    "GateResult",
    "GateState",
    "TrialRecord",
    "append_trial",
    "load_ledger",
]
