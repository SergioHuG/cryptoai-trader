"""Shared fixtures for tests/backtest (task-09).

Every ``run_walk_forward`` / ``run_cpcv`` call registers a trial by default
(ADR-037). The frozen task-07/08 tests call them without ``register_trial``,
so without this redirect every test run would append fake trials to the real
ledger at ``backtest/results/ledger.h5``. ``raising=False`` keeps this fixture
harmless before ``DEFAULT_LEDGER_PATH`` exists.
"""
import pytest

import backtest.engine


@pytest.fixture(autouse=True)
def _redirect_default_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(
        backtest.engine, "DEFAULT_LEDGER_PATH", tmp_path / "ledger.h5", raising=False
    )
