"""Acceptance tests for strategy 3 in the runner and the report (task-27,
ADR-067, ADR-068).

Every expected value is fixed in docs/agent/specs/task-27.md. All bars, events
and results are made up, and the ledger is always a temporary file.

Both modules are imported inside helpers, never at the top.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import backtest.engine as engine
from research.features.bar_features import build_features
from research.features.regime_features import build_regime_features


@pytest.fixture(autouse=True)
def _temporary_ledger(tmp_path, monkeypatch):
    """Runs register themselves, so without this a mistake here could write fake
    trials to the real ledger."""
    monkeypatch.setattr(engine, "DEFAULT_LEDGER_PATH", tmp_path / "ledger.h5")


BTC, ETH = "BTC/USD", "ETH/USD"
PRICE = ["ffd_price", "trend_1d", "trend_5d", "trend_20d", "vol_change"]
FLOW = ["flow_1d", "flow_5d", "vpin"]
REGIME = ["entropy", "sadf"]
COLUMNS = {"S1": PRICE, "S2": PRICE + FLOW, "S3": PRICE + FLOW + REGIME}


# -- Harness --------------------------------------------------------------------


def _runner():
    import research.s3_run

    return research.s3_run


def _bars(n=7600, seed=0):
    rng = np.random.default_rng(seed)
    dollars = rng.uniform(1, 3, n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    buy = dollars * rng.uniform(0, 1, n)
    index = pd.date_range(
        "2026-01-01 00:15", periods=n, freq="15min", tz="UTC", name="bar_end_ts"
    )
    return pd.DataFrame(
        {"close": close, "dollar_volume": dollars, "buy_dollar_volume": buy},
        index=index,
    )


def _short_window(monkeypatch):
    module = _runner()
    monkeypatch.setattr(module, "_START", pd.Timestamp("2026-01-20", tz="UTC"))
    monkeypatch.setattr(module, "_END", pd.Timestamp("2026-03-20", tz="UTC"))
    return module


def _small_events():
    """Three events with all ten features, and the benchmark's sides."""
    index = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    events = _runner().EventSet(
        features=pd.DataFrame(
            np.arange(30.0).reshape(3, 10), columns=COLUMNS["S3"], index=index
        ),
        up=pd.Series([1, 0, 1], index=index),
        returns=pd.Series([0.05, -0.02, 0.01], index=index),
        t1=pd.Series(index, index=index),
        weight=pd.Series([1.0, 2.0, 3.0], index=index),
    )
    return events, pd.Series([1, 0, 1], index=index, name="ema_side")


def _record_runs(monkeypatch):
    """Replace the engine; returns the list of runs it was asked for."""
    runs = []

    def stand_in(estimator, X, *args, strategy_id, asset, **kwargs):
        name = json.loads(strategy_id)["name"]
        runs.append((asset, name, type(estimator).__name__, list(X.columns)))
        return SimpleNamespace(trial_id=f"trial-{len(runs)}")

    monkeypatch.setattr(_runner(), "run_cpcv", stand_in)
    return runs


# -- The runner: events ---------------------------------------------------------


def test_events_carry_all_ten_features(monkeypatch):
    module = _short_window(monkeypatch)
    bars = _bars()
    events = module.prepare_events(bars)
    starts = events.t1.index
    assert list(events.features.columns) == PRICE + FLOW + REGIME

    known = bars[bars.index < module._END]
    assert len(known) < len(bars)
    pd.testing.assert_frame_equal(
        events.features[PRICE + FLOW], build_features(known).loc[starts],
        check_names=False,
    )
    pd.testing.assert_frame_equal(
        events.features[REGIME], build_regime_features(known["close"]).loc[starts],
        check_names=False,
    )


def test_missing_regime_feature_at_an_event_raises(monkeypatch):
    module = _short_window(monkeypatch)
    bars = _bars()
    regime = pd.DataFrame(0.0, columns=REGIME, index=bars.index)
    monkeypatch.setattr(
        module, "build_regime_features", lambda close: regime.loc[close.index]
    )
    fourth = module.prepare_events(bars).t1.index[3]
    regime.loc[fourth, "sadf"] = np.nan
    with pytest.raises(ValueError, match="warming up at 1 event"):
        module.prepare_events(bars)


# -- The runner: trials ---------------------------------------------------------


def test_strategy_3_is_a_new_trial_and_the_old_ids_stand():
    ids = {name: _runner().strategy_id(name) for name in ("S1", "S2", "S3", "EMA")}
    # The saved runs are found by these texts, so they must never change.
    digests = {
        name: hashlib.sha256(text.encode()).hexdigest()[:12]
        for name, text in ids.items()
        if name != "S3"
    }
    assert digests == {
        "S1": "abec78678342", "S2": "5e6dd54abef5", "EMA": "09e20d3d340b"
    }
    second, third = json.loads(ids["S2"]), json.loads(ids["S3"])
    assert third == {**second, "name": "S3", "features": PRICE + FLOW + REGIME}


def test_run_asset_runs_the_named_strategies_only(monkeypatch):
    module = _runner()
    events, sides = _small_events()
    runs = _record_runs(monkeypatch)

    results = module.run_asset(ETH, events, sides, ["S1", "S2", "S3", "EMA"])
    assert list(results) == ["S1", "S2", "S3", "EMA"]
    assert runs == [
        *((ETH, name, "LongCutoffForest", COLUMNS[name]) for name in COLUMNS),
        (ETH, "EMA", "EmaBenchmark", ["ema_side"]),
    ]
    assert [len(columns) for *_, columns in runs] == [5, 8, 10, 1]

    runs.clear()
    assert list(module.run_asset(ETH, events, sides, ["S3"])) == ["S3"]
    assert [name for _, name, *_ in runs] == ["S3"]


def test_only_limits_what_the_command_registers(monkeypatch, capsys):
    module = _runner()
    events, sides = _small_events()
    runs = _record_runs(monkeypatch)
    monkeypatch.setattr(module, "load_bars", lambda asset, store: None)
    monkeypatch.setattr(module, "prepare_events", lambda bars: events)
    monkeypatch.setattr(module, "benchmark_sides", lambda path, starts: sides)

    def command(*words):
        """What the command ran, and how many lines it printed."""
        runs.clear()
        module.main([*words, "--bars", "bars.h5", "--trades", "trades"])
        lines = capsys.readouterr().out.splitlines()
        return [(asset, name) for asset, name, *_ in runs], len(lines)

    names = ("S1", "S2", "S3", "EMA")
    everything = [(asset, name) for asset in (BTC, ETH) for name in names]
    assert command("run", "--only", *names) == (everything, 10)
    assert command("run", "--only", "S3") == ([(BTC, "S3"), (ETH, "S3")], 4)
    assert command("check", "--only", "S3") == ([], 2)
    with pytest.raises(SystemExit):
        command("run", "--only", "S5")
    assert runs == []
