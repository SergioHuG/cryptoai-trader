"""Acceptance tests for strategy 4 in the runner and the report (task-28,
ADR-068).

Every expected value is fixed in docs/agent/specs/task-28.md. All events and
results are made up, and the ledger is always a temporary file.

Both modules are imported inside helpers, never at the top.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import backtest.engine as engine
from backtest.storage import load_ledger
from research.models.filtered import FilteredForest
from research.models.forest import LongCutoffForest


@pytest.fixture(autouse=True)
def _temporary_ledger(tmp_path, monkeypatch):
    """Runs register themselves, so without this the tests would write fake
    trials to the real ledger."""
    monkeypatch.setattr(engine, "DEFAULT_LEDGER_PATH", tmp_path / "ledger.h5")


BTC, ETH = "BTC/USD", "ETH/USD"
PRICE = ["ffd_price", "trend_1d", "trend_5d", "trend_20d", "vol_change"]
FLOW = ["flow_1d", "flow_5d", "vpin"]
REGIME = ["entropy", "sadf"]
ALL = PRICE + FLOW + REGIME
BASES = {BTC: PRICE, ETH: PRICE + FLOW}     # S1 and S2, fixed in ADR-068
NAMES = ["S1", "S2", "S3", "S4", "EMA"]


# -- Harness --------------------------------------------------------------------


def _runner():
    import research.s3_run

    return research.s3_run


def _report():
    import research.s3_report

    return research.s3_report


def _events(n=400, seed=0):
    """Events where ``entropy`` says when ``trend_1d`` works, and the
    benchmark's sides. Neither base sees ``entropy``."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    features = pd.DataFrame(rng.normal(size=(n, 10)), columns=ALL, index=index)
    signal = features["trend_1d"] * (features["entropy"] > 0)
    up = (signal + rng.normal(0, 0.7, n) > 0).astype(int)
    events = _runner().EventSet(
        features=features,
        up=up,
        returns=pd.Series(np.where(up == 1, 0.05, -0.05), index=index),
        t1=pd.Series(index + pd.Timedelta(hours=6), index=index),
        weight=pd.Series(rng.uniform(0.2, 2, n), index=index),
    )
    return events, pd.Series(1, index=index, name="ema_side")


def _record_runs(monkeypatch):
    """Replace the engine; returns the list of runs it was asked for."""
    runs = []

    def stand_in(estimator, X, *args, strategy_id, asset, **kwargs):
        runs.append((asset, json.loads(strategy_id)["name"], estimator, X))
        return SimpleNamespace(trial_id=f"trial-{len(runs)}")

    monkeypatch.setattr(_runner(), "run_cpcv", stand_in)
    return runs


def _gated(verdicts):
    """Results by asset and name; every verdict is ``fail`` unless given."""
    return {
        asset: {
            name: SimpleNamespace(
                psr=0.97,
                gates=None if name == "EMA" else SimpleNamespace(
                    verdict=verdicts.get((name, asset), "fail")
                ),
            )
            for name in NAMES
        }
        for asset in (BTC, ETH)
    }


# -- Settings -------------------------------------------------------------------


def test_each_asset_filters_the_base_in_adr_068():
    module = _runner()
    assert module.STRATEGIES["S4"] == ALL
    assert list(module._FILTERED) == list(module.ASSETS) == [BTC, ETH]
    for asset, model in module._FILTERED.items():
        assert isinstance(model, FilteredForest)
        assert model.get_params() == FilteredForest(BASES[asset]).get_params()


def test_strategy_4_is_a_new_trial_and_the_old_ids_stand(monkeypatch):
    module = _runner()
    ids = {name: module.strategy_id(name) for name in NAMES}
    # The saved runs are found by these texts, so they must never change.
    digests = {
        name: hashlib.sha256(text.encode()).hexdigest()[:12]
        for name, text in ids.items()
        if name != "S4"
    }
    assert digests == {
        "S1": "abec78678342",
        "S2": "5e6dd54abef5",
        "S3": "d31769903952",
        "EMA": "09e20d3d340b",
    }

    settings = {
        "n_estimators": 500, "min_samples_leaf": 25, "max_samples": 0.35,
        "cutoff": 0.75, "filter_cutoff": 0.5, "random_state": 0,
    }
    models = {
        asset: {"FilteredForest": {"base_features": base, **settings}}
        for asset, base in BASES.items()
    }
    third, fourth = json.loads(ids["S3"]), json.loads(ids["S4"])
    assert fourth == {**third, "name": "S4", "model": models}

    other = {**module._FILTERED, ETH: FilteredForest(PRICE)}
    monkeypatch.setattr(module, "_FILTERED", other)
    assert module.strategy_id("S4") != ids["S4"]
    assert module.strategy_id("S3") == ids["S3"]


# -- The runner -----------------------------------------------------------------


def test_run_asset_picks_the_model_by_asset(monkeypatch):
    module = _runner()
    events, sides = _events(n=5)
    runs = _record_runs(monkeypatch)
    for asset in (BTC, ETH):
        runs.clear()
        assert list(module.run_asset(asset, events, sides)) == NAMES
        assert [(at, name) for at, name, *_ in runs] == [(asset, n) for n in NAMES]
        used = {name: (model, X) for _, name, model, X in runs}
        for name in ("S1", "S2", "S3"):
            assert used[name][0] is module._MODEL
        model, X = used["S4"]
        assert model is module._FILTERED[asset]
        assert model.base_features == BASES[asset]
        pd.testing.assert_frame_equal(X, events.features)


def test_the_command_can_run_strategy_4_alone(monkeypatch, capsys):
    module = _runner()
    events, sides = _events(n=5)
    runs = _record_runs(monkeypatch)
    monkeypatch.setattr(module, "load_bars", lambda asset, store: None)
    monkeypatch.setattr(module, "prepare_events", lambda bars: events)
    monkeypatch.setattr(module, "benchmark_sides", lambda path, starts: sides)
    paths = ["--bars", "bars.h5", "--trades", "trades"]

    module.main(["run", *paths])
    assert [(asset, name) for asset, name, *_ in runs] == [
        (asset, name) for asset in (BTC, ETH) for name in NAMES
    ]
    assert len(capsys.readouterr().out.splitlines()) == 12

    runs.clear()
    module.main(["run", "--only", "S4", *paths])
    assert [(asset, name) for asset, name, *_ in runs] == [(BTC, "S4"), (ETH, "S4")]
    assert len(capsys.readouterr().out.splitlines()) == 4


def test_strategy_4_takes_some_of_its_bases_trades(monkeypatch):
    module = _runner()
    small = {"n_estimators": 40, "min_samples_leaf": 5}
    monkeypatch.setattr(module, "_MODEL", LongCutoffForest(**small))
    monkeypatch.setattr(
        module, "_FILTERED",
        {asset: FilteredForest(base, **small) for asset, base in BASES.items()},
    )
    events, sides = _events()
    for asset, base in ((BTC, "S1"), (ETH, "S2")):
        results = module.run_asset(asset, events, sides, [base, "S4"])
        first = results[base].paths.to_numpy() != 0
        both = results["S4"].paths.to_numpy() != 0
        assert not (both & ~first).any()
        kept = both.sum(axis=0) / first.sum(axis=0)
        assert (kept > 0.2).all() and (kept < 0.8).all()

    records = load_ledger(engine.DEFAULT_LEDGER_PATH)
    assert sorted(
        (record.asset, json.loads(record.strategy_id)["name"]) for record in records
    ) == [(BTC, "S1"), (BTC, "S4"), (ETH, "S2"), (ETH, "S4")]


# -- The report -----------------------------------------------------------------


def test_decision_at_the_end_of_s3():
    decision = _report().decision

    text = decision(_gated({("S4", ETH): "provisional_pass"}))
    assert text.startswith("STOP")
    assert "ADR-063" in text
    assert BTC not in text and ETH not in text

    text = decision(
        _gated({("S4", ETH): "pass", ("S2", ETH): "provisional_pass"})
    )
    assert text.startswith("PASS")
    assert "S4 on ETH/USD" in text.split(".")[0]
    assert BTC not in text and "S2" not in text

    text = decision(_gated({("S4", BTC): "pass", ("S2", ETH): "pass"}))
    assert text.startswith("PASS")
    assert "S4 on BTC/USD, S2 on ETH/USD" in text.split(".")[0]
