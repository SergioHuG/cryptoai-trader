"""Acceptance tests for research.s3_run (task-23, ADR-062 to ADR-066).

Every expected value is fixed in docs/agent/specs/task-23.md. All bars and
trades are made up, and the ledger is always a temporary file.

The module is imported inside a helper, never at the top, so a missing module
fails each test on its own instead of breaking collection.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn

import backtest.engine as engine
from backtest.config import BacktestConfig
from backtest.storage import load_ledger
from data.dollar_bars import save_bars
from research.ema_benchmark import EmaBenchmark
from research.features.bar_features import build_features
from research.labels.config import LabelConfig
from research.models.forest import LongCutoffForest
from research.weights.config import WeightConfig
from research.weights.pipeline import build_sample_weights


@pytest.fixture(autouse=True)
def _temporary_ledger(tmp_path, monkeypatch):
    """Runs register themselves, so without this the tests would write fake
    trials to the real ledger."""
    monkeypatch.setattr(engine, "DEFAULT_LEDGER_PATH", tmp_path / "ledger.h5")


PRICE = ["ffd_price", "trend_1d", "trend_5d", "trend_20d", "vol_change"]
FLOW = ["flow_1d", "flow_5d", "vpin"]
REGIME = ["entropy", "sadf"]


# -- Harness --------------------------------------------------------------------


def _module():
    import research.s3_run

    return research.s3_run


def _utc(text):
    return pd.Timestamp(text, tz="UTC")


def _bars(n=8000, seed=0):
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


def _short_window(monkeypatch, end="2026-03-20", start="2026-01-20"):
    module = _module()
    monkeypatch.setattr(module, "_TRADES_START", _utc("2026-01-01"))
    monkeypatch.setattr(module, "_START", _utc(start))
    monkeypatch.setattr(module, "_END", _utc(end))
    return module


def _trade_file(path, bars):
    """One trade per bar, as Kraken writes them."""
    lines = ["timestamp,price,volume,type,order_type,misc,trade_id"]
    volume = bars["dollar_volume"] / bars["close"]
    seconds = bars.index.as_unit("ns").asi8 // 10**9
    rows = zip(seconds, bars["close"], volume)
    lines += [f"{t},{p},{v},b,l,,{i}" for i, (t, p, v) in enumerate(rows, start=1)]
    path.write_text("\n".join(lines) + "\n")


# -- Settings -------------------------------------------------------------------


def test_settings_are_the_approved_ones():
    module = _module()
    assert module.ASSETS == {"BTC/USD": "XBTUSD.csv", "ETH/USD": "ETHUSD.csv"}
    assert module.LABELS == LabelConfig(
        kappa=8, ewma_span=240, pt_mult=12, sl_mult=12, max_hp=240, min_ret=0.00325
    )
    assert module.WEIGHTS == WeightConfig(decay_c=1)
    assert module.BACKTEST == BacktestConfig(
        n_groups=10,
        n_test_groups=2,
        n_wf_splits=9,
        embargo_pct=0.01,
        n_sims=1000,
        seed=0,
        burn_in=100,
        pbo_partitions=16,
        psr_benchmark=0.0,
        gate_threshold=0.95,
        pbo_threshold=1.0,
        round_trip_cost=0.013,
        allow_short=False,
    )
    # 1 and 1.0 are equal but hash differently, so the hashes are pinned too.
    assert module.LABELS.config_hash() == "0a51f21ac935"
    assert module.WEIGHTS.config_hash() == "4e70a2dcce61"
    assert module.BACKTEST.config_hash() == "5bdad1c2ab5a"
    assert module.STRATEGIES == {
        "S1": PRICE, "S2": PRICE + FLOW, "S3": PRICE + FLOW + REGIME,
        "S4": PRICE + FLOW + REGIME,
    }
    assert module._MODEL.get_params() == LongCutoffForest().get_params()
    assert module._TRADES_START == _utc("2019-08-01")
    assert module._START == _utc("2020-01-01")
    assert module._END == _utc("2026-10-01")
    assert module.__all__ == [
        "ASSETS", "LABELS", "WEIGHTS", "BACKTEST", "STRATEGIES", "EventSet",
        "check_versions", "prepare_events", "benchmark_sides", "strategy_id",
        "run_asset", "main",
    ]


def test_versions_are_those_the_tests_run_on(monkeypatch):
    check_versions = _module().check_versions
    check_versions()
    pins = (Path(__file__).parents[2] / "scripts" / "test.sh").read_text()
    assert f"'pandas=={pd.__version__}'" in pins
    assert f"'scikit-learn=={sklearn.__version__}'" in pins
    for library in (pd, sklearn):
        with monkeypatch.context() as patch:
            patch.setattr(library, "__version__", "9.9.9")
            with pytest.raises(RuntimeError, match="9.9.9"):
                check_versions()


# -- Events ---------------------------------------------------------------------


def test_events_outside_the_window_or_in_the_crash_are_left_out(monkeypatch):
    module = _module()
    microsecond = pd.Timedelta(1, unit="us")
    window = _utc("2020-01-01")
    crash, calm = _utc("2021-02-22 14:15"), _utc("2021-02-22 15:00")
    starts = pd.DatetimeIndex([
        window - microsecond, window, crash - microsecond, crash,
        calm - microsecond, calm, _utc("2026-09-29"),
    ])
    ends = starts + pd.Timedelta(hours=6)
    labels = pd.DataFrame(
        {
            "ret": [0.01, 0.02, -0.03, 0.04, 0.05, -0.06, 0.07],
            "bin": [1, 1, -1, 1, 1, 0, 1],
            "t1": ends,
        },
        index=starts,
    )
    times = starts.union(ends).union([_utc("2026-09-30 12:00")])
    rng = np.random.default_rng(0)
    bars = pd.DataFrame(
        {"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.05, len(times))))},
        index=times,
    )
    features = pd.DataFrame(
        rng.normal(size=(len(times), 8)), columns=PRICE + FLOW, index=times
    )
    monkeypatch.setattr(
        module, "build_triple_barrier_labels", lambda close, config: labels
    )
    monkeypatch.setattr(module, "build_features", lambda bars: features)
    monkeypatch.setattr(module, "build_regime_features", lambda close: features[[]])

    events = module.prepare_events(bars)
    kept = starts[[1, 2, 5, 6]]
    for part in events:
        assert list(part.index) == list(kept)
    pd.testing.assert_frame_equal(events.features, features.loc[kept])
    assert events.up.tolist() == [1, 0, 0, 1]
    assert events.returns.tolist() == [0.02, -0.03, -0.06, 0.07]
    assert events.t1.tolist() == list(ends[[1, 2, 5, 6]])

    def weights(rows):
        config = WeightConfig(decay_c=1)
        return build_sample_weights(rows, bars["close"], config)["weight"]

    assert events.weight.tolist() == weights(labels.loc[kept]).tolist()
    # The events left out overlap those kept, so they would have changed these.
    assert events.weight.tolist() != weights(labels).loc[kept].tolist()


def test_nothing_after_the_window_is_used(monkeypatch):
    module = _short_window(monkeypatch)
    bars = _bars()
    cut = bars[bars.index < module._END]
    assert len(cut) < len(bars)

    events, expected = module.prepare_events(bars), module.prepare_events(cut)
    pd.testing.assert_frame_equal(events.features, expected.features)
    for name in ("up", "returns", "t1", "weight"):
        pd.testing.assert_series_equal(getattr(events, name), getattr(expected, name))
    assert len(events.t1) > 60
    assert events.t1.max() < module._END
    pd.testing.assert_frame_equal(
        events.features[PRICE + FLOW],
        build_features(cut).loc[events.t1.index],
        check_names=False,
    )


def test_bars_that_end_early_raise(monkeypatch):
    module = _short_window(monkeypatch)
    bars = _bars()
    module.prepare_events(bars[bars.index <= _utc("2026-03-19 00:00")])
    for early in (bars[bars.index <= _utc("2026-03-18 23:45")], bars.iloc[:0]):
        with pytest.raises(ValueError, match="last day"):
            module.prepare_events(early)


def test_event_during_warm_up_raises(monkeypatch):
    module = _short_window(monkeypatch, start="2026-01-01")
    with pytest.raises(ValueError, match="warming up"):
        module.prepare_events(_bars())


def test_benchmark_reads_the_trades_of_the_window(monkeypatch):
    module = _module()
    calls = []

    def stand_in(name):
        def call(*args):
            calls.append((name, *args))
            return f"from {name}"

        return call

    for name in ("read_trades", "build_candles", "ema_side"):
        monkeypatch.setattr(module, name, stand_in(name))
    assert module.benchmark_sides("XBTUSD.csv", "events") == "from ema_side"
    assert calls == [
        ("read_trades", "XBTUSD.csv", _utc("2019-08-01"), _utc("2026-10-01")),
        ("build_candles", "from read_trades"),
        ("ema_side", "from build_candles", "events"),
    ]


# -- Trials ---------------------------------------------------------------------


def test_strategy_id_names_everything_that_makes_a_trial(monkeypatch):
    module = _module()
    ids = {name: module.strategy_id(name) for name in ("S1", "S2", "EMA")}
    common = {
        "labels": "0a51f21ac935",
        "events": "2020-01-01 until 2026-10-01, without 2021-02-22 14:15 to 15:00",
    }
    model = {
        "LongCutoffForest": {
            "n_estimators": 500, "min_samples_leaf": 25, "max_samples": 0.35,
            "cutoff": 0.75, "random_state": 0,
        }
    }
    trained = {**common, "model": model, "weights": "4e70a2dcce61"}
    assert json.loads(ids["S1"]) == {"name": "S1", "features": PRICE, **trained}
    assert json.loads(ids["S2"]) == {"name": "S2", "features": PRICE + FLOW, **trained}
    assert json.loads(ids["EMA"]) == {"name": "EMA", **common}

    monkeypatch.setattr(module, "_MODEL", LongCutoffForest(cutoff=0.8))
    for name in ("S1", "S2"):
        assert module.strategy_id(name) != ids[name]


def test_engine_gets_returns_before_costs(monkeypatch):
    module = _module()
    index = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    events = module.EventSet(
        features=pd.DataFrame(
            np.arange(24.0).reshape(3, 8), columns=PRICE + FLOW, index=index
        ),
        up=pd.Series([1, 0, 1], index=index),
        returns=pd.Series([0.05, -0.02, 0.01], index=index),
        t1=pd.Series(index, index=index),
        weight=pd.Series([1.0, 2.0, 3.0], index=index),
    )
    sides = pd.Series([1, 0, -1], index=index, name="ema_side")
    calls = []

    def stand_in(*args, **kwargs):
        calls.append((args, kwargs))
        return f"result {len(calls)}"

    monkeypatch.setattr(module, "run_cpcv", stand_in)
    results = module.run_asset("ETH/USD", events, sides, ["S1", "S2", "EMA"])
    assert results == {"S1": "result 1", "S2": "result 2", "EMA": "result 3"}
    assert list(results) == ["S1", "S2", "EMA"]

    inputs = (events.features[PRICE], events.features[PRICE + FLOW], sides.to_frame())
    for (args, kwargs), name, X in zip(calls, results, inputs, strict=True):
        estimator, got_X, *rest = args
        if name == "EMA":
            assert isinstance(estimator, EmaBenchmark)
        else:
            assert estimator is module._MODEL
        pd.testing.assert_frame_equal(got_X, X)
        for got, expected in zip(
            rest, (events.up, events.returns, events.t1, module.BACKTEST), strict=True
        ):
            assert got is expected
        assert kwargs.pop("sample_weight") is events.weight
        assert kwargs == {
            "strategy_id": module.strategy_id(name),
            "is_benchmark": name == "EMA",
            "asset": "ETH/USD",
        }


# -- The two commands -----------------------------------------------------------


def test_check_saves_nothing_and_run_saves_six_trials(tmp_path, monkeypatch, capsys):
    module = _short_window(monkeypatch)
    monkeypatch.setattr(
        module, "_MODEL", LongCutoffForest(n_estimators=15, min_samples_leaf=5)
    )
    store, trades = tmp_path / "bars.h5", tmp_path / "trades"
    trades.mkdir()
    count = {}
    for seed, (asset, file_name) in enumerate(module.ASSETS.items()):
        bars = _bars(seed=seed)
        save_bars(bars, asset, store)
        _trade_file(trades / file_name, bars)
        count[asset] = len(module.prepare_events(bars).t1)
    assert count["BTC/USD"] != count["ETH/USD"]

    opened = []
    real_read_trades = module.read_trades

    def recording(path, *args):
        opened.append(Path(path).name)
        return real_read_trades(path, *args)

    monkeypatch.setattr(module, "read_trades", recording)
    paths = ["--bars", str(store), "--trades", str(trades)]
    ledger = engine.DEFAULT_LEDGER_PATH

    module.main(["check", *paths])
    assert opened == ["XBTUSD.csv", "ETHUSD.csv"]
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 2
    for line, (asset, events) in zip(printed, count.items(), strict=True):
        assert asset in line and str(events) in line
    assert not ledger.exists()
    assert not (ledger.parent / "backtest.h5").exists()

    module.main(["run", "--only", "S1", "S2", "EMA", *paths])
    printed = capsys.readouterr().out.splitlines()
    records = load_ledger(ledger)
    assert all(record.mode == "cpcv" for record in records)
    got = {
        (record.asset, json.loads(record.strategy_id)["name"]): record
        for record in records
    }
    assert len(records) == len(got) == 6
    assert set(got) == {(a, name) for a in count for name in ("S1", "S2", "EMA")}
    for (asset, name), record in got.items():
        assert record.n_bets == count[asset]
        assert record.is_benchmark == (name == "EMA")
    # Two lines on the events, then one per trial and nothing else.
    assert len(printed) == 8
    for record in records:
        assert sum(record.trial_id in line for line in printed[2:]) == 1

    candidate, config = engine.load_run(got["ETH/USD", "S2"].trial_id)
    benchmark, _ = engine.load_run(got["ETH/USD", "EMA"].trial_id)
    gates = engine.evaluate_gates(candidate, config, benchmark=benchmark).gates
    assert gates.n_trials == 4


def test_wrong_version_stops_before_any_trial(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setattr(sklearn, "__version__", "9.9.9")
    missing = str(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="9.9.9"):
        module.main(["run", "--bars", missing, "--trades", missing])
    assert not engine.DEFAULT_LEDGER_PATH.exists()
