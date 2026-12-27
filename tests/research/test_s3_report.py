"""Acceptance tests for research.s3_report (task-24, ADR-039, ADR-061, ADR-063).

Every expected value is fixed in docs/agent/specs/task-24.md. All runs and bars
are made up, and the ledger and run store are always temporary files.

The module is imported inside a helper, never at the top, so a missing module
fails each test on its own instead of breaking collection.
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import backtest.engine as engine
from backtest import metrics
from backtest.engine import evaluate_gates, load_verdicts, run_cpcv, run_walk_forward
from backtest.storage import load_ledger
from data.dollar_bars import save_bars
from research.ema_benchmark import EmaBenchmark
from research.s3_run import BACKTEST, EventSet, strategy_id


@pytest.fixture(autouse=True)
def _temporary_ledger(tmp_path, monkeypatch):
    """The run store sits next to the ledger, so this covers the verdicts too.
    Without it the tests would save fake trials and verdicts for real."""
    monkeypatch.setattr(engine, "DEFAULT_LEDGER_PATH", tmp_path / "ledger.h5")


BTC, ETH = "BTC/USD", "ETH/USD"
NAMES = ["S1", "S2", "EMA"]


# -- Harness --------------------------------------------------------------------


def _module():
    import research.s3_report

    return research.s3_report


def _utc(times):
    return pd.DatetimeIndex(times, tz="UTC")


def _events(n=100, seed=0, drift=0.0):
    index = pd.date_range("2026-01-01", periods=n, freq="6D", tz="UTC")
    returns = pd.Series(np.random.default_rng(seed).normal(drift, 0.05, n), index=index)
    return EventSet(
        features=pd.DataFrame(index=index),
        up=(returns > 0).astype(int),
        returns=returns,
        t1=pd.Series(index + pd.Timedelta(hours=6), index=index),
        weight=pd.Series(1.0, index=index),
    )


def _run(asset, name, events, seed=0, share=0.5, runner=run_cpcv, **changed):
    """Register a cheap run that trades about ``share`` of the events."""
    index = events.t1.index
    side = np.random.default_rng(seed).random(len(index)) < share
    settings = {
        "sample_weight": events.weight,
        "strategy_id": strategy_id(name),
        "is_benchmark": name == "EMA",
        "asset": asset,
        **changed,
    }
    return runner(
        EmaBenchmark(),
        pd.DataFrame({"ema_side": side.astype(int)}, index=index),
        events.up, events.returns, events.t1, BACKTEST, **settings,
    )


def _six_runs():
    """BTC's two strategies pass every gate, ETH's two fail."""
    events = {BTC: _events(seed=1, drift=0.05), ETH: _events(seed=2, drift=0.02)}
    shares = {"S1": 0.8, "S2": 0.8, "EMA": 0.1}
    runs = {
        asset: {
            name: _run(asset, name, events[asset], seed=seed, share=share)
            for seed, (name, share) in enumerate(shares.items())
        }
        for asset in events
    }
    return events, runs


def _saved_bars(tmp_path, monkeypatch, events):
    """A store with a rising close at every event start and end, and a stand-in
    for prepare_events that knows each asset by its first close."""
    store = tmp_path / "bars.h5"
    known, closes = {}, {}
    for (asset, part), first in zip(events.items(), (100.0, 1000.0)):
        times = part.t1.index.union(pd.DatetimeIndex(part.t1))
        close = pd.Series(np.linspace(first, 1.5 * first, len(times)), index=times)
        save_bars(close.rename("close").to_frame(), asset, store)
        known[first], closes[asset] = part, close
    monkeypatch.setattr(
        _module(), "prepare_events", lambda bars: known[bars["close"].iloc[0]]
    )
    return store, closes


def _cell(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _row(section, label, cells):
    """The cells of the one line that starts with ``label``."""
    rows = [
        line[len(label):].split()
        for line in section.splitlines()
        if line.startswith(label)
    ]
    (found,) = [row for row in rows if len(row) == cells]
    return found


# -- Saved runs -----------------------------------------------------------------


def test_newest_run_of_todays_settings_is_loaded():
    events = _events()
    for name in NAMES:
        _run(BTC, name, events, seed=1)
    newest = {name: _run(BTC, name, events, seed=2) for name in NAMES}
    _run(ETH, "S1", events)
    _run(BTC, "S1", events, strategy_id="another strategy")
    _run(BTC, "S1", events, runner=run_walk_forward)

    runs = _module().load_runs(BTC)
    assert list(runs) == NAMES
    for name in NAMES:
        assert runs[name].trial_id == newest[name].trial_id
        pd.testing.assert_frame_equal(
            runs[name].paths, newest[name].paths, check_freq=False
        )


def test_missing_run_raises(monkeypatch):
    module = _module()
    events = _events()
    _run(BTC, "S1", events)
    _run(BTC, "EMA", events)
    with pytest.raises(ValueError, match="S2 on BTC/USD"):
        module.load_runs(BTC)
    _run(BTC, "S2", events)
    module.load_runs(BTC)

    cheaper = dataclasses.replace(BACKTEST, round_trip_cost=0.01)
    monkeypatch.setattr(module, "BACKTEST", cheaper)
    with pytest.raises(ValueError, match="S1 on BTC/USD"):
        module.load_runs(BTC)


# -- The numbers ----------------------------------------------------------------


def test_trade_stats_worked_by_hand():
    paths = pd.DataFrame(
        [[0.05, 0.01], [0, -0.02], [-0.03, 0], [0, 0]],
        index=pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC"),
    )
    stats = _module().trade_stats(paths)
    assert list(stats) == [
        "trades per path", "winning trades", "net return per trade", "break-even cost"
    ]
    assert list(stats.values()) == pytest.approx([2, 0.5, 0.0025, 0.0155], abs=1e-12)


def test_advisory_stats_worked_by_hand():
    index = _utc(["2025-01-01 00:00", "2025-07-02 15:00", "2026-01-01 06:00"])
    paths = pd.DataFrame(
        [[0.1, 0.1, 0.1], [-0.5, -0.2, -0.1], [0.1, 0.1, 0.1]], index=index
    )
    stats = _module().advisory_stats(paths)
    assert list(stats) == [
        "yearly Sharpe (Lo)", "HHI of gains", "HHI of losses", "HHI over months",
        "worst drawdown", "longest years under water",
    ]
    assert stats["worst drawdown"] == pytest.approx(0.2, abs=1e-12)
    assert stats["longest years under water"] == pytest.approx(1.0, abs=1e-12)
    assert stats["HHI over months"] == pytest.approx(0, abs=1e-12)
    assert math.isnan(stats["HHI of gains"])
    assert math.isnan(stats["HHI of losses"])


def test_advisory_stats_are_medians_of_the_metrics():
    rng = np.random.default_rng(0)
    index = pd.date_range("2024-01-01", periods=300, freq="3D", tz="UTC")
    returns = rng.normal(0.005, 0.05, (300, 3)) * (rng.random((300, 3)) < 0.3)
    returns[:, 0] = np.abs(returns[:, 0])
    paths = pd.DataFrame(returns, index=index)
    per_year = 300 / (299 * 3 / 365.25)

    def median(metric):
        return np.median([metric(paths[path]) for path in paths])

    stats = _module().advisory_stats(paths)
    assert math.isnan(stats.pop("HHI of losses"))
    assert stats == pytest.approx(
        {
            "yearly Sharpe (Lo)": median(lambda p: metrics.sharpe_lo(p, per_year)),
            "HHI of gains": median(metrics.hhi_positive),
            "HHI over months": median(lambda p: metrics.hhi_temporal(p.index[p != 0])),
            "worst drawdown": median(lambda p: metrics.drawdown_tuw(p)[0].max()),
            "longest years under water": median(
                lambda p: metrics.drawdown_tuw(p)[1].max()
            ),
        },
        rel=1e-12,
    )


def test_by_year_worked_by_hand():
    paths = pd.DataFrame(
        [[0.1, 0], [0.2, 0.3], [0, 0], [-0.1, 0]],
        index=_utc(["2024-12-31 23:59", "2025-01-01", "2025-06-01", "2026-01-01"]),
    )
    years = _module().by_year(paths)
    assert list(years.columns) == ["trades per path", "net return per trade"]
    assert years.index.tolist() == [2024, 2025, 2026]
    np.testing.assert_allclose(
        years.to_numpy(), [[0.5, 0.1], [1, 0.25], [0.5, -0.1]], atol=1e-12
    )


def test_buy_and_hold_pays_one_round_trip():
    index = pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")
    close = pd.Series([100.0, 90, 150, 10], index=index)
    got = _module().buy_and_hold(close, index[0], index[2])
    assert got == pytest.approx(0.487, abs=1e-12)


def test_checkpoint_follows_adr_063():
    module = _module()
    assert module.CHECKPOINT_PSR == 0.80

    def text(*trials):
        return module.checkpoint({
            f"trial-{i}": SimpleNamespace(psr=psr, gates=SimpleNamespace(verdict=verdict))
            for i, (psr, verdict) in enumerate(trials, start=1)
        })

    stop = text((0.7999, "fail"), (0.1, "fail"))
    assert stop.startswith("STOP")
    assert "trial-" not in stop

    go_on = text((0.80, "fail"), (0.1, "fail"), (0.9, "provisional_pass"))
    assert go_on.startswith("CONTINUE")
    assert "trial-1, trial-3" in go_on
    assert "trial-2" not in go_on

    passed = text((0.85, "fail"), (0.96, "pass"))
    assert passed.startswith("PASS")
    assert "trial-2" in passed.split(".")[0]
    assert "trial-1" not in passed


# -- The command ----------------------------------------------------------------


def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
    module = _module()
    events, runs = _six_runs()
    store, closes = _saved_bars(tmp_path, monkeypatch, events)
    module.main(["--bars", str(store)])
    printed = capsys.readouterr().out
    _, *sections = printed.split("=== ")

    assert len(sections) == 2
    for section, asset in zip(sections, (BTC, ETH), strict=True):
        gated = {
            name: evaluate_gates(runs[asset][name], BACKTEST, benchmark=runs[asset]["EMA"])
            for name in ("S1", "S2")
        }
        gated["EMA"] = runs[asset]["EMA"]
        assert section.startswith(f"{asset}: 100 events, 2026-01-01 to 2027-08-18\n")
        assert next(
            line.split() for line in section.splitlines() if "EMA" in line
        ) == NAMES

        def gate(read):
            return [
                "-" if gated[name].gates is None else _cell(read(gated[name].gates))
                for name in NAMES
            ]

        def stat(function):
            stats = [function(gated[name].paths) for name in NAMES]
            return {label: [_cell(s[label]) for s in stats] for label in stats[0]}

        expected = {
            "Sharpe per event": [_cell(gated[name].sharpe) for name in NAMES],
            "PSR": [_cell(gated[name].psr) for name in NAMES],
            "PSR gate": gate(lambda g: g.psr.value),
            "DSR": gate(lambda g: g.dsr_value),
            "DSR gate": gate(lambda g: g.dsr.value),
            "PSR against EMA": gate(lambda g: g.benchmark_psr),
            "EMA gate": gate(lambda g: g.benchmark.value),
            "PBO (report only)": gate(lambda g: g.pbo_value),
            "trials counted": ["4", "4", "-"],
            "verdict": gate(lambda g: g.verdict),
            "worst path's PSR": gate(lambda g: g.psr_min_path),
            **stat(module.trade_stats),
            **stat(module.advisory_stats),
        }
        for label, cells in expected.items():
            assert _row(section, label, 3) == cells, label
        lines = section.splitlines()
        order = [
            next(i for i, line in enumerate(lines)
                 if line.startswith(label) and line[len(label):].split() == cells)
            for label, cells in expected.items()
        ]
        assert order == list(range(order[0], order[0] + len(expected)))

        years = [module.by_year(gated[name].paths) for name in NAMES]
        for year in (2026, 2027):
            cells = []
            for table in years:
                row = table.loc[year] if year in table.index else [None, None]
                cells += [_cell(value) for value in row]
            assert _row(section, str(year), 6) == cells

        close = closes[asset]
        held = close.iloc[-1] / close.iloc[0] - 1 - 0.013
        line = f"buy and hold over the same dates, net: {held:.1%}"
        assert line in section.splitlines()

        for name in ("S1", "S2"):
            (saved,) = load_verdicts(gated[name].trial_id)
            assert dataclasses.replace(
                saved, evaluated_at=gated[name].gates.evaluated_at
            ) == gated[name].gates
        with pytest.raises(KeyError):
            load_verdicts(gated["EMA"].trial_id)
        verdict = "pass" if asset == BTC else "fail"
        assert expected["verdict"] == [verdict, verdict, "-"]

    assert len(load_ledger(engine.DEFAULT_LEDGER_PATH)) == 6
    warning, decision = printed.splitlines()[-2:]
    assert warning == (
        "Drawdown and years under water assume the whole account on every trade, "
        "one after another."
    )
    assert decision.startswith("Checkpoint: PASS")
    named = decision.split(".")[0]
    assert "S1 on BTC/USD" in named and "S2 on BTC/USD" in named
    assert ETH not in named


def test_other_bars_than_the_runs_raise(tmp_path, monkeypatch, capsys):
    events, runs = _six_runs()
    events[ETH] = EventSet(*(part.iloc[:-1] for part in events[ETH]))
    store, _ = _saved_bars(tmp_path, monkeypatch, events)
    with pytest.raises(ValueError, match="ETH/USD"):
        _module().main(["--bars", str(store)])
    assert capsys.readouterr().out == ""
    for asset in runs:
        for run in runs[asset].values():
            with pytest.raises(KeyError):
                load_verdicts(run.trial_id)
