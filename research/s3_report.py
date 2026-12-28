"""Gates the saved S3 runs and says how S3 ends (ADR-063, ADR-068).

    python -m research.s3_report --bars <store>

It needs all ten runs that ``python -m research.s3_run run`` registers: S1 to S4
and the EMA benchmark on BTC and ETH. It trains nothing and registers nothing, but it
saves a dated verdict for each strategy run every time it runs (ADR-055).

This is the first place where any S3 score is shown. Verdicts count only at the
checkpoint and at the end (ADR-063). The checkpoint after S2 is done, and it said
to go on. With S4 run, all 8 trials are used, and this is the end of S3: either a
strategy passed and moves on to the last checks, or S3 stops.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import backtest.engine as engine
from backtest.engine import BacktestResult, evaluate_gates, load_run, save_verdict
from backtest.metrics import (
    drawdown_tuw,
    hhi_negative,
    hhi_positive,
    hhi_temporal,
    sharpe_lo,
)
from backtest.storage import load_ledger
from data.dollar_bars import load_bars
from research.s3_run import ASSETS, BACKTEST, STRATEGIES, prepare_events, strategy_id

__all__ = [
    "load_runs",
    "trade_stats",
    "advisory_stats",
    "by_year",
    "buy_and_hold",
    "decision",
    "main",
]

_BENCHMARK = "EMA"
_YEAR = pd.Timedelta(days=365.25)


def load_runs(asset: str) -> dict[str, BacktestResult]:
    """Return the newest saved CPCV run of S1 to S4 and EMA on ``asset``, made with
    today's settings.

    Raises
    ------
    ValueError
        If one of them has no such run.
    """
    records = load_ledger(engine.DEFAULT_LEDGER_PATH)
    runs = {}
    for name in (*STRATEGIES, _BENCHMARK):
        wanted = (asset, strategy_id(name), BACKTEST.config_hash(), "cpcv")
        found = [
            r for r in records
            if (r.asset, r.strategy_id, r.config_hash, r.mode) == wanted
        ]
        if not found:
            raise ValueError(
                f"load_runs: there is no saved run of {name} on {asset} with today's "
                f"settings."
            )
        newest = max(found, key=lambda record: record.created_at)
        runs[name], _ = load_run(newest.trial_id)
    return runs


def trade_stats(paths: pd.DataFrame) -> dict[str, float]:
    """Numbers per trade, over all paths together. A trade is an entry that is not
    0, and returns are net of costs.

    The break-even cost is the round-trip cost at which the average trade earns
    nothing (ADR-061).
    """
    returns = paths.to_numpy()
    trades = returns[returns != 0]
    mean = float(trades.mean())
    return {
        "trades per path": len(trades) / paths.shape[1],
        "winning trades": float((trades > 0).mean()),
        "net return per trade": mean,
        "break-even cost": mean + BACKTEST.round_trip_cost,
    }


def advisory_stats(paths: pd.DataFrame) -> dict[str, float]:
    """Medians over the paths of the ADR-039 metrics that only inform.

    None of these is a gate. The yearly Sharpe is rough, and it can be missing. A
    number that is missing for any path is missing here too.
    """
    span = paths.index[-1] - paths.index[0]
    events_per_year = len(paths) / (span / _YEAR)
    per_path = []
    for name in paths.columns:
        path = paths[name]
        drawdown, under_water = drawdown_tuw(path)
        per_path.append(
            {
                "yearly Sharpe (Lo)": sharpe_lo(path, events_per_year),
                "HHI of gains": hhi_positive(path),
                "HHI of losses": hhi_negative(path),
                "HHI over months": hhi_temporal(path.index[path != 0]),
                "worst drawdown": drawdown.max(),
                "longest years under water": under_water.max(),
            }
        )
    return {
        label: float(np.median([stats[label] for stats in per_path]))
        for label in per_path[0]
    }


def by_year(paths: pd.DataFrame) -> pd.DataFrame:
    """Trades per path and net return per trade, for each calendar year (UTC) in
    which any path has a trade."""
    traded = paths[(paths != 0).any(axis=1)]
    years = {
        year: trade_stats(rows) for year, rows in traded.groupby(traded.index.year)
    }
    return pd.DataFrame(years).T[["trades per path", "net return per trade"]]


def buy_and_hold(close: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Return of buying at ``start`` and selling at ``end``, net of one round
    trip."""
    return float(close[end] / close[start] - 1 - BACKTEST.round_trip_cost)


def decision(gated: dict[str, dict[str, BacktestResult]]) -> str:
    """How S3 ends, from the gated results by asset and name (ADR-063).

    Any of the four strategies can pass here. Only an exact ``pass`` passes; a
    provisional one does not.
    """
    passed = [
        f"{name} on {asset}"
        for asset, runs in gated.items()
        for name in STRATEGIES
        if runs[name].gates.verdict == "pass"
    ]
    if passed:
        return (
            f"PASS for {', '.join(passed)}. Next come the walk-forward check, the "
            f"synthetic comparison and the held-back data."
        )
    return (
        "STOP. All 8 trials are used without a pass, so S3 ends. The stages after it "
        "stay closed until a new ADR changes something real (ADR-063)."
    )


def _column(result: BacktestResult) -> dict:
    """One run's numbers by row label. The benchmark has no gates."""
    column = {"Sharpe per event": result.sharpe, "PSR": result.psr}
    gates = result.gates
    if gates is not None:
        column |= {
            "PSR gate": gates.psr.value,
            "DSR": gates.dsr_value,
            "DSR gate": gates.dsr.value,
            "PSR against EMA": gates.benchmark_psr,
            "EMA gate": gates.benchmark.value,
            "PBO (report only)": gates.pbo_value,
            "trials counted": gates.n_trials,
            "verdict": gates.verdict,
            "worst path's PSR": gates.psr_min_path,
        }
    return column | trade_stats(result.paths) | advisory_stats(result.paths)


def _cell(value) -> str:
    """Four decimals, except for text and counts; ``-`` when missing."""
    if pd.isna(value):
        return "-"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _section(
    asset: str, runs: dict[str, BacktestResult], events: pd.Series, close: pd.Series
) -> str:
    """The printout for one asset; ``events`` holds each event's end by start."""
    start, end = events.index[0], events.max()
    columns = {name: _column(result) for name, result in runs.items()}
    # A strategy has every row, in order; the benchmark lacks those on the gates.
    rows = list(next(iter(columns.values())))
    numbers = pd.DataFrame(columns, index=rows, dtype=object)
    years = pd.concat(
        {name: by_year(result.paths) for name, result in runs.items()}, axis=1
    ).sort_index()
    held = buy_and_hold(close, start, end)
    return "\n\n".join(
        [
            f"=== {asset}: {len(events)} events, {start:%Y-%m-%d} to {end:%Y-%m-%d}\n"
            f"{numbers.map(_cell).to_string()}",
            years.map(_cell).to_string(),
            f"buy and hold over the same dates, net: {held:.1%}",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    """The command; see the module docstring.

    Both assets are gated before anything is saved, and the verdicts are saved
    before anything is printed. An error leaves nothing saved and nothing printed.

    Raises
    ------
    ValueError
        If a run is missing, or if the bars give other events than the runs had.
    """
    parser = argparse.ArgumentParser(prog="python -m research.s3_report")
    parser.add_argument("--bars", type=Path, required=True, help="the bar store")
    args = parser.parse_args(argv)

    gated, sections = {}, []
    for asset in ASSETS:
        runs = load_runs(asset)
        bars = load_bars(asset, args.bars)
        events = prepare_events(bars).t1
        if not events.index.equals(runs[_BENCHMARK].paths.index):
            raise ValueError(
                f"main: these bars give other events on {asset} than its saved runs "
                f"had, so they are not the bars that were run."
            )
        for name in STRATEGIES:
            runs[name] = evaluate_gates(
                runs[name], BACKTEST, benchmark=runs[_BENCHMARK]
            )
        gated[asset] = runs
        sections.append(_section(asset, runs, events, bars["close"]))
    outcome = decision(gated)

    for runs in gated.values():
        for name in STRATEGIES:
            save_verdict(runs[name])
    print("\n\n".join(sections))
    print()
    print(
        "Drawdown and years under water assume the whole account on every trade, "
        "one after another."
    )
    print(f"Decision: {outcome}")


if __name__ == "__main__":
    main()
