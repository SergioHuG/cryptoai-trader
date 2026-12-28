"""Runs the S3 strategies and their benchmark on BTC and ETH (ADR-063).

    python -m research.s3_run check --bars <store> --trades <folder>
    python -m research.s3_run run   --bars <store> --trades <folder>

Add ``--only S4`` to run some of S1, S2, S3, S4 and EMA instead of all five.
Preparing takes about four times as long unless ``OPENBLAS_NUM_THREADS=1`` is set
in the environment, because of SADF (ADR-067).

``check`` prepares the events and the benchmark of both assets and stops there.
``run`` does the same and then REGISTERS REAL TRIALS in the tracked ledger. Only
Sergio runs it, never an agent.

Every setting is fixed here in writing before any run (ADR-062 to ADR-066). They
are not arguments: any changed setting is a new trial. The strategies are S1
(price), S2 (S1 plus order flow), S3 (S2 plus entropy and SADF) and S4. In S4 a
second model, which sees all ten features, filters the trades of S1 on BTC and of
S2 on ETH (ADR-068).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import sklearn

from backtest.config import BacktestConfig
from backtest.engine import BacktestResult, run_cpcv
from data.dollar_bars import load_bars
from data.kraken_trades import read_trades
from research.ema_benchmark import EmaBenchmark, build_candles, ema_side
from research.features.bar_features import (
    FLOW_FEATURES,
    PRICE_FEATURES,
    build_features,
)
from research.features.regime_features import REGIME_FEATURES, build_regime_features
from research.labels.config import LabelConfig
from research.labels.pipeline import build_triple_barrier_labels
from research.models.filtered import FilteredForest
from research.models.forest import LongCutoffForest
from research.weights.config import WeightConfig
from research.weights.pipeline import build_sample_weights

__all__ = [
    "ASSETS",
    "LABELS",
    "WEIGHTS",
    "BACKTEST",
    "STRATEGIES",
    "EventSet",
    "check_versions",
    "prepare_events",
    "benchmark_sides",
    "strategy_id",
    "run_asset",
    "main",
]

ASSETS = {"BTC/USD": "XBTUSD.csv", "ETH/USD": "ETHUSD.csv"}     # asset -> Kraken's file name

# 1 and 1.0 give different hashes, so the numbers are typed as approved.
LABELS = LabelConfig(                                           # ADR-062
    kappa=8, ewma_span=240, pt_mult=12, sl_mult=12, max_hp=240, min_ret=0.00325
)
WEIGHTS = WeightConfig(decay_c=1)                               # ADR-065
BACKTEST = BacktestConfig(                                      # ADR-066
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
STRATEGIES = {
    "S1": PRICE_FEATURES,
    "S2": PRICE_FEATURES + FLOW_FEATURES,
    "S3": PRICE_FEATURES + FLOW_FEATURES + REGIME_FEATURES,     # ADR-067
    "S4": PRICE_FEATURES + FLOW_FEATURES + REGIME_FEATURES,     # ADR-068
}

_MODEL = LongCutoffForest()                                     # ADR-065

# S4 filters the strategy that did best on each asset (ADR-068, 2026-12-28).
_FILTER = "S4"
_BASES = {"BTC/USD": "S1", "ETH/USD": "S2"}
_FILTERED = {asset: FilteredForest(STRATEGIES[base]) for asset, base in _BASES.items()}

_BENCHMARK = "EMA"
_NAMES = (*STRATEGIES, _BENCHMARK)

_TRADES_START = pd.Timestamp("2019-08-01", tz="UTC")
_START = pd.Timestamp("2020-01-01", tz="UTC")
_END = pd.Timestamp("2026-10-01", tz="UTC")                     # not included

# The crash of February 2021: no event starts in it (ADR-062, note of 2026-12-26).
_CRASH_START = pd.Timestamp("2021-02-22 14:15", tz="UTC")
_CRASH_END = pd.Timestamp("2021-02-22 15:00", tz="UTC")         # not included

# The versions pinned in scripts/test.sh. Another one can change the trades.
_PANDAS = "2.3.3"
_SKLEARN = "1.9.0"


class EventSet(NamedTuple):
    """Five parts on the same index, the events' start times."""

    features: pd.DataFrame       # all ten features
    up: pd.Series                # 1 if the label is up, else 0
    returns: pd.Series           # event returns BEFORE costs
    t1: pd.Series                # end of each event
    weight: pd.Series


def check_versions() -> None:
    """Raise RuntimeError unless pandas and scikit-learn are the versions the
    tests run on."""
    found = (pd.__version__, sklearn.__version__)
    if found != (_PANDAS, _SKLEARN):
        raise RuntimeError(
            f"check_versions: S3 needs pandas {_PANDAS} and scikit-learn "
            f"{_SKLEARN}, found pandas {found[0]} and scikit-learn {found[1]}."
        )


def prepare_events(bars: pd.DataFrame) -> EventSet:
    """Turn one asset's dollar bars into the events the strategies trade.

    Bars from ``_END`` on are dropped before anything is computed: those months
    are held back (ADR-060). Events must start in the window and not in the crash
    of February 2021; one that starts earlier and is still open then stays.

    Weights come from the kept events only, so an event that is not trained on
    cannot make others look less unique. Returns are before costs: the engine
    takes those off (ADR-061).

    Raises
    ------
    ValueError
        If the bars end more than a day before ``_END``, or if a feature is
        missing at an event.
    """
    bars = bars[bars.index < _END]
    if bars.empty or bars.index[-1] < _END - pd.Timedelta(days=1):
        raise ValueError(
            f"prepare_events: the bars must reach the last day before {_END}, but "
            f"{'there are none' if bars.empty else f'end at {bars.index[-1]}'}."
        )
    close = bars["close"]
    labels = build_triple_barrier_labels(close, LABELS)
    start = labels.index
    in_crash = (start >= _CRASH_START) & (start < _CRASH_END)
    labels = labels[(start >= _START) & ~in_crash]

    features = pd.concat([build_features(bars), build_regime_features(close)], axis=1)
    features = features.loc[labels.index]
    if features.isna().any(axis=None):
        raise ValueError(
            f"prepare_events: features are still warming up at "
            f"{int(features.isna().any(axis=1).sum())} event(s) after {_START}, so "
            f"the bars start too late."
        )
    return EventSet(
        features=features,
        up=(labels["bin"] == 1).astype(int),
        returns=labels["ret"],
        t1=labels["t1"],
        weight=build_sample_weights(labels, close, WEIGHTS)["weight"],
    )


def benchmark_sides(trade_file: str | Path, events: pd.DatetimeIndex) -> pd.Series:
    """The EMA benchmark's side at each event, from one of Kraken's trade files
    (ADR-050)."""
    candles = build_candles(read_trades(trade_file, _TRADES_START, _END))
    return ema_side(candles, events)


def strategy_id(name: str) -> str:
    """A JSON text naming everything that makes ``name`` a trial of its own.

    The engine's default would miss a change in labels, weights or model settings
    (ADR-054, ADR-062, ADR-065). S4's text names the models of both assets,
    because its base differs between them (ADR-068).
    """
    parts = {
        "name": name,
        "labels": LABELS.config_hash(),
        "events": (
            f"{_START:%Y-%m-%d} until {_END:%Y-%m-%d}, without "
            f"{_CRASH_START:%Y-%m-%d %H:%M} to {_CRASH_END:%H:%M}"
        ),
    }
    if name in STRATEGIES:
        parts["features"] = STRATEGIES[name]
        if name == _FILTER:
            parts["model"] = {asset: _settings(m) for asset, m in _FILTERED.items()}
        else:
            parts["model"] = _settings(_MODEL)
        parts["weights"] = WEIGHTS.config_hash()
    return json.dumps(parts)


def _settings(model) -> dict:
    return {type(model).__name__: model.get_params()}


def run_asset(
    asset: str, events: EventSet, sides: pd.Series, names=_NAMES
) -> dict[str, BacktestResult]:
    """Run the strategies in ``names`` on one asset, in that order; return the
    results by name. The default is S1 to S4 and the EMA benchmark. S4 uses the
    asset's own filtered model.

    EVERY CALL REGISTERS REAL TRIALS in the tracked ledger. Running the same thing
    again adds a record but not a trial (ADR-054). A strategy that fails because
    it never trades leaves no record, yet it still uses a trial and must be noted
    by hand (ADR-063).
    """
    results = {}
    for name in names:
        if name == _BENCHMARK:
            estimator, X = EmaBenchmark(), sides.to_frame()
        else:
            estimator = _FILTERED[asset] if name == _FILTER else _MODEL
            X = events.features[STRATEGIES[name]]
        results[name] = run_cpcv(
            estimator,
            X,
            events.up,
            events.returns,
            events.t1,
            BACKTEST,
            sample_weight=events.weight,
            strategy_id=strategy_id(name),
            is_benchmark=name == _BENCHMARK,
            asset=asset,
        )
    return results


def main(argv: list[str] | None = None) -> None:
    """The ``check`` and ``run`` commands; see the module docstring.

    Both assets are prepared before anything is registered. No score is printed:
    verdicts count only at the checkpoint (ADR-063).
    """
    parser = argparse.ArgumentParser(prog="python -m research.s3_run")
    parser.add_argument(
        "mode",
        choices=["check", "run"],
        help="check: prepare both assets and stop. run: also REGISTER REAL TRIALS.",
    )
    parser.add_argument("--bars", type=Path, required=True, help="the bar store")
    parser.add_argument(
        "--trades", type=Path, required=True, help="the folder with Kraken's files"
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=_NAMES,
        default=_NAMES,
        help="what to run (default: all of them)",
    )
    args = parser.parse_args(argv)
    check_versions()

    prepared = {}
    for asset, file_name in ASSETS.items():
        events = prepare_events(load_bars(asset, args.bars))
        starts = events.t1.index
        prepared[asset] = events, benchmark_sides(args.trades / file_name, starts)
        print(f"{asset}: {len(starts)} events, first {starts[0]}, last {starts[-1]}")
    if args.mode == "check":
        return

    for asset, (events, sides) in prepared.items():
        for name, result in run_asset(asset, events, sides, args.only).items():
            print(f"{asset} {name}: trial {result.trial_id}")


if __name__ == "__main__":
    main()
