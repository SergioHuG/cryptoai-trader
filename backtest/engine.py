"""Backtest engine -- shared fit/predict seam, walk-forward, CPCV, synthetic
null, trial registration, gates and the run store (Phase 2, task-07 through
task-09, and task-13).

Built additively (DEC-2): this file holds the result types,
the single ``_fit_predict_returns`` seam every evaluation mode routes through
(Q14), the anchored walk-forward entry point (task-07), the CPCV entry
point ``run_cpcv`` (task-08), and in task-09 trial registration on both,
the ``run_synthetic`` O-U null and ``evaluate_gates`` (PSR / DSR / PBO /
must-beat-benchmark).

Task-13 adds the run store (ADR-055): every registered run is saved by
trial_id in ``backtest.h5``, next to the ledger in use, and ``load_run``
rebuilds it with ``gates=None``. DSR and PBO change as the ledger grows, so the
current verdict always comes from ``evaluate_gates``; ``save_verdict`` and
``load_verdicts`` keep dated snapshots, which are history.

Flagged AFML divergences (both deliberate, see backtest/CLAUDE.md):
  * per-fold ``sklearn.base.clone`` instead of ``cv_score``'s re-fit posture;
  * ``predict()`` only -- never ``predict_proba`` (signed-unit primary, Q4).
"""
import itertools
import uuid
from dataclasses import asdict, dataclass, fields, replace
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone

from research.validation.purge import _purge_embargo  # private, deliberate (Q6)
from research.validation.cv import MyPipeline  # public (Q14)
from research.validation.cpcv import CombinatorialPurgedKFold  # public (Q5)
from backtest.config import BacktestConfig
from backtest.ledger import (
    TrialRecord,
    assemble_matrix,
    comparable_trials,
    n_trials,
    sr_variance,
)
from backtest.metrics import deflated_sharpe, overlap_inflation, pbo, psr, sharpe
from backtest.paths import reconstruct_paths
from backtest.storage import (
    append_run,
    append_trial,
    append_verdict,
    load_ledger,
    load_run_entry,
    load_verdict_entries,
)
from backtest.synthetic import fit_ou, simulate

__all__ = [
    "GateState",
    "GateResult",
    "BacktestResult",
    "run_walk_forward",
    "run_cpcv",
    "run_synthetic",
    "evaluate_gates",
    "load_run",
    "save_verdict",
    "load_verdicts",
    "DEFAULT_LEDGER_PATH",
]

# Repo-relative trial ledger, tracked in git (ADR-053). Read at call time,
# never bound as a parameter default, so callers and tests can redirect it.
DEFAULT_LEDGER_PATH = Path(__file__).resolve().parent / "results" / "ledger.h5"

# The GateResult fields holding a GateState, stored by value in a snapshot.
_STATE_FIELDS = ("psr", "dsr", "pbo", "benchmark")


class GateState(Enum):
    """Tri-state hard-gate outcome (Q13). Defined here; populated in task-09."""

    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class GateResult:
    """Assembled hard-gate verdict (Q13). Shape fixed here; populated in task-09."""

    psr: GateState
    dsr: GateState
    pbo: GateState
    verdict: str
    benchmark: GateState | None = None      # None = not assembled; UNAVAILABLE = computed
    psr_min_path: float | None = None       # reported only, never gates
    dsr_value: float | None = None          # median per-path DSR
    pbo_value: float | None = None
    benchmark_psr: float | None = None      # median paired PSR against the benchmark
    n_trials: int | None = None             # N when the gates were assembled
    sr_variance: float | None = None        # V when the gates were assembled
    benchmark_trial_id: str | None = None
    evaluated_at: pd.Timestamp | None = None
    pbo_trials: int | None = None           # trials PBO compared, candidate included


@dataclass(frozen=True)
class BacktestResult:
    """Public verdict object returned by every run_* entry point.

    Type identity is fixed in task-07. task-08 and task-09 may ADD fields, but
    every added field must be optional with a default so task-07 construction
    sites and tests never break.

    paths holds returns net of trading costs, after the long-only switch
    (ADR-061), so every number derived from them is net too.

    inflation holds one overlap factor per path, in column order (ADR-057),
    and psr already uses it. It is None for run_synthetic, whose simulated
    returns have no labels.
    """

    config_hash: str
    created_at: pd.Timestamp
    paths: pd.DataFrame
    sharpe: float
    psr: float
    gates: GateResult | None
    trial_id: str | None = None             # None = not registered
    null_percentile: float | None = None    # run_synthetic only
    inflation: tuple[float, ...] | None = None    # one overlap factor per path; None for run_synthetic


def _check_aligned(X: pd.DataFrame, **others) -> None:
    """Fail loud unless every non-None Series' index exactly equals X.index
    (same labels, same order) -- Behavior §1."""
    for name, obj in others.items():
        if obj is not None and not obj.index.equals(X.index):
            raise ValueError(
                f"{name}.index must exactly equal X.index (same labels, same "
                f"order); got a misaligned {name}."
            )


def _fit_predict_returns(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    train_pos,
    test_pos,
    position_fn: Callable,
    sample_weight: pd.Series | None = None,
    round_trip_cost: float = 0.0,
    allow_short: bool = True,
) -> pd.Series:
    """Clone the estimator, fit on train_pos, predict on test_pos, and return the
    net bet returns over test_pos as a Series indexed by the test events' t0.

    In this order (ADR-061): position_fn maps predictions to positions; when
    allow_short is false, every negative position becomes zero; the return is
    position * event_return - abs(position) * round_trip_cost. A flat position
    and a blocked short therefore cost nothing.

    The two settings default to no cost and shorts on only because frozen tests
    call this private function directly. The run functions always pass both from
    BacktestConfig, where they are required."""
    _check_aligned(
        X, y=y, event_returns=event_returns, sample_weight=sample_weight
    )
    pipe = MyPipeline([("clf", clone(estimator))])
    train_weight = None if sample_weight is None else sample_weight.iloc[train_pos]
    pipe.fit(X.iloc[train_pos], y.iloc[train_pos], sample_weight=train_weight)
    sides = pipe.predict(X.iloc[test_pos])
    positions = np.asarray(position_fn(sides), dtype=float)
    if not allow_short:
        positions = np.maximum(positions, 0.0)
    gross = positions * event_returns.iloc[test_pos].to_numpy(dtype=float)
    return pd.Series(
        gross - np.abs(positions) * round_trip_cost,
        index=X.index[test_pos],
        name="bet_return",
    )


def _default_position_fn(sides):
    """Signed-unit primary (Q4): predicted side in {-1, 0, +1} is used directly
    as the position, unchanged."""
    return sides


def _path_inflation(paths: pd.DataFrame, t1: pd.Series) -> tuple[float, ...]:
    """One overlap factor per path, in column order (ADR-057). t1 is selected
    by the paths index: walk-forward paths cover only the test events."""
    events = t1.loc[paths.index]
    return tuple(overlap_inflation(paths[j], events) for j in paths.columns)


def _ledger_in_use(ledger_path: Path | None) -> Path:
    """ledger_path when given, else DEFAULT_LEDGER_PATH read at call time."""
    return ledger_path if ledger_path is not None else DEFAULT_LEDGER_PATH


def _run_store(ledger_path: Path | None) -> Path:
    """The run store: backtest.h5 beside the ledger in use (ADR-055)."""
    return _ledger_in_use(ledger_path).parent / "backtest.h5"


def _register_trial(
    result: BacktestResult,
    mode: str,
    estimator,
    X: pd.DataFrame,
    config: "BacktestConfig",
    register_trial: bool,
    strategy_id: str | None,
    is_benchmark: bool,
    ledger_path: Path | None,
    asset: str,
) -> BacktestResult:
    """Append one TrialRecord for a real-data run (ADR-037) and return the
    result with its trial_id; return it unchanged when register_trial is false.

    The run itself (paths, sharpe, psr, inflation, config) is then saved to the
    run store under the same trial_id (ADR-055). The ledger is written first and a failed
    run save propagates, so a failed save never hides a trial (ADR-037).

    strategy_id defaults to ``f"{estimator!r} on {list(X.columns)}"``. That
    fallback cannot see changes to labels, sample weights or position_fn, so
    callers must pass an explicit strategy_id whenever those vary between
    runs of the same estimator and features. A trial's identity is
    (asset, strategy_id, config_hash) (ADR-058)."""
    if register_trial:
        trial_id = uuid.uuid4().hex
        append_trial(
            TrialRecord(
                trial_id=trial_id,
                config_hash=result.config_hash,
                created_at=result.created_at,
                mode=mode,
                sharpe=result.sharpe,
                n_bets=len(result.paths),
                returns=result.paths.mean(axis=1),
                strategy_id=(
                    strategy_id if strategy_id is not None
                    else f"{estimator!r} on {list(X.columns)}"
                ),
                is_benchmark=is_benchmark,
                asset=asset,
            ),
            _ledger_in_use(ledger_path),
        )
        append_run(
            trial_id,
            result.paths,
            {
                "created_at": result.created_at.isoformat(),
                "sharpe": result.sharpe,
                "psr": result.psr,
                "inflation": result.inflation,
                "config": asdict(config),
            },
            _run_store(ledger_path),
        )
        result = replace(result, trial_id=trial_id)
    return result


def run_walk_forward(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    t1: pd.Series,
    config: "BacktestConfig",
    position_fn: Callable | None = None,
    sample_weight: pd.Series | None = None,
    register_trial: bool = True,
    strategy_id: str | None = None,
    is_benchmark: bool = False,
    ledger_path: Path | None = None,
    asset: str = "",
) -> BacktestResult:
    """Anchored, past-only walk-forward over config.n_wf_splits test blocks.
    t1 holds each event's end time, indexed by t0 exactly like X (as cv_score
    takes it: an explicit, required Series, never derived or defaulted).
    Returns a thin BacktestResult: dense single-column paths, the single-path
    sharpe and psr scalars, config_hash, created_at, and gates=None.

    The path is net of config.round_trip_cost, with shorts blocked when
    config.allow_short is false (ADR-061).

    psr uses the path's overlap factor, computed from its returns and the t1 of
    the same test events and returned as the one-element inflation (ADR-057).

    When register_trial is true (the default), one "wf" TrialRecord is
    appended to ledger_path (DEFAULT_LEDGER_PATH when None) and the returned
    result carries its trial_id; see _register_trial for strategy_id.

    asset is the traded symbol, recorded on the trial (ADR-058). Use the same
    string as the data layer, such as "BTC/USD": a blank or misspelled asset
    puts the trial in a separate group for PBO."""
    _check_aligned(
        X, y=y, event_returns=event_returns, t1=t1, sample_weight=sample_weight
    )
    if position_fn is None:
        position_fn = _default_position_fn

    # n_wf_splits + 1 contiguous groups; group 0 is the train-only seed (§3).
    groups = np.array_split(np.arange(len(X)), config.n_wf_splits + 1)

    pieces = []
    for split, test_pos in enumerate(groups[1:], start=1):
        start = test_pos[0]
        # One row per contiguous test block: block start -> block max t1 (§4).
        test_times = pd.Series([t1.iloc[test_pos].max()], index=[X.index[start]])
        survivors = _purge_embargo(t1, test_times, X.index, config.embargo_pct)
        # Engine-applied strictly-before anchoring, intersected with the kernel.
        candidates = X.index[:start]
        train_pos = np.flatnonzero(candidates.isin(survivors))
        if len(train_pos) == 0:
            raise ValueError(
                f"run_walk_forward: split {split} has an empty train set after "
                f"purge/embargo -- purging consumed every strictly-before event."
            )
        pieces.append(
            _fit_predict_returns(
                estimator, X, y, event_returns, train_pos, test_pos,
                position_fn, sample_weight, config.round_trip_cost,
                config.allow_short,
            )
        )

    dense = pd.concat(pieces)
    values = dense.to_numpy()
    paths = pd.DataFrame({0: dense})
    path_sharpe = sharpe(values)  # first: a constant path raises sharpe's message
    inflation = _path_inflation(paths, t1)
    result = BacktestResult(
        config_hash=config.config_hash(),
        created_at=pd.Timestamp.now(tz="UTC"),
        paths=paths,
        sharpe=path_sharpe,
        psr=psr(values, sr_star=config.psr_benchmark, inflation=inflation[0]),
        gates=None,
        inflation=inflation,
    )
    return _register_trial(
        result, "wf", estimator, X, config, register_trial, strategy_id,
        is_benchmark, ledger_path, asset,
    )


def run_cpcv(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    t1: pd.Series,
    config: "BacktestConfig",
    position_fn: Callable | None = None,
    sample_weight: pd.Series | None = None,
    register_trial: bool = True,
    strategy_id: str | None = None,
    is_benchmark: bool = False,
    ledger_path: Path | None = None,
    asset: str = "",
) -> BacktestResult:
    """Combinatorial purged cross-validation (AFML Ch.12) over
    C(config.n_groups, config.n_test_groups) splits, driven by
    CombinatorialPurgedKFold. t1 holds each event's end time, indexed by t0
    exactly like X: an explicit, required Series, never derived or defaulted.
    Returns a thin BacktestResult: the dense phi-column paths matrix from
    reconstruct_paths, the median per-path sharpe and median per-path psr
    scalars, config_hash, created_at, and gates=None.

    Every path is net of config.round_trip_cost, with shorts blocked when
    config.allow_short is false (ADR-061).

    For CPCV, ``sharpe`` and ``psr`` mean "median across the phi paths"
    (np.median: the midpoint of the two middle paths when phi is even; the
    two medians are taken independently and may come from different paths).
    For walk-forward the same fields mean "the single path".

    Each path's psr uses that path's own overlap factor before the median is
    taken; the factors are returned as inflation, in column order (ADR-057).

    When register_trial is true (the default), one "cpcv" TrialRecord is
    appended to ledger_path (DEFAULT_LEDGER_PATH when None): recorded Sharpe =
    the median path Sharpe, stored series = the per-event mean across the phi
    paths (Q11). The returned result carries its trial_id; see
    _register_trial for strategy_id.

    asset is the traded symbol, recorded on the trial (ADR-058). Use the same
    string as the data layer, such as "BTC/USD": a blank or misspelled asset
    puts the trial in a separate group for PBO."""
    _check_aligned(
        X, y=y, event_returns=event_returns, t1=t1, sample_weight=sample_weight
    )
    if position_fn is None:
        position_fn = _default_position_fn

    splitter = CombinatorialPurgedKFold(
        n_groups=config.n_groups,
        n_test_groups=config.n_test_groups,
        t1=t1,
        embargo_pct=config.embargo_pct,
    )
    # Group-space re-split, inline (Q5); paired by index with the splitter's
    # canonical combination order (§6).
    group_positions = np.array_split(np.arange(len(X)), config.n_groups)
    combos = itertools.combinations(range(config.n_groups), config.n_test_groups)

    per_split_group_returns = {}
    for split_idx, ((train_pos, test_pos), combo) in enumerate(
        zip(splitter.split(X), combos)
    ):
        if len(train_pos) == 0:
            raise ValueError(
                f"run_cpcv: split {split_idx} (test groups {combo}) has an empty "
                f"train set after purge/embargo -- purging consumed every event."
            )
        bet_returns = _fit_predict_returns(
            estimator, X, y, event_returns, train_pos, test_pos,
            position_fn, sample_weight, config.round_trip_cost,
            config.allow_short,
        )
        per_split_group_returns[split_idx] = {
            g: bet_returns.loc[X.index[group_positions[g]]] for g in combo
        }

    paths = reconstruct_paths(
        per_split_group_returns, config.n_groups, config.n_test_groups
    )
    path_sharpes = [sharpe(paths[j].to_numpy()) for j in paths.columns]
    inflation = _path_inflation(paths, t1)
    path_psrs = [
        psr(paths[j].to_numpy(), sr_star=config.psr_benchmark, inflation=factor)
        for j, factor in zip(paths.columns, inflation, strict=True)
    ]
    result = BacktestResult(
        config_hash=config.config_hash(),
        created_at=pd.Timestamp.now(tz="UTC"),
        paths=paths,
        sharpe=float(np.median(path_sharpes)),
        psr=float(np.median(path_psrs)),
        gates=None,
        inflation=inflation,
    )
    return _register_trial(
        result, "cpcv", estimator, X, config, register_trial, strategy_id,
        is_benchmark, ledger_path, asset,
    )


def run_synthetic(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    t1: pd.Series,
    config: "BacktestConfig",
    position_fn: Callable | None = None,
    sample_weight: pd.Series | None = None,
) -> BacktestResult:
    """O-U / AR(1) matched-moment null (ADR-034) fitted to the strategy's own
    walk-forward returns. Context only: never gated, never registered.

    Runs run_walk_forward with register_trial=False (this is also how
    synthetic mode routes through _fit_predict_returns, ADR-033), fits fit_ou
    to its single path, and simulates config.n_sims paths of the same length
    on the path's t0 index (ADR-031). sharpe and psr are the medians over the
    simulated paths (psr at config.psr_benchmark); null_percentile is the
    fraction of simulated Sharpes strictly below the realized walk-forward
    Sharpe. No overlap factor applies: simulated returns have no labels, so
    inflation is None (ADR-057). fit_ou / simulate raise on too-short, constant or non-stationary
    series; those raises propagate."""
    realized = run_walk_forward(
        estimator, X, y, event_returns, t1, config, position_fn, sample_weight,
        register_trial=False,
    )
    path = realized.paths[0]
    paths = simulate(
        fit_ou(path.to_numpy()),
        n_obs=len(path),
        n_sims=config.n_sims,
        seed=config.seed,
        burn_in=config.burn_in,
    )
    paths.index = path.index
    sim_sharpes = np.array([sharpe(paths[j].to_numpy()) for j in paths.columns])
    sim_psrs = [
        psr(paths[j].to_numpy(), sr_star=config.psr_benchmark)
        for j in paths.columns
    ]
    return BacktestResult(
        config_hash=config.config_hash(),
        created_at=pd.Timestamp.now(tz="UTC"),
        paths=paths,
        sharpe=float(np.median(sim_sharpes)),
        psr=float(np.median(sim_psrs)),
        gates=None,
        null_percentile=float(np.mean(sim_sharpes < realized.sharpe)),
    )


def _require_registered(records: list, trial_id, benchmark: bool) -> None:
    """Fail loud unless trial_id is a CPCV record whose is_benchmark equals
    ``benchmark`` -- the candidate role when False, the benchmark role when
    True (Behavior §3 and §7: one raise serves both)."""
    if not any(
        r.trial_id == trial_id and r.mode == "cpcv" and r.is_benchmark == benchmark
        for r in records
    ):
        raise ValueError(
            f"evaluate_gates: trial_id={trial_id!r} is not a registered CPCV "
            f"{'benchmark' if benchmark else 'candidate'} in the ledger."
        )


def _state(passed: bool) -> GateState:
    return GateState.PASS if passed else GateState.FAIL


def evaluate_gates(
    result: BacktestResult,
    config: "BacktestConfig",
    benchmark: BacktestResult | None = None,
    ledger_path: Path | None = None,
) -> BacktestResult:
    """Return a copy of a registered CPCV candidate result with gates populated:
    PSR, DSR, PBO (ADR-039) and must-beat-benchmark (ADR-050).

    * PSR: result.psr (the median per-path PSR at config.psr_benchmark, which
      is ADR-039's fixed SR*, not the EMA benchmark) >= config.gate_threshold.
      Never UNAVAILABLE. The min-path PSR is reported in psr_min_path and
      never gates.
    * DSR: UNAVAILABLE while the whole ledger holds fewer than 2 candidate
      trials. Median per-path deflated_sharpe(path, V, N) >= gate_threshold,
      with N and V over every asset.
    * PBO: pbo(assemble_matrix(...))[0] <= pbo_threshold over the trials
      comparable with the candidate: same asset (ADR-058), with dates covering
      at least 75% of the candidate's days (comparable_trials, ADR-059).
      UNAVAILABLE while there are fewer than 2, the candidate included. A
      candidate whose own range is shorter than pbo_partitions days raises
      from backtest.ledger.
    * Benchmark: UNAVAILABLE when no benchmark result is given. Otherwise the
      benchmark must be a registered CPCV benchmark on the same config and
      paths index, and the gate is the median over paths j of
      psr(result path j, sr_star=sharpe(benchmark path j)) >= gate_threshold.
    * Verdict: "fail" if any gate FAILs, else "pass"; prefixed "provisional_"
      while any gate is UNAVAILABLE.

    Path j of the candidate uses the candidate's own overlap factor
    result.inflation[j] in the min-path PSR, the DSR and the paired benchmark
    PSR (ADR-057). The benchmark's factors are not used: the test is on the
    candidate's returns.

    The numbers behind each gate are recorded on the GateResult (ADR-055):
    n_trials, pbo_trials (the number of comparable trials, ADR-059) and
    evaluated_at always; sr_variance and dsr_value from 2 trials up; pbo_value
    from 2 comparable trials up; benchmark_psr and benchmark_trial_id with a
    benchmark. Nothing is written to the run store; save_verdict does that."""
    if result.config_hash != config.config_hash():
        raise ValueError(
            f"evaluate_gates: result.config_hash={result.config_hash!r} does not "
            f"match config.config_hash()={config.config_hash()!r}."
        )
    records = load_ledger(_ledger_in_use(ledger_path))
    _require_registered(records, result.trial_id, benchmark=False)

    paths = [result.paths[j].to_numpy() for j in result.paths.columns]
    psr_state = _state(result.psr >= config.gate_threshold)
    psr_min_path = float(
        min(
            psr(p, sr_star=config.psr_benchmark, inflation=factor)
            for p, factor in zip(paths, result.inflation, strict=True)
        )
    )

    n = n_trials(records)
    if n < 2:
        dsr_state = GateState.UNAVAILABLE
        v = dsr_value = None
    else:
        v = sr_variance(records)
        dsr_value = float(
            np.median(
                [
                    deflated_sharpe(p, v, n, inflation=factor)
                    for p, factor in zip(paths, result.inflation, strict=True)
                ]
            )
        )
        dsr_state = _state(dsr_value >= config.gate_threshold)

    candidate = next(r for r in records if r.trial_id == result.trial_id)
    trials = comparable_trials(records, candidate)
    if len(trials) < 2:
        pbo_state = GateState.UNAVAILABLE
        pbo_value = None
    else:
        pbo_value = pbo(
            assemble_matrix(trials, min_overlap=config.pbo_partitions),
            n_partitions=config.pbo_partitions,
        )[0]
        pbo_state = _state(pbo_value <= config.pbo_threshold)

    if benchmark is None:
        benchmark_state = GateState.UNAVAILABLE
        benchmark_psr = benchmark_trial_id = None
    else:
        _require_registered(records, benchmark.trial_id, benchmark=True)
        if (
            benchmark.config_hash != result.config_hash
            or not benchmark.paths.index.equals(result.paths.index)
        ):
            raise ValueError(
                "evaluate_gates: the benchmark must be run on the same paths as "
                "the candidate (same config_hash and paths index)."
            )
        paired = [
            psr(
                result.paths[j].to_numpy(),
                sr_star=sharpe(benchmark.paths[j].to_numpy()),
                inflation=factor,
            )
            for j, factor in zip(result.paths.columns, result.inflation, strict=True)
        ]
        benchmark_psr = float(np.median(paired))
        benchmark_state = _state(benchmark_psr >= config.gate_threshold)
        benchmark_trial_id = benchmark.trial_id

    states = (psr_state, dsr_state, pbo_state, benchmark_state)
    verdict = "fail" if GateState.FAIL in states else "pass"
    if GateState.UNAVAILABLE in states:
        verdict = f"provisional_{verdict}"
    return replace(
        result,
        gates=GateResult(
            psr=psr_state,
            dsr=dsr_state,
            pbo=pbo_state,
            verdict=verdict,
            benchmark=benchmark_state,
            psr_min_path=psr_min_path,
            dsr_value=dsr_value,
            pbo_value=pbo_value,
            benchmark_psr=benchmark_psr,
            n_trials=n,
            sr_variance=v,
            benchmark_trial_id=benchmark_trial_id,
            evaluated_at=pd.Timestamp.now(tz="UTC"),
            pbo_trials=len(trials),
        ),
    )


def load_run(
    trial_id: str, ledger_path: Path | None = None
) -> tuple[BacktestResult, BacktestConfig]:
    """Reload a registered run from the run store beside the ledger in use
    (ADR-055) as ``(result, config)``, ready to pass to evaluate_gates.

    gates is None (not assembled, ADR-047): a loaded run carries no verdict.
    null_percentile is None, and HDF5 does not keep the paths index freq.
    Raises FileNotFoundError without a run store, KeyError without the run."""
    paths, payload = load_run_entry(trial_id, _run_store(ledger_path))
    config = BacktestConfig(**payload["config"])
    result = BacktestResult(
        config_hash=config.config_hash(),
        created_at=pd.Timestamp(payload["created_at"]),
        paths=paths,
        sharpe=payload["sharpe"],
        psr=payload["psr"],
        gates=None,
        trial_id=trial_id,
        inflation=tuple(payload["inflation"]),
    )
    return result, config


def save_verdict(result: BacktestResult, ledger_path: Path | None = None) -> None:
    """Append result.gates to the run store as a dated snapshot, keyed by
    trial_id and evaluated_at (ADR-055). Raises ValueError unless the gates
    came from evaluate_gates, and KeyError if this evaluation is already saved."""
    gates = result.gates
    if gates is None or gates.evaluated_at is None:
        raise ValueError(
            "save_verdict: result has no assembled gates -- pass the result "
            "returned by evaluate_gates."
        )
    payload = {f.name: getattr(gates, f.name) for f in fields(gates)}
    for name in _STATE_FIELDS:
        payload[name] = payload[name].value
    payload["evaluated_at"] = gates.evaluated_at.isoformat()
    append_verdict(
        result.trial_id, gates.evaluated_at, payload, _run_store(ledger_path)
    )


def load_verdicts(trial_id: str, ledger_path: Path | None = None) -> list[GateResult]:
    """Return every saved snapshot for trial_id, oldest first (ADR-055).

    These are historical records: DSR and PBO change as the ledger grows, so
    the current verdict comes from evaluate_gates, never from here. Raises
    FileNotFoundError without a run store, KeyError without a snapshot."""
    return [
        GateResult(
            **{
                **payload,
                **{name: GateState(payload[name]) for name in _STATE_FIELDS},
                "evaluated_at": pd.Timestamp(payload["evaluated_at"]),
            }
        )
        for payload in load_verdict_entries(trial_id, _run_store(ledger_path))
    ]
