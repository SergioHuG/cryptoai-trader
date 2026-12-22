<!--
  TASK SPEC — CryptoAI Trader delegation protocol
  Governed by: docs/agent/PROTOCOL.md §3 (DEC-3, keystone) and §7 (self-verification gate manifest match)

  File naming convention: docs/agent/specs/task-NN.md
  Branch naming convention: feature/task-NN-<slug>
  The pre-push hook derives the expected spec path from the current branch name, then
  cross-checks the frontmatter's task_id/branch fields against reality — a mismatch is a STOP.

  Do not delete this comment block when instantiating a real spec; it documents the contract
  for humans reading the raw file. Everything below --- start-of-frontmatter is real content.
-->

---
task_id: task-09
branch: feature/task-09-engine-gates
module: backtest/engine.py
depends_on: [task-08, task-12]   # both merged to the integration branch (feature/phase2-backtest) first — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/conftest.py
    functions: []                # one autouse fixture, no test functions; see Test harness
  - file: tests/backtest/test_engine_gates.py
    functions:
      - test_cpcv_registers_candidate_trial
      - test_walk_forward_registers_candidate_trial
      - test_register_trial_false_appends_nothing
      - test_rerun_appends_but_counts_once
      - test_default_strategy_id_names_estimator_and_features
      - test_default_ledger_path_is_repo_relative
      - test_gates_psr_threshold_inclusive
      - test_gates_min_path_psr_reported_not_gating
      - test_gates_single_trial_is_provisional
      - test_gates_dsr_uses_candidate_v_and_n
      - test_gates_dsr_median_rule
      - test_gates_pbo_pass_and_fail
      - test_gates_benchmark_paired_median
      - test_gates_missing_benchmark_stays_provisional
      - test_gates_final_pass_and_fail
      - test_gates_raises_on_config_mismatch
      - test_gates_raises_on_unregistered_trial
      - test_gates_raises_on_benchmark_path_mismatch
      - test_gates_raises_on_insufficient_pbo_overlap
      - test_synthetic_matches_direct_simulation
      - test_synthetic_scalars_and_null_percentile
      - test_synthetic_deterministic_in_seed
      - test_synthetic_never_registers
      - test_all_modes_route_through_single_seam

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "backtest/__init__.py public API exports: task-10. (engine.py's own __all__ does change here.)"
  - "Validating t1 against the bar grid, duplicate or unsorted t0 checks, and any change to
     research/validation/*: task-11. Every t1 in this task's fixtures is on the grid."
  - "Any change to backtest/ledger.py or backtest/storage.py. The strategy_id and is_benchmark fields,
     their persistence and the dedup key are task-12, used here as-is."
  - "Any change to backtest/config.py, metrics.py, paths.py or synthetic.py."
  - "Any change to tests/backtest/test_engine.py or tests/backtest/test_engine_cpcv.py. They are frozen
     and must stay green unedited."
  - "The EMA benchmark adapter (ADR-050 point 2) and the .coveragerc change that goes with it: S3.
     evaluate_gates takes an already-run benchmark BacktestResult."
  - "Advisory diagnostics from ADR-039 other than the synthetic-null percentile: Sharpe-Lo, HHI,
     max drawdown, time under water. No owner yet."
  - "Verdict persistence (ADR-038): no call to save_result or load_result. No owner yet."
  - "Changing the null model (for example a zero-mean null). ADR-034 is implemented as written."
  - ".gitignore, backtest/CLAUDE.md and QUEUE.md: edited by Sergio in the spec PR, not by the agent."
  - "Anything host-specific: no hostname, absolute path, environment variable or secret (ADR-053)."

escalation_triggers:
  - "TrialRecord, append_trial, load_ledger, n_trials, sr_variance or assemble_matrix differ from the
     task-12 contract pinned below, or task-12 is not merged."
  - "The actual signature of fit_ou, simulate, deflated_sharpe, pbo, psr or sharpe differs from its use
     in Behavior."
  - "A numeric oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-044,
     the engine contracts ADR-045 through ADR-048, or ADR-050, ADR-052, ADR-053; or the Q1-Q15 lock."
  - "A new third-party dependency would be required."
  - "A test in test_manifest cannot be written to assert its stated oracle without first changing the
     Contract signatures."
  - "The implementation seems to need a raise, guard, early return or branch that Behavior does not
     list. Do not add the line and do not pragma it: STOP."
  - "Any frozen test in test_engine.py or test_engine_cpcv.py fails or would need an edit."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 09: `backtest/engine.py` — `run_synthetic`, gates, ledger registration

## Identity

- **Module:** `backtest/engine.py`, additively, on top of task-07 and task-08. Last engine task (DEC-2).
- **Task branch:** `feature/task-09-engine-gates`
- **Depends on:** `task-08` (merged, PR #19) and `task-12` (ledger identity and benchmark tag).
- **Written against:** origin `d178f9a` plus the task-12 spec. Design rulings approved 2026-12-21.
- **Delivers:** trial registration on `run_walk_forward` and `run_cpcv`; `run_synthetic`;
  `evaluate_gates`, which assembles the four hard gates.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**Appended to both `run_walk_forward` and `run_cpcv`**, after `sample_weight`, in this order. The first
eight parameters are unchanged:

```python
    register_trial: bool = True,
    strategy_id: str | None = None,
    is_benchmark: bool = False,
    ledger_path: Path | None = None,
```

**New public functions and constant:**

```python
DEFAULT_LEDGER_PATH = Path(__file__).resolve().parent / "results" / "ledger.h5"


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
    walk-forward returns. Context only: never gated, never registered."""
    ...


def evaluate_gates(
    result: BacktestResult,
    config: "BacktestConfig",
    benchmark: BacktestResult | None = None,
    ledger_path: Path | None = None,
) -> BacktestResult:
    """Return a copy of a registered CPCV candidate result with gates populated:
    PSR, DSR, PBO (ADR-039) and must-beat-benchmark (ADR-050)."""
    ...
```

**Additive dataclass fields** (ADR-047: optional, with a default, after the existing fields):

```python
# GateResult
    benchmark: GateState | None = None      # None = not assembled; UNAVAILABLE = computed
    psr_min_path: float | None = None       # reported only, never gates

# BacktestResult
    trial_id: str | None = None             # None = not registered
    null_percentile: float | None = None    # run_synthetic only
```

`BacktestResult.gates` keeps no default. Add `run_synthetic`, `evaluate_gates` and
`DEFAULT_LEDGER_PATH` to `engine.__all__`.

**Import additions:**

```python
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from backtest.ledger import TrialRecord, assemble_matrix, n_trials, sr_variance
from backtest.metrics import deflated_sharpe, pbo, psr, sharpe
from backtest.storage import append_trial, load_ledger
from backtest.synthetic import fit_ou, simulate
```

Call `psr` and `deflated_sharpe` through these module-level names; tests replace them on
`backtest.engine`.

**Task-12's contract, as used here**:

- `TrialRecord` has two more fields after `returns`: `strategy_id: str = ""` and
  `is_benchmark: bool = False`. `append_trial` and `load_ledger` round-trip both.
- `n_trials`, `sr_variance` and `assemble_matrix` ignore benchmark records, then dedup by
  `(strategy_id, config_hash)`. Within a key a CPCV record beats a walk-forward one; otherwise the
  latest `created_at` wins. `n_trials` is therefore at least 1 once the candidate is registered.

## Behavior

**1. Registration (ADR-037).** After building its result exactly as today, each of `run_walk_forward`
and `run_cpcv` does the following when `register_trial` is true:

- Append one `TrialRecord` with `append_trial` to `ledger_path`, or to `DEFAULT_LEDGER_PATH` when it is
  `None`. Read the module constant at call time, not as a parameter default.
- Fields: `trial_id = uuid.uuid4().hex`; `config_hash`, `created_at` and `sharpe` from the result;
  `mode` `"wf"` or `"cpcv"`; `n_bets = len(paths)`; `returns = paths.mean(axis=1)` (CPCV: per-event
  mean over the φ paths; walk-forward: the single path); `is_benchmark` as passed.
- `strategy_id`: the argument, or, when it is `None`,
  `f"{estimator!r} on {list(X.columns)}"`. The fallback cannot see changes to labels, weights or
  `position_fn`; say so in the docstring and tell callers to pass a name when those vary.
- Return `replace(result, trial_id=trial_id)`.

When `register_trial` is false, append nothing and leave `trial_id` as `None`. `gates` stays `None`
from every `run_*` function: the frozen tests assert it, and ADR-047 defines it.

**2. `run_synthetic` (ADR-034).**

- Call `run_walk_forward` with the same eight inputs and `register_trial=False`. Its single path is the
  strategy's realized return series. This is also how synthetic mode routes through
  `_fit_predict_returns` (ADR-033).
- `paths = simulate(fit_ou(path), n_obs=len(path), n_sims=config.n_sims, seed=config.seed,
  burn_in=config.burn_in)`, then set `paths.index` to the path's `t0` index (ADR-031).
- `sharpe` and `psr` are the `np.median` over simulated paths, PSR at `sr_star=config.psr_benchmark`.
- `null_percentile` is the fraction of simulated Sharpes strictly below the realized Sharpe.
- `gates=None`, `trial_id=None`. Synthetic runs never touch the ledger.
- `fit_ou` and `simulate` raise on too-short, constant or non-stationary series. Let them propagate.

**3. `evaluate_gates`: inputs.** In this order:

- If `result.config_hash != config.config_hash()`, raise `ValueError` containing `config`.
- Load the ledger from `ledger_path` or `DEFAULT_LEDGER_PATH`. A missing store raises from `storage`.
- `result.trial_id` must match a ledger record with `mode == "cpcv"` and `is_benchmark` false.
  Otherwise raise `ValueError` containing `registered CPCV candidate`. This rejects unregistered,
  synthetic, walk-forward and benchmark results, so no verdict exists without its trial on record.

**4. PSR gate (ADR-039, ADR-052).** `result.psr >= config.gate_threshold`. `result.psr` is already the
median of the per-path PSRs at `config.psr_benchmark`. Never UNAVAILABLE.

`config.psr_benchmark` is ADR-039's fixed `SR*` (0 by design). It is **not** the EMA benchmark; that
is §7.

**5. Min-path PSR.** `min` over `result.paths` columns of `psr(path, sr_star=config.psr_benchmark)`,
stored in `psr_min_path`. No field on `BacktestResult` holds it, so it is recomputed from the paths. It
does not affect any state or the verdict.

**6. DSR and PBO gates.** `N = n_trials(records)`. If `N < 2`, both are UNAVAILABLE. Otherwise:

- **DSR**: `np.median` over paths of `deflated_sharpe(path, sr_variance(records), N)`; PASS when
  `>= config.gate_threshold`.
- **PBO:** `pbo(assemble_matrix(records, min_overlap=config.pbo_partitions),
  n_partitions=config.pbo_partitions)[0]`; PASS when `<= config.pbo_threshold`. Too little overlap
  raises from `ledger` and must propagate, not become UNAVAILABLE (ADR-037).

**7. Must-beat-benchmark gate (ADR-050).** If `benchmark is None`, UNAVAILABLE. Otherwise:

- `benchmark.trial_id` must match a `cpcv` record with `is_benchmark` true, else `ValueError` containing
  `registered CPCV benchmark`. Same check as §3 with the role flipped; one raise line serves both.
- `benchmark.config_hash` and `benchmark.paths.index` must equal `result`'s, else `ValueError`
  containing `same paths`.
- **Reduction**: for each path `j`, `psr(result.paths[j], sr_star=sharpe(benchmark.paths[j]))`;
  take `np.median` over `j`; PASS when `>= config.gate_threshold`. The candidate's path is always
  compared with the benchmark's Sharpe on that same path.

A benchmark that cannot be evaluated (for example, always flat) already raises inside `run_cpcv`, so
the caller has no result to pass and the gate is UNAVAILABLE.

**8. Verdict.** `fail` if any of the four states is FAIL, else `pass`. Prefix `provisional_` if any
state is UNAVAILABLE. Until the S3 adapter supplies a benchmark, every verdict is therefore
provisional, even with two or more trials.

**Every raise the new code may contain:** the config check (§3), the registration check (§3, §7) and
the same-paths check (§7). Everything else propagates from called modules.

## Numeric Oracles

Computed with exact rationals, independent of the project code.

### Test harness

- **`tests/backtest/conftest.py`** holds one autouse fixture that redirects
  `backtest.engine.DEFAULT_LEDGER_PATH` to `tmp_path / "ledger.h5"`, with `raising=False` so the frozen
  tests stay green at commit 1. It is required: the frozen task-07/08 tests call `run_*` without
  `register_trial`, so without it every test run would append fake trials to the real ledger.
- **`tests/backtest/test_engine_gates.py`** holds the 24 module-level tests, its own sign stub
  (`SignStub`, one feature column `f`; `predict` returns the sign of the training `y` sum) and its own
  fixtures. It imports nothing from other test modules.

### Fixture G

Task-08's Fixture C data, so its published path table applies.

```
12 daily events, t0 = 2026-01-01.. UTC, t1 = t0 (on the grid)
y             = [+1,+1,+1, +1,-1,-1, +1,+1,+1, +1,-1,-1]
event_returns = [.02,-.01,.03, .05,-.04,.01, .02,-.03,.04, -.02,.03,.01]
config        : n_groups=4, n_test_groups=2, n_wf_splits=2, embargo_pct=0.0, n_sims=50, seed=7,
                burn_in=10, pbo_partitions=2, psr_benchmark=0.1, gate_threshold=0.5, pbo_threshold=0.5
trial "a"     : the candidate, default position_fn
trial "b"     : second candidate, position_fn = -sides
G-            : Fixture G with event_returns[6:] negated
```

| Quantity | Value |
|---|---|
| Candidate path Sharpes / median | 0.1403737, 0.0836508, 0.3224157 / **0.1403737** |
| CPCV per-event mean | [1/150, -1/300, 1/100, 1/20, -1/25, 1/100, 1/150, -1/100, 1/75, -1/50, 3/100, 1/100] |
| Walk-forward path / Sharpe | `event_returns[4:]` / **0.0857493** |
| V over trials a and b (Sharpes ±0.1403737) | **0.0394095729** |
| Path Sharpes with `position_fn = clip(sides, 0)` | **0.2749570, 0.2150771, 0.3224157** |
| AR(1) fit to the walk-forward path | c = 77/8240, φ = -223/412, μ = 77/12700, σ = 0.020791381709690634 |

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `cpcv_registers_candidate_trial` | G, `strategy_id="a"` | One record: mode `cpcv`, id and `created_at` equal the result's, not benchmark, Sharpe 0.1403737 (1e-6), `n_bets` 12, returns = the per-event mean (1e-12) | §1 |
| `walk_forward_registers_candidate_trial` | G | One record: mode `wf`, Sharpe 0.0857493 (1e-6), `n_bets` 8, returns = `event_returns[4:]`, index `X.index[4:]` | §1 |
| `register_trial_false_appends_nothing` | G, both modes | `trial_id is None`; ledger file does not exist | §1 |
| `rerun_appends_but_counts_once` | "a" run twice | 2 records, distinct ids, `n_trials` = 1 | §1, task-12 |
| `default_strategy_id_names_estimator_and_features` | `strategy_id=None` | `"SignStub() on ['f']"` | §1 |
| `default_ledger_path_is_repo_relative` | Constant bound at test-module import; then a run and a gate call with no `ledger_path` | Constant = `<backtest dir>/results/ledger.h5`; both calls use the redirected path | §1, ADR-053 |
| `gates_psr_threshold_inclusive` | threshold 0.95; `replace(result, psr=0.95)` and the next float below | PASS; FAIL | §4 |
| `gates_min_path_psr_reported_not_gating` | threshold 0.95, `psr=0.96`; stub `psr` returns 0.96, 0.30, 0.97 | `psr_min_path` 0.30; PSR gate PASS; stub received paths 0, 1, 2 with `sr_star` 0.1 | §5, ADR-048 |
| `gates_single_trial_is_provisional` | only "a"; threshold 0.5, then 0.95 | DSR, PBO, benchmark UNAVAILABLE; `provisional_pass`, then `provisional_fail`; input result unchanged | §6, §8 |
| `gates_dsr_uses_candidate_v_and_n` | "a", "b" and a benchmark; stub `deflated_sharpe` | 3 calls, each with V 0.0394095729 (1e-9) and N 2 | §6, ADR-050 |
| `gates_dsr_median_rule` | threshold 0.95; stub returns [.10,.95,.97], then [.00,.94,1.0] | PASS; FAIL | §6 |
| `gates_pbo_pass_and_fail` | G, `pbo_threshold=0.0`; G-, 0.5; trials a and b | PASS (PBO 0); FAIL (PBO 1) | §6. Halves of the mean series sum to 1/30 and 3/100, so in G the in-sample winner also wins out of sample; in G- it always loses |
| `gates_benchmark_paired_median` | threshold 0.95; benchmark with `clip(sides, 0)`; stub `psr` returns [.95,.10,.97], then [.94,.00,1.0] for benchmark calls, and 0.5 whenever `sr_star` is 0.1 | PASS; FAIL; `sr_star` received = 0.2749570, 0.2150771, 0.3224157 in path order (1e-6) | §7, ADR-048 |
| `gates_missing_benchmark_stays_provisional` | a, b, no benchmark | three PASS, benchmark UNAVAILABLE, `provisional_pass` | §8 |
| `gates_final_pass_and_fail` | a, b, benchmark with `-sides`; G, then G- | no UNAVAILABLE; `pass`; `fail` | §8 |
| `gates_raises_on_config_mismatch` | config with another `gate_threshold` | `ValueError` matching `config` | §3 |
| `gates_raises_on_unregistered_trial` | as result: unregistered, synthetic, walk-forward, benchmark; as benchmark: unregistered, the candidate | `ValueError` matching `registered CPCV candidate` / `registered CPCV benchmark` | §3, §7 |
| `gates_raises_on_benchmark_path_mismatch` | benchmark run with `seed=8`; benchmark on data shifted +1h | `ValueError` matching `same paths`, both | §7 |
| `gates_raises_on_insufficient_pbo_overlap` | `pbo_partitions=14`, 12 events, a and b | `ValueError` matching `overlap` | §6, ADR-037 |
| `synthetic_matches_direct_simulation` | G | shape (8, 50); index `X.index[4:]`; values = `simulate(OUParams(<fit above>), 8, 50, 7, 10)` (1e-12) | §2 |
| `synthetic_scalars_and_null_percentile` | G | medians over those paths (1e-9); percentile = fraction of their Sharpes below 0.0857492926; `gates is None` | §2 |
| `synthetic_deterministic_in_seed` | seeds 7, 7, 8 | first two identical; third differs | §2 |
| `synthetic_never_registers` | G | `trial_id is None`; default ledger file does not exist | §2 |
| `all_modes_route_through_single_seam` | wrap `engine._fit_predict_returns` | calls: walk-forward 2, CPCV 6, synthetic 2; new names in `__all__` | ADR-033 |

PSR and DSR are wiring assertions only (ADR-048): tests check the arguments and the reduction, using
stubs, and never assert a PSR value. PASS or FAIL states in the non-stubbed cases rest on
`metrics.py`'s own tests.

## Coverage reachability

| New code | Reached by |
|---|---|
| Registration branch, taken and not taken | `cpcv_registers…`, `register_trial_false…` |
| `run_synthetic` | every `synthetic_*` test |
| Config raise | `gates_raises_on_config_mismatch` |
| Registration raise, both roles | `gates_raises_on_unregistered_trial` |
| Same-paths raise | `gates_raises_on_benchmark_path_mismatch` |
| `N >= 2` branch; benchmark branch | `gates_pbo_pass_and_fail`; `gates_benchmark_paired_median` |
| Provisional prefix, applied and not | `gates_single_trial…`, `gates_final_pass_and_fail` |

## Definition of Done

- [ ] Commit 1: `tests/backtest/conftest.py` and `tests/backtest/test_engine_gates.py` only, with
      exactly the 24 manifest functions. Red because the new file fails to import from
      `backtest.engine`; every other test stays green.
- [ ] Commit 2: `backtest/engine.py` only. No test file touched. Docker green.
- [ ] The `backtest/engine.py` row of the full `scripts/test.sh` run shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 24 over the integration branch.
- [ ] Task-07 and task-08 test files are byte-identical to the integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
