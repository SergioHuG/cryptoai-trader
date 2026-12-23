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
task_id: task-14
branch: feature/task-14-psr-overlap
module: backtest/engine.py       # floor file for the Phase Gate; metrics.py also changes, see Identity
depends_on: [task-11, task-13]   # both merged to the integration branch (feature/phase2-backtest) first — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_overlap_inflation.py
    functions:
      - test_inflation_counts_only_overlapping_pairs
      - test_inflation_is_one_without_overlap
      - test_inflation_never_below_one
      - test_inflation_rejects_bad_input
      - test_inflation_matches_reference_on_labels
      - test_false_pass_rate_with_heavy_overlap
      - test_psr_divides_its_sample_size_by_inflation
      - test_psr_rejects_inflation_below_one
      - test_deflated_sharpe_passes_inflation_on
      - test_walk_forward_uses_overlap_inflation
      - test_cpcv_uses_one_inflation_per_path
      - test_engine_inflation_is_one_without_overlap
      - test_gates_use_the_candidates_inflation
      - test_reloaded_run_keeps_inflation
      - test_synthetic_run_has_no_inflation
  - file: tests/backtest/test_engine_gates.py
    functions: []                # approved edit to a frozen file; one stub signature, see Test edits
  - file: tests/backtest/test_run_store.py
    functions: []                # approved edit to a frozen file; two stub signatures, see Test edits

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than backtest/metrics.py and backtest/engine.py."
  - "Any change to sharpe, sharpe_lo, expected_max_sharpe, pbo, or the HHI and drawdown functions."
  - "Any change to N, V, the PBO matrix, the thresholds, or the order or logic of the gates."
  - "Any edit to an existing test file beyond the three stub signatures under Test edits."
  - "Correcting for correlation between bets that do not overlap (the known limit in ADR-057)."
  - "Overlap correction for synthetic runs. Simulated returns have no labels, and the mode is context only."
  - "New names in backtest/__init__.py. Statistics are imported from backtest.metrics."
  - "Adding the overlap factors to GateResult or to verdict snapshots."
  - "Bumping BacktestConfig.schema_version. No trial is registered, so no recorded result changes meaning."
  - "The ledger's asset field and daily PBO: task-15."
  - "QUEUE.md, backtest/CLAUDE.md and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "backtest/metrics.py or backtest/engine.py on the integration branch differs from origin 456e538."
  - "A backtest.h5 or ledger.h5 with real entries is found anywhere in the repo."
  - "Any existing test outside the three listed edits fails or would need an edit."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-048, ADR-050, or
     ADR-052 through ADR-058; or the Q1-Q15 lock. The change to ADR-035 stated in ADR-057 is approved and is
     not this trigger."
  - "A new third-party dependency would be required."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 14: PSR accounts for overlapping labels

## Identity

- **Modules:** `backtest/metrics.py` and `backtest/engine.py`. They are one contract (the statistic and its
  only caller), approved in one task by Sergio (2026-12-21) as an exception to DEC-2. The Phase Gate floor
  reads only `module`; `metrics.py` is covered by its own Definition of Done line.
- **Task branch:** `feature/task-14-psr-overlap`
- **Depends on:** `task-11`, `task-13`.
- **Why (ADR-057):** PSR treats every event as independent. Triple-barrier labels overlap, so neighbouring
  returns share price moves and PSR is too confident. Strategies with no edge passed the 0.95 gate up to 33%
  of the time in simulation, where about 5% is expected.
- **Must merge before S2 closes**, and before any real trial is registered.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`backtest/metrics.py`.** One new public function, added to `__all__`, and one new last argument on two
existing functions:

```python
def overlap_inflation(returns: pd.Series, t1: pd.Series) -> float: ...

def psr(returns, sr_star: float = 0.0, inflation: float = 1.0) -> float: ...

def deflated_sharpe(
    returns, sr_variance_across_trials: float, n_trials: int, inflation: float = 1.0
) -> float: ...
```

**`backtest/engine.py`.** `BacktestResult` gains one field, last:

```python
    inflation: tuple[float, ...] | None = None    # one overlap factor per path; None for run_synthetic
```

The engine imports `overlap_inflation` by name with the other metrics. No public signature in `engine.py`
changes.

## Behavior

**1. `overlap_inflation`.** Let `z` be the returns minus their mean, in index order. Events `i` and `j`, with
`i` before `j`, overlap when `t0_j < t1_i`. The comparison is strict: an event that starts exactly when
another ends shares no price move with it.

```
F = max(1, 1 + 2 * (sum of z_i * z_j over overlapping pairs) / (sum of z_i squared))
```

- Work in O(n log n): use `searchsorted(..., side="left")` for the first event at or after each `t1`, then
  differences of a cumulative sum of `z`. An event with `t1 == t0` overlaps nothing after it, so clamp its
  range to empty. A double loop is too slow for real runs.
- With no overlapping pair the result is exactly `1.0`.
- It raises `ValueError` in two cases, checked in this order:

| Condition | Message contains |
|---|---|
| `returns.index` and `t1.index` differ, or the index has duplicates or is not increasing | `unique, increasing index` |
| the sum of `z` squared is 0 | `zero variance` |

`t1` values are not checked here. Every run has already passed them through the purge kernel, which rejects a
missing `t1` or one before its `t0` (ADR-056).

**2. `psr`.** `sqrt((n - 1) / inflation)` replaces `sqrt(n - 1)`. Nothing else in the formula changes, so the
default gives exactly today's value. After the existing check on `n`, raise `ValueError` containing
`inflation` unless `inflation >= 1`. Write it as `if not inflation >= 1`, so that `NaN` also raises.

**3. `deflated_sharpe`.** Passes `inflation` on to `psr`. The expected maximum Sharpe does not change.

**4. Runs.** `run_walk_forward` and `run_cpcv` compute one factor per path, in column order, from the path's
returns and the `t1` of the same events. Walk-forward covers only the test events, so select `t1` by the
path's index, not by position. Each path's `psr` uses its own factor, and CPCV then takes the median as today
(ADR-052). The result carries the factors as a tuple of floats.

Compute the Sharpe ratios first, so a path with constant returns still raises `sharpe`'s own message.

**5. `evaluate_gates`.** Path `j` of the candidate uses the candidate's factor `j` in all three places: the
min-path PSR, the DSR and the paired benchmark PSR. The benchmark's own factors are not used, because the test
is on the candidate's returns. Pass it by keyword, `inflation=`, and pair paths with factors using
`zip(..., strict=True)`. Call order and call counts do not change.

**6. Run store.** `_register_trial` adds `"inflation"` to the run payload. JSON turns the tuple into a list, so
`load_run` converts it back to a tuple. A loaded run can therefore be gated exactly like a live one.

**7. `run_synthetic`.** Unchanged. Its `inflation` stays `None` and its `psr` uses no factor.

**8. Docstrings.** Cite ADR-057 in each:

- `metrics.py` module docstring: the PSR formula with `(n - 1) / F`, and what `F` is.
- `overlap_inflation`: the formula, the strict comparison, the two raises, and the known limit that only
  overlap is corrected.
- `psr` and `deflated_sharpe`: the new argument, the new raise, and the updated DSR identity.
- `BacktestResult`, `run_walk_forward`, `run_cpcv`, `run_synthetic` and `evaluate_gates`: which factors apply.

**Every raise the new code may contain:** the two in §1 and the one in §2.

## Test edits

Approved by Sergio, 2026-12-21. Only the three stub signatures change, because the stubs do not accept the new
keyword. No assertion, name or value changes.

| File | Test | Old | New |
|---|---|---|---|
| `test_engine_gates.py` | `test_gates_benchmark_paired_median` | `def stub(returns, sr_star=0.0):` | `def stub(returns, sr_star=0.0, inflation=1.0):` |
| `test_run_store.py` | `test_gate_evidence_recorded` | `lambda returns, sr_star=0.0: 0.5` | `lambda returns, sr_star=0.0, inflation=1.0: 0.5` |
| `test_run_store.py` | `test_snapshot_keeps_the_verdict_a_growing_ledger_changes` | `lambda returns, v, n: 0.9` | `lambda returns, v, n, inflation=1.0: 0.9` |

## Numeric Oracles

### Test harness

All 15 tests are module-level functions in the new file, which imports nothing from other test modules. Import
`backtest.engine as engine` and `from backtest import metrics`, and reach every new name through them. Never
import `overlap_inflation` directly: at commit 1 that breaks collection for the file.

- **Fixture V:** `T` = 6 hourly UTC timestamps from 2026-01-01 00:00. `R` = `[.03, .02, .02, -.02, -.01, .02]`.
  Its mean is .01, so `z` = `[2, 1, 1, -3, -2, 1]` hundredths, and the sum of `z` squared is 20.
- **Fixture V overlap:** `t1` = `[T2 + 30 min, T2, T2, T4 + 30 min, T5, T5 + 30 min]`.
- **`SignStub` and config:** the ones in `test_run_store.py`, copied. CPCV has 3 paths; `psr_benchmark` is 0.1.
- **Fixture W:** 12 daily UTC events from 2026-01-01.
  - `X` has one column, `"f"`, holding 0 to 11.
  - `y` = `[1, -1, -1, -1, -1, 1, 1, 1, -1, -1, 1, -1]`
  - `event_returns` = `[.03, .02, .04, .01, -.02, -.03, -.01, -.02, .03, .01, .02, .04]`
  - `t1` = `t0` plus `[36, 60, 36, 36, 36, 60, 36, 36, 36, 60, 36, 36]` hours
- **Reference:** plain Python double loop over event pairs in the test file, straight from the §1 formula, with
  no call to `metrics`.

PSR values are never pinned (ADR-048). Tests compare them with other `metrics` calls.

### Oracle table: metrics

| Case | Input | Expected | Source |
|---|---|---|---|
| `inflation_counts_only_overlapping_pairs` | Fixture V overlap | 2.0 (1e-12). Pairs: 2×1 + 2×1 + (-3)×(-2) = 10, so 1 + 20/20. Counting events that start exactly at a `t1` would give 1.9 | §1 |
| `inflation_is_one_without_overlap` | `R` with `t1 = T`; `R` with each `t1` at the next event's start | exactly 1.0 for both | §1 |
| `inflation_never_below_one` | `t1 = T`, except event 2 ends at `T3 + 30 min` | exactly 1.0. The one pair is 1×(-3), so the formula alone gives 0.7 | §1 |
| `inflation_rejects_bad_input` | `t1` one event short; both series with events 1 and 2 swapped; both with a duplicated start; constant 0.5 returns | first three raise matching `unique, increasing index`; the last matches `zero variance` | §1 |
| `inflation_matches_reference_on_labels` | see below | equals the reference (1e-9), which is above 1.1 | ADR-057. The real producer of `t1` |
| `false_pass_rate_with_heavy_overlap` | see below | mean factor 10 ± 0.5; unadjusted pass rate above 20%; adjusted below 9% | §1, closed form. The reason for the task |
| `psr_divides_its_sample_size_by_inflation` | `R`, `sr_star` 0.1, factor 1.0, then 4.0 | 1.0 gives exactly the default's value; 4.0 halves `norm.ppf` of it (1e-12) | §2 |
| `psr_rejects_inflation_below_one` | 0.99, 0.0, NaN | each raises matching `inflation` | §2 |
| `deflated_sharpe_passes_inflation_on` | `R`, V 0.04, N 5, factor 4.0 | equals `psr` at `expected_max_sharpe(0.04, 5)` with factor 4.0, and differs from the default | §3 |

**`inflation_matches_reference_on_labels`.**

- **Prices and labels:** exactly the ones in task-11's `labels_pipeline_output_matches_reference`: seed 0,
  1,500 bars, and the same `LabelConfig`.
- **Returns:** `close` at `t1` divided by `close` at `t0`, minus 1.
- **Preconditions, asserted:** at least one `t1` is not an event start.
- The design run gave 297 events and a factor of 1.1910.

**`false_pass_rate_with_heavy_overlap`.** Every event overlaps the next nine, so the true factor is 10.

- `rng = np.random.default_rng(0)`; 1,000 hourly events; `t1 = t0 + 10 h`; 400 datasets.
- For each dataset, `s` is 0 followed by the cumulative sum of `rng.normal(0, 0.01, 1009)`, and the returns are
  `s[10:] - s[:-10]`.
- A pass is a `psr` of at least 0.95 with `sr_star` 0.
- The design run gave a mean factor of 9.83, 29.5% unadjusted and 5.0% adjusted. It takes about a second.

### Oracle table: engine

All use Fixture W.

| Case | Input | Expected | Source |
|---|---|---|---|
| `walk_forward_uses_overlap_inflation` | `run_walk_forward` | `inflation` is `(2.1815789474,)` (1e-6) and equals the reference (1e-12); `psr` equals `metrics.psr(path, 0.1, inflation=that factor)` | §4 |
| `cpcv_uses_one_inflation_per_path` | `run_cpcv` | `inflation` is `(1.9971387697, 1.8133333333, 1.7052932761)` (1e-9) and equals the reference per path (1e-12); `psr` is the median of the three adjusted values and not the median of the unadjusted ones | §4, ADR-052 |
| `engine_inflation_is_one_without_overlap` | `t1 = t0` | CPCV `(1.0, 1.0, 1.0)`; walk-forward `(1.0,)` | §1, §4 |
| `gates_use_the_candidates_inflation` | candidates `"a"` (default) and `"b"` (`-sides`), benchmark `"ema"` (`np.clip(sides, 0, None)`). `engine.psr` and `engine.deflated_sharpe` are replaced after the runs by stubs that record `inflation` and return 0.9; `psr` calls are split by whether `sr_star == 0.1` | the benchmark's factors differ from the candidate's; each of the three recorded lists equals `list(a.inflation)`, in order | §5 |
| `reloaded_run_keeps_inflation` | a registered CPCV run and a registered walk-forward run | `load_run` gives an equal `inflation`, and it is a `tuple` | §6 |
| `synthetic_run_has_no_inflation` | `run_synthetic` | `inflation` is `None`; `psr` is the median of `metrics.psr(path, 0.1)` | §7 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Index raise, all three conditions; zero-variance raise | `inflation_rejects_bad_input` |
| `psr` raise | `psr_rejects_inflation_below_one` |
| Floor at 1 | `inflation_never_below_one` |
| Factors in both run modes | `walk_forward_uses…`, `cpcv_uses…` |
| Factors in the three gate calls | `gates_use_the_candidates_inflation` |
| Payload and reload | `reloaded_run_keeps_inflation` |

## Definition of Done

- [ ] Commit 1: the three manifest test files only. Exactly 15 tests are red, all in
      `test_overlap_inflation.py`, each on its own and not at collection. The other 871 stay green, including
      the three edited ones.
- [ ] Commit 2: `backtest/metrics.py` and `backtest/engine.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the `metrics.py` **and** `engine.py` rows show `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 15 over the integration branch: 871 to 886.
- [ ] Every test file not in the manifest is byte-identical to the integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
