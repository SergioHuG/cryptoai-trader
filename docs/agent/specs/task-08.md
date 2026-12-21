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
task_id: task-08
branch: feature/task-08-engine-cpcv
module: backtest/engine.py
depends_on: [task-07]       # merged to the integration branch (feature/phase2-backtest), not main — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_engine_cpcv.py
    functions:
      - test_cpcv_one_fit_per_split_cloned
      - test_cpcv_train_sets_exact
      - test_cpcv_splitter_equivalence
      - test_cpcv_paths_exact
      - test_cpcv_scalars_median
      - test_cpcv_median_even_phi
      - test_cpcv_forwards_sample_weight
      - test_cpcv_custom_position_fn
      - test_cpcv_thin_result
      - test_cpcv_raises_on_misalignment
      - test_cpcv_raises_on_empty_train
      - test_cpcv_raises_on_non_monotonic_index

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "run_synthetic, O-U null generation, and any call into backtest.synthetic — that is task-09."
  - "Tri-state hard-gate composition (PSR/DSR/PBO PASS/FAIL/UNAVAILABLE), the median-path PSR >= 0.95
     gate decision itself, provisional/final verdict logic, and populating BacktestResult.gates —
     that is task-09. This task leaves gates=None."
  - "Min-path PSR (Q13's conservative view) and any other per-path reporting beyond the two median
     scalars. Task-09 derives it from result.paths. This task adds NO field to BacktestResult."
  - "Ledger integration: no trial registration, no per-event-mean-across-paths series, no append,
     no dedup, no call into backtest.ledger or backtest.storage. The register_trial parameter is NOT
     added in this task (see Behavior §10)."
  - "The single-seam spy test asserting all three modes route through _fit_predict_returns — that is
     task-09, when all three modes exist."
  - "backtest/__init__.py public API exports — that is task-10. (engine.py's own __all__ does gain
     run_cpcv here; see Behavior §9.)"
  - "Validating t1 values against the bar grid, and any change to research/validation/* (purge.py,
     cpcv.py, splitters.py, cv.py). An off-grid t1 silently disables purge and embargo in the
     kernel and in both CV splitters; that fix is task-11. CombinatorialPurgedKFold, _purge_embargo
     and MyPipeline are used as-is, never modified. Every t1 in this task's fixtures is on the grid."
  - "Any change to run_walk_forward, _fit_predict_returns, _check_aligned, _default_position_fn, the
     result dataclasses, or tests/backtest/test_engine.py. Task-07's code and tests are frozen."
  - "Any change to backtest/paths.py, backtest/metrics.py or backtest/config.py. reconstruct_paths,
     sharpe and psr are called as-is."
  - "A strictly-monotonic index check in run_walk_forward (it has none; run_cpcv inherits one from
     the splitter). The asymmetry is recorded, not fixed here."
  - "mp_engine parallelization of the CPCV fit loop (deferral ledger item 4). The fit loop is serial."
  - "Probability-based position sizing and meta-labeling (deferral ledger item 1). position_fn stays
     injectable; no non-default implementation ships here."

escalation_triggers:
  - "CombinatorialPurgedKFold's actual constructor or split() behavior in research/validation/cpcv.py
     differs from the usage pinned in the Contract below."
  - "reconstruct_paths' actual signature in backtest/paths.py differs from the one pinned in the
     Contract below."
  - "A numeric oracle in the table below cannot be satisfied without changing an already-locked ADR
     (ADR-029 through ADR-044, or the spec-derived engine contracts ADR-045 through ADR-048) or the
     Q1-Q15 design lock."
  - "A new third-party dependency would be required."
  - "A test declared in test_manifest cannot be written to assert its stated oracle without first
     changing the Contract signatures."
  - "The implementation seems to need a raise, guard, early return or branch that Behavior does not
     list. Every line must be reachable by a manifest test (100% line coverage, zero pragmas). Do not
     add the line and do not pragma it: STOP, so the spec can add the test or drop the need."
  - "A test can only be made to pass with an off-grid t1, or by validating or snapping t1 in the
     engine. That is task-11's fix."
  - "Making run_cpcv pass requires changing any task-07 code or test (see out_of_scope)."
  - "Any split in Fixture C or Fixture D yields an empty train set with t1 = t0 (it should not, by
     construction). The empty train set in cpcv_raises_on_empty_train is designed and is not this
     trigger."
---

# Task 08: `backtest/engine.py` — `run_cpcv`

## Identity

- **Module:** `backtest/engine.py` — adds the CPCV entry point `run_cpcv` **only**, additively, to
  the file task-07 built. `run_synthetic`, gate assembly and ledger integration are task-09;
  `__init__.py` exports are task-10. Three tasks build this one file (DEC-2).
- **Task branch:** `feature/task-08-engine-cpcv`
- **Depends on:** `task-07` (`_fit_predict_returns`, `run_walk_forward`, result types), merged to
  `feature/phase2-backtest` (PR #15; Phase Gate per-module floor fix PR #16; QUEUE PR #17).
- **Revision 1 (2026-12-20).** Written after the task-07 pilot. Pilot lessons applied up front:
  every input `run_cpcv` needs is in its pinned signature (`t1` included, required); every raise
  in Behavior has a manifest test that reaches it, and Behavior lists every raise the
  implementation may contain; every fixture pins `t1` on the grid; the coverage floor is stated
  as the `backtest/engine.py` row of the full-suite run.

## Contract

Verbatim signatures the implementation must match exactly — no renaming, no signature drift, no
"improved" parameter order. If a signature here turns out to be wrong, that's a spec bug: STOP,
don't silently fix it in commit 2.

```python
def run_cpcv(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    event_returns: pd.Series,
    t1: pd.Series,
    config: "BacktestConfig",
    position_fn: Callable | None = None,
    sample_weight: pd.Series | None = None,
) -> BacktestResult:
    """Combinatorial purged cross-validation (AFML Ch.12) over
    C(config.n_groups, config.n_test_groups) splits, driven by
    CombinatorialPurgedKFold. t1 holds each event's end time, indexed by t0
    exactly like X: an explicit, required Series, never derived or defaulted.
    Returns a thin BacktestResult: the dense phi-column paths matrix from
    reconstruct_paths, the median per-path sharpe and median per-path psr
    scalars, config_hash, created_at, and gates=None."""
    ...
```

The parameter list is `run_walk_forward`'s, unchanged in name and order, so task-09's additive
`register_trial: bool = True` lands on both entry points the same way.

`BacktestResult`, `GateResult`, `GateState`, `_fit_predict_returns`, `_default_position_fn` and
`_check_aligned` are task-07's, used unchanged. **`BacktestResult` gains no field in this task.**

**Import additions for this task** (on top of task-07's; synthetic, ledger and storage imports
arrive in task-09 and must NOT appear here):

```python
import itertools

from research.validation.cpcv import CombinatorialPurgedKFold   # public (Q5)
from backtest.paths import reconstruct_paths
```

**`CombinatorialPurgedKFold` usage, pinned** — from `research/validation/cpcv.py` at PR #17:

```python
splitter = CombinatorialPurgedKFold(
    n_groups=config.n_groups,
    n_test_groups=config.n_test_groups,
    t1=t1,
    embargo_pct=config.embargo_pct,
)
for train_pos, test_pos in splitter.split(X):
    ...
# split(X) validates (t1 set; X.index equals t1.index; X.index strictly monotonic increasing),
# raising ValueError, then yields one (train_pos, test_pos) pair of integer position arrays per
# combination, in itertools.combinations(range(n_groups), n_test_groups) order. test_pos is the
# concatenation of the combination's groups' positions in ascending group order; train_pos is the
# kernel's purged-and-embargoed survivors (positions on both sides of the test groups).
```

**`reconstruct_paths`' signature, pinned:**

```python
def reconstruct_paths(
    per_split_group_returns: dict, n_groups: int, n_test_groups: int
) -> pd.DataFrame:
    """{split_idx: {group_id: pd.Series}} -> dense phi-column paths, columns 0..phi-1,
    index = the union of all groups' t0 (sorted)."""
```

## Behavior

Written for a competent engineer with full context on the codebase's conventions (AFML grounding,
fail-loud over silent fallback) but zero context on this module. Conventions are not restated here.

**1. Index-alignment validation (fail-loud).** First statement of `run_cpcv`: the same call
`run_walk_forward` makes, `_check_aligned(X, y=y, event_returns=event_returns, t1=t1,
sample_weight=sample_weight)`. Any mismatch raises `ValueError` before any split or fit. (The
splitter repeats the `t1` check; through `run_cpcv` it is never reached, which is fine — that line
belongs to `research/validation/cpcv.py`'s coverage, not this module's.)

**2. `position_fn` resolution.** As in `run_walk_forward`: `None` resolves to
`_default_position_fn` (signed-unit primary, Q4). `_fit_predict_returns` always receives a concrete
callable.

**3. The splitter drives the splits.** Construct `CombinatorialPurgedKFold` exactly as pinned in
the Contract and iterate `splitter.split(X)`. The engine does **no** purging or embargoing of its
own and does not call `_purge_embargo` from `run_cpcv` (CPCV is not anchored; there is no
strictly-before mask). The train set for each split is the splitter's `train_pos`, as yielded.
The splitter's strictly-monotonic `ValueError` propagates unchanged; the engine adds no monotonic
check of its own.

**4. Empty train is fail-loud.** If any split's `train_pos` is empty, raise `ValueError` before
fitting that split. The message must contain the words `empty train` (the test matches on them).
No silent skip — a skipped split would also leave `reconstruct_paths` without the split it needs.
With `n_test_groups < n_groups` no split has an empty **pre-purge** train set, so an empty
`train_pos` means purge and embargo consumed everything.

**5. One fit per split.** For each split, call
`_fit_predict_returns(estimator, X, y, event_returns, train_pos, test_pos, position_fn,
sample_weight)` once, with `test_pos` the full union of the split's test groups. Fit count =
`C(n_groups, n_test_groups)`. The seam clones the estimator per call (Q14); the caller's instance
is never fitted.

**6. Group-space re-split (Q5).** Compute the partition inline:
`group_positions = np.array_split(np.arange(len(X)), config.n_groups)`. Pair each split, by index,
with the same-index combination of `itertools.combinations(range(config.n_groups),
config.n_test_groups)`. For each group `g` in that combination, its block is
`bet_returns.loc[X.index[group_positions[g]]]`, where `bet_returns` is that split's seam output.
Collect `per_split_group_returns[split_idx] = {g: block, ...}`.

The engine adds **no runtime check** that the splitter's `test_pos` equals the union of
`group_positions` over the combination. That coupling is guarded at test time by
`tests/backtest/test_paths.py::TestPartitionEquivalenceWithCombinatorialPurgedKFold`; if it ever
broke, the `.loc` lookup would raise a pandas `KeyError`, not pass silently. A runtime check would
be an unreachable raise (see escalation triggers).

**7. Paths.** `paths = reconstruct_paths(per_split_group_returns, config.n_groups,
config.n_test_groups)`, used as returned: `phi = C(n_groups-1, n_test_groups-1)` integer columns
`0..phi-1`, index = the full `t0` timeline, dense, no NaN.

**8. Median scalars (Q13).** For each path column in column order, compute
`metrics.sharpe(paths[j].to_numpy())` and
`metrics.psr(paths[j].to_numpy(), sr_star=config.psr_benchmark)`. Then:

- `sharpe = float(np.median(path_sharpes))` — the median per-path Sharpe (Q13: the trial Sharpe
  recorded later is the median path Sharpe).
- `psr = float(np.median(path_psrs))` — the median per-path PSR (Q13: evaluate PSR per path, gate
  on the median).

`np.median` semantics are deliberate: with an even `phi` the value is the midpoint of the two
middle paths, not either path's own value. The two medians are taken independently, so they may
come from different paths. For CPCV these fields mean "median across paths"; for walk-forward they
mean "the single path". Say so in `run_cpcv`'s docstring.

**9. Assembling the result.** `BacktestResult(config_hash=config.config_hash(),
created_at=<pd.Timestamp at run time>, paths=paths, sharpe=..., psr=..., gates=None)`. `gates` is
`None` with exactly task-07's meaning (not assembled by this entry point; distinct from
`GateState.UNAVAILABLE`). Add `"run_cpcv"` to `engine.__all__`. Updating the module docstring's
"arrives in task-08" wording is allowed.

**10. Reserved for task-09 — do not implement here.** Per Q11, `run_cpcv` auto-appends a trial:
recorded Sharpe = the median path Sharpe (this task's `sharpe`), stored series = the per-event mean
across the phi paths. That lands in task-09 as the additive `register_trial: bool = True`
parameter, alongside the gate (median-path PSR >= `config.gate_threshold`) and the min-path PSR
report. This task adds no ledger parameter, computes no per-event mean, and registers nothing.

**Every raise, guard and branch `run_cpcv` may contain is listed above:** the alignment check (§1,
via `_check_aligned`), the `position_fn is None` resolution (§2), and the empty-train raise (§4).
The splitter's monotonic raise (§3) lives in `research/validation`. Nothing else.

## Numeric Oracles

Design-time, fixed values. These become the literal assertions in the commit-1 tests. They were
computed by hand enumeration of the combinations and the "j-th test-occurrence of group g -> path
j" rule, independent of `paths.py` and the engine.

### Test harness conventions

- **New test file.** All 12 tests live in `tests/backtest/test_engine_cpcv.py`, as module-level
  `def test_...` functions (the manifest check matches module-level `def` lines only). The file
  defines its own spy and fixtures; it does not import from `tests/backtest/test_engine.py`.
- **Sign spy.** A class subclassing `sklearn.base.BaseEstimator` with no constructor parameters
  (so `clone` can rebuild it). `fit(X, y, sample_weight=None)` appends
  `(id(self), X.index.copy(), sample_weight)` to a class-level list (reset before and after every
  test by an autouse fixture, because `clone` builds a fresh instance per split) and stores
  `side_ = float(np.sign(y.sum()))`. `predict(X)` returns `np.full(len(X), self.side_)`. Every
  fixture's train sets have a nonzero `y` sum by design, so `side_` is always `+1` or `-1`.
- **Train sets are read from the spy,** in fit-call order: call `i + 1` is split `i`
  (`i = 0..C(N,k)-1`, canonical combination order). Positions are compared as labels:
  `captured_index.equals(X.index[expected_positions])`.
- **Times.** `t0 = pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")`, called `T0..T(n-1)`.

### Fixture C — the core CPCV fixture

Used by every test except `cpcv_median_even_phi`.

```
n_events      = 12, t0 = T0..T11
t1            = t0 exactly (t1_k = t0_k): on the bar grid, zero-length, non-overlapping
config        : n_groups = 4, n_test_groups = 2, embargo_pct = 0.0, psr_benchmark = 0.1
                (other fields: n_wf_splits=1, n_sims=1, seed=0, burn_in=0, pbo_partitions=2,
                 gate_threshold=0.95, pbo_threshold=0.5)
groups        : g0=[0,1,2]  g1=[3,4,5]  g2=[6,7,8]  g3=[9,10,11]
y             = [+1,+1,+1,  +1,-1,-1,  +1,+1,+1,  +1,-1,-1]   group sums 3, -1, 3, -1
event_returns = [0.02,-0.01,0.03,  0.05,-0.04,0.01,  0.02,-0.03,0.04,  -0.02,0.03,0.01]
phi           = C(3,1) = 3
```

Splits, train sets (embargo 0, `t1 = t0`: purge removes only the test groups themselves) and the
spy's side for each:

| split | test groups | train positions | train `y` sum | side |
|---|---|---|---|---|
| 0 | (0,1) | `[6,7,8,9,10,11]` | 2 | +1 |
| 1 | (0,2) | `[3,4,5,9,10,11]` | -2 | -1 |
| 2 | (0,3) | `[3,4,5,6,7,8]` | 2 | +1 |
| 3 | (1,2) | `[0,1,2,9,10,11]` | 2 | +1 |
| 4 | (1,3) | `[0,1,2,6,7,8]` | 6 | +1 |
| 5 | (2,3) | `[0,1,2,3,4,5]` | 2 | +1 |

Path assignment (group `g`'s j-th occurrence, in split order, goes to path `j`):
g0 -> splits 0,1,2; g1 -> splits 0,3,4; g2 -> splits 1,3,5; g3 -> splits 2,4,5. So path 1 holds
g0 negated (split 1) and path 0 holds g2 negated (split 1); everything else is `+1 x
event_returns`. **Expected `paths` (rows T0..T11, columns 0,1,2):**

```
T0   0.02 -0.02  0.02      T6  -0.02  0.02  0.02
T1  -0.01  0.01 -0.01      T7   0.03 -0.03 -0.03
T2   0.03 -0.03  0.03      T8  -0.04  0.04  0.04
T3   0.05  0.05  0.05      T9  -0.02 -0.02 -0.02
T4  -0.04 -0.04 -0.04      T10  0.03  0.03  0.03
T5   0.01  0.01  0.01      T11  0.01  0.01  0.01
```

Per-path statistics (hand-computed; PSR with the full Bailey–LdP formula, bias-corrected skew,
non-excess kurtosis, `SR* = 0.1`). The PSR column is reference only and is not asserted: per
ADR-048, engine specs pin `psr` as a wiring assertion.

| path | mean | std (ddof=1) | Sharpe | PSR(0.1) |
|---|---|---|---|---|
| 0 | 0.0041666667 | 0.0296826651 | **0.1403737385** | **0.5523830866** |
| 1 | 0.0025000000 | 0.0298861476 | 0.0836507948 | 0.4783203286 |
| 2 | 0.0091666667 | 0.0284312035 | 0.3224157100 | 0.7522343526 |

Median Sharpe = 0.1403737385 (path 0); the mean, 0.1821467478, would be wrong. Median PSR =
0.5523830866 (path 0, reference only). Min-path PSR (path 1) is task-09's and is not asserted here.

### Fixture D — the even-phi fixture

Used only by `cpcv_median_even_phi`. Pins `np.median`'s midpoint for an even `phi`.

```
n_events      = 6, t0 = T0..T5, t1 = t0 exactly (on the grid)
config        : n_groups = 3, n_test_groups = 2, embargo_pct = 0.0, psr_benchmark = 0.0
                (other fields as Fixture C)
groups        : g0=[0,1]  g1=[2,3]  g2=[4,5]
y             = [+1,+1,  -1,-1,  +1,+1]
event_returns = [0.02,-0.01,  0.03,0.05,  -0.04,0.01]
splits        : 0=(0,1) train [4,5] side +1;  1=(0,2) train [2,3] side -1;  2=(1,2) train [0,1] side +1
phi           = C(2,1) = 2
path 0        = [ 0.02,-0.01, 0.03,0.05,  0.04,-0.01]   Sharpe 0.7905694150   PSR(0) 0.9399190059
path 1        = [-0.02, 0.01, 0.03,0.05, -0.04, 0.01]   Sharpe 0.2041241452   PSR(0) 0.6712099516
median Sharpe = 0.4973467801 (midpoint; the lower median 0.2041241452 would be wrong)
median PSR    = 0.8055644788 (reference only, not asserted; ADR-048)
```

### Oracle table

| Case | Input | Expected Output | Rationale / Source |
|---|---|---|---|
| `cpcv_one_fit_per_split_cloned` | Fixture C, one spy instance passed in | Spy fit log has exactly **6** entries; no entry's `id` equals `id(passed_in_instance)`; the passed-in instance has no `side_` attribute | §5. `C(4,2) = 6` fits, one per split; Q14 per-fold clone. |
| `cpcv_train_sets_exact` | Fixture C | Fit call `i+1`'s captured index = `X.index[train positions of split i]`, for all six rows of the split table above, in order | §3, §5. Train is the splitter's, both sides of the test groups, canonical combination order. |
| `cpcv_splitter_equivalence` | Fixture C with `embargo_pct = 0.1` (`dataclasses.replace`) | For every split, captured index equals `X.index[train_pos]` from a direct `CombinatorialPurgedKFold(n_groups=4, n_test_groups=2, t1=t1, embargo_pct=0.1).split(X)`; and literally, call 1 = `X.index[[7,8,9,10,11]]`, call 2 = `X.index[[4,5,10,11]]` | §3. Guards the splitter coupling and that `n_groups`, `n_test_groups`, `t1` and `embargo_pct` are all forwarded. `step = int(12 x 0.1) = 1`: split 0's g1 block `{T3: T5}` embargoes to `T6`, purging event 6; split 1's g0 block embargoes to `T3` (purges event 3) and g2 to `T9` (purges event 9). |
| `cpcv_paths_exact` | Fixture C | `paths.shape == (12, 3)`; `list(paths.columns) == [0, 1, 2]`; `paths.index.equals(X.index)`; no NaN; values equal the expected matrix above (`atol=1e-12`) | §6, §7. Exercises the group re-split and the path assignment end to end; split 1's `-1` side lands in path 1 for g0 and path 0 for g2. |
| `cpcv_scalars_median` | Fixture C | `result.sharpe == approx(0.1403737, abs=1e-6)`; `result.psr == approx(np.median([metrics.psr(paths[j].to_numpy(), sr_star=0.1) for j in 0..2]), abs=1e-12)` | §8. Median, not mean (mean Sharpe 0.1821); `sr_star = config.psr_benchmark = 0.1` is forwarded (with `sr_star = 0` the median PSR differs). See the PSR note below. |
| `cpcv_median_even_phi` | Fixture D | `paths.shape == (6, 2)`; `result.sharpe == approx(0.4973468, abs=1e-6)`; `result.psr == approx((psr_0 + psr_1) / 2, abs=1e-12)` where `psr_j = metrics.psr(paths[j].to_numpy(), sr_star=0.0)` | §8. `np.median` midpoint for even `phi`; a lower-median implementation gives 0.2041241. |
| `cpcv_forwards_sample_weight` | Fixture C plus `sample_weight = [1.0..12.0]` indexed as `X` | Fit call 1's captured weight values are exactly `[7, 8, 9, 10, 11, 12]` | §5, Q14: `sample_weight.iloc[train_pos]` with split 0's `train_pos = [6..11]`. |
| `cpcv_custom_position_fn` | Fixture C, `position_fn = lambda sides: sides * 2` | `paths` values equal exactly 2x the expected matrix (`atol=1e-12`) | §2, Q4: the seam is injectable through `run_cpcv`. |
| `cpcv_thin_result` | Fixture C | `result.gates is None`; `result.config_hash == config.config_hash()`; `isinstance(result.created_at, pd.Timestamp)`; `"run_cpcv" in backtest.engine.__all__` | §9. Thin result, same shape decision as walk-forward. |
| `cpcv_raises_on_misalignment` | Fixture C, two cases in one test: (a) `y` with its index shifted +1h; (b) `t1` with its index shifted +1h | each raises `ValueError` matching `must exactly equal`; the spy's fit log is empty | §1, at the public entry point. Case (b) pins `t1` into the engine's own alignment check (the match string is `_check_aligned`'s, not the splitter's). |
| `cpcv_raises_on_empty_train` | Fixture C with every `t1` set to `T11` (still on the grid) | raises `ValueError` matching `empty train`; the spy's fit log is empty | §4. Every block's max `t1` is `T11`, so every train event ends inside `[block start, T11]` and is purged: split 0's `train_pos` is empty. Makes §4's raise reachable, which 100% line coverage requires. |
| `cpcv_raises_on_non_monotonic_index` | Fixture C with `X`, `y`, `event_returns` and `t1` all reversed (`.iloc[::-1]`, still mutually aligned) | raises `ValueError` matching `monotonic`; the spy's fit log is empty | §3. The splitter's check propagates unchanged; no fit runs. Pins the engine's reliance on it. |

### PSR oracle note

Per ADR-048, `psr` in engine specs is a **wiring assertion**: the engine calls `metrics.psr` on
each path with `sr_star = config.psr_benchmark` and takes `np.median` of the per-path values.
`metrics.psr`'s numeric correctness is ADR-035's and is covered by its own tests. The PSR values
listed with Fixtures C and D (full Bailey–LdP formula, hand-evaluated) are reference only, for a
reviewer checking the fixtures; no test asserts them. The aggregation rule itself (median, with
the midpoint for even `phi`) is pinned by the exact Sharpe oracles in `cpcv_scalars_median` and
`cpcv_median_even_phi`, which use the same rule.

## Coverage reachability

The floor is the `backtest/engine.py` row (line coverage, `Miss = 0`) of the full-suite run, which
is what the Phase Gate reads (`coverage.json` `files["backtest/engine.py"]`). `scripts/test.sh`
ignores its arguments and runs every test, so task-07's 16 tests keep covering
`run_walk_forward` and the seam; task-08's 12 tests must cover every new line.

| `run_cpcv` part | Reached by |
|---|---|
| §1 `_check_aligned` call | every test; its raise by `cpcv_raises_on_misalignment` (already covered by task-07 too) |
| §2 `position_fn is None` resolution | every test except `cpcv_custom_position_fn` |
| §3 splitter construction and loop | every test; the monotonic raise by `cpcv_raises_on_non_monotonic_index` (research module's line) |
| §4 empty-train raise | `cpcv_raises_on_empty_train` |
| §5–§9 seam call, re-split, `reconstruct_paths`, medians, result | every nominal test |

A dry run of this spec (scratch implementation plus the 12 tests, sandbox Python 3.12 / pandas
3.0, so exploration only) passed all 12 alongside task-07's 16, with `backtest/engine.py` at
Miss 0. Docker remains the authoritative check.

## Definition of Done

- [ ] Commit 1: `tests/backtest/test_engine_cpcv.py` (new file) with exactly the 12 functions in
      `test_manifest`, red for the right reason: collection of that file fails with `ImportError`
      on `from backtest.engine import run_cpcv`. Task-07's 16 tests stay green.
- [ ] Commit 2: `backtest/engine.py` only. No test file touched. Docker green.
- [ ] Line coverage of `backtest/engine.py` is 100%: its row in `--cov-report=term-missing` of the
      full `scripts/test.sh` run shows `Miss = 0`. (Branch coverage is not enabled in
      `.coveragerc` and is not part of this criterion.) Zero pragmas — a line no manifest test
      reaches is an escalation, not a deletion candidate or a pragma.
- [ ] `scripts/test.sh` passes clean; the test count rises by exactly 12 over the integration
      branch.
- [ ] `backtest/engine.py` imports nothing from `backtest.ledger`, `backtest.storage`, or
      `backtest.synthetic` (those arrive in task-09). `backtest.paths` and
      `research.validation.cpcv` are now allowed.
- [ ] `run_walk_forward`, `_fit_predict_returns`, `_check_aligned`, `_default_position_fn` and the
      result dataclasses are byte-identical to the integration branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope

See `out_of_scope` in frontmatter above — the frontmatter list is authoritative for tooling. In
short: synthetic, gates, the min-path report, ledger registration and the cross-mode spy test are
task-09; `__init__.py` exports are task-10; `t1` grid validation and any `research/validation`
change are task-11; task-07's code and tests, `paths.py`, `metrics.py` and `config.py` are frozen;
parallelization and proba sizing stay deferred.

## Escalation Triggers

See `escalation_triggers` in frontmatter above. Hitting any of these is an automatic STOP per
PROTOCOL.md §5 — commit the WIP state and a `*.BLOCKED.md`, do not attempt to reason around it. In
particular: if the implementation seems to need any raise or guard Behavior does not list, that
is a spec gap to escalate, not a line to add.
