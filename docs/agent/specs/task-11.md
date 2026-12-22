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
task_id: task-11
branch: feature/task-11-purge-event-times
module: research/validation/purge.py
depends_on: [task-13]   # no code dependency; pins the test count. Merged to feature/phase2-backtest first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/validation/test_purge_event_times.py
    functions:
      - test_kernel_purges_block_ending_between_events
      - test_kernel_embargo_counts_events_after_block_end
      - test_kernel_uses_latest_t1_in_block
      - test_kernel_mixes_on_and_off_event_blocks
      - test_splitters_exclude_own_test_rows
      - test_walk_forward_purges_overlap_before_block
      - test_missing_t1_raises
      - test_t1_before_t0_raises
      - test_duplicate_t0_raises
      - test_unsorted_t0_raises
      - test_labels_pipeline_output_matches_reference

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than research/validation/purge.py. splitters.py, cpcv.py, cv.py and
     backtest/engine.py get the fix through the kernel and stay byte-identical."
  - "Any edit to an existing test file. They are frozen and must stay green unedited."
  - "A bars argument on any public function, or any other signature change."
  - "Raising, warning or logging because a t1 is not an event start time. That is valid input (ADR-056)."
  - "Changing any t1 value, or dropping rows for the caller."
  - "Any change to get_embargo_times or get_train_times, including their existing raises and messages."
  - "The splitters' own monotonic check and its message. It runs before the kernel and stays as it is."
  - "Bumping BacktestConfig.schema_version. No trial is registered, so no recorded result changes meaning."
  - "QUEUE.md and the CLAUDE.md files: edited by Sergio, not by the agent."

escalation_triggers:
  - "_purge_embargo, get_embargo_times or get_train_times on the integration branch differ from origin 67b6802."
  - "A caller of _purge_embargo passes a bars argument that is not its own event index."
  - "Any existing test fails or would need an edit."
  - "The implementation seems to need a raise, guard or branch that Behavior does not list. Do not add the
     line and do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-024 through ADR-048, ADR-050,
     or ADR-052 through ADR-056."
  - "A new third-party dependency would be required."
  - "A trial ledger file with real trials is found anywhere in the repo."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 11: purge kernel handles `t1` between events (`research/validation/purge.py`)

## Identity

- **Module:** `research/validation/purge.py`
- **Task branch:** `feature/task-11-purge-event-times`
- **Depends on:** `task-13`, only so the test counts below are exact.
- **Why (ADR-056):** the kernel finds each test block's end by exact match in `bars`, and every caller passes
  its event index. The labels pipeline returns `t1` as bar times, which often fall between events. The lookup
  then gives `NaT`, every comparison with `NaT` is false, and purge and embargo are silently off for that
  block. Even the block's own test rows can stay in the training set.
- **Must merge before S2 closes** (Sergio, 2026-12-21).

## Contract

`_purge_embargo` keeps its signature, return type and privacy. Add one private helper:

```python
def _check_event_times(t1: pd.Series) -> None:
    """Raise ValueError unless t0 is unique and increasing, and every t1 is present and not before its t0."""
```

`__all__` is unchanged.

## Behavior

**1. Checks.** `_purge_embargo` calls `_check_event_times(t1)` first. The helper raises `ValueError`, in this
order:

| Condition | Message contains |
|---|---|
| `t1.index` has duplicates or is not increasing | `unique and strictly increasing` |
| any `t1` is `NaT` | `missing t1` |
| any `t1` is earlier than its own `t0` | `earlier than its t0` |

`t1 == t0` is valid: many existing fixtures use zero-length events. Compare the Series with its index directly
(`t1 < t1.index`), which stays timezone-aware and vectorized.

**2. Finding the block's end.** For each row of `test_times`, find the last event at or before the block's
maximum `t1`:

```python
position = bars.searchsorted(end, side="right") - 1
```

The embargoed end of the block is `get_embargo_times(bars, embargo_pct)` at that position. It replaces the
exact-match lookup, and `get_train_times` then runs as today with the same block starts.

- **`t1` on an event:** the position is that event, so the result is exactly today's.
- **`t1` between events:** purge covers every event that starts up to the true end, and embargo covers the next
  `int(len(bars) * embargo_pct)` events after it. Every start time is in `bars`, so no event starts between the
  position found and the true end. Using that position therefore purges the same events as the true end would.
- **`t1` after the last event:** the position is the last event. The existing tail clamp applies.
- **The position is never -1:** a block's start is one of its events, and §1 guarantees no `t1` is earlier than
  its `t0`. Do not add a guard for it.

**3. Who gets this.** `PurgedKFold`, `CombinatorialPurgedKFold` and `run_walk_forward` all call the kernel and
do not change. Both splitters check for an increasing index before they reach it, so unsorted `t0` still raises
their own message. Duplicates pass that check and are now stopped by §1. The splitters are generators, so they
raise when iterated.

**4. Docstrings.** In the module and `_purge_embargo` docstrings:

- say that `bars` is the caller's event index, so embargo is counted in events, not price bars;
- say that a `t1` between events is valid, and cite ADR-056;
- add a Raises section for §1.

**Every raise the new code may contain:** the three in §1.

## Numeric Oracles

All positions below are worked out by hand from the fixture.

### Test harness

All 11 tests are module-level functions in the new file, which imports nothing from other test modules.

- **Fixture H:** `T` = 12 hourly UTC timestamps from 2026-01-01 00:00. By default `t1 = T + 30 min`, so no `t1`
  is an event. Rows below name the `t1` values they move.
- **Kernel call:** a block `(a, b)` is one `test_times` row, index `T[a]`, value the maximum `t1` over positions
  `a` to `b`. `bars` is `t1.index`. Expected values are the surviving positions. An `embargo_pct` of 0.2 is 2
  events and 0.1 is 1 event.
- **`SpyEstimator`:** a `BaseEstimator` with no constructor parameters. `fit` appends the training rows' `"f"`
  values, as integers, to a class-level list; `predict` returns ones. `X` has one column, `"f"`, holding 0 to 11.
- **Walk-forward config:** `n_groups=4, n_test_groups=2, n_wf_splits=2, embargo_pct=0.0, n_sims=1, seed=0,
  burn_in=0, pbo_partitions=2, psr_benchmark=0.0, gate_threshold=0.95, pbo_threshold=0.5`. Always pass
  `register_trial=False`. `y` is all 1, and `event_returns = [.01, -.02, .03, .01, -.01, .02, .03, -.02, .01,
  .02, -.03, .01]`. The test blocks are positions 4–7 and 8–11.
- **All callers:** the four raise tests each run the same bad `t1` through the kernel, `PurgedKFold(3)`,
  `CombinatorialPurgedKFold(4, 2)` and `run_walk_forward`, all with zero embargo. Wrap the splitters in `list(...)`.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `kernel_purges_block_ending_between_events` | block (4, 6), embargo 0 | `[0, 1, 2, 3, 7, 8, 9, 10, 11]` | §2. Today: all 12 survive |
| `kernel_embargo_counts_events_after_block_end` | block (4, 6), embargo 0.2; block (8, 10), embargo 0.2 | `[0, 1, 2, 3, 9, 10, 11]`; `[0, …, 7]` | §2. The second one clamps at the last event |
| `kernel_uses_latest_t1_in_block` | event 5's `t1` moved to `T[8] + 30 min`; block (4, 6); embargo 0, then 0.2 | `[0, 1, 2, 3, 9, 10, 11]`; `[0, 1, 2, 3, 11]` | §2. The latest `t1` is not the last event's |
| `kernel_mixes_on_and_off_event_blocks` | event 8's `t1` moved to `T[8]`; blocks (2, 3) and (7, 8); embargo 0.1 | `[0, 1, 5, 6, 10, 11]` | §2, one block on an event and one off |
| `splitters_exclude_own_test_rows` | `PurgedKFold(3)`, embargo 0.1; `CombinatorialPurgedKFold(4, 2)`, embargo 0 | folds: test 0–3 trains on 5–11, test 4–7 on 0–3 and 9–11, test 8–11 on 0–7. CPCV: 6 splits, each training on exactly the non-test rows | §3 |
| `walk_forward_purges_overlap_before_block` | event 3's `t1` moved to `T[4] + 30 min` | the two fits see `[0, 1, 2]` and `[0, …, 7]` | §3, ADR-045. Today the first fit also sees 3 |
| `missing_t1_raises` | event 11's `t1` is `NaT` | all four callers raise, matching `missing t1` | §1 |
| `t1_before_t0_raises` | event 9's `t1` is `T[9] - 30 min` | all four callers raise, matching `earlier than its t0` | §1 |
| `duplicate_t0_raises` | event 9 starts at `T[8]`; `t1` = start + 30 min | all four callers raise, matching `unique and strictly increasing` | §1 |
| `unsorted_t0_raises` | events 8 and 9 swapped; `t1` = start + 30 min | kernel and walk-forward match `unique and strictly increasing`; both splitters match `strictly monotonic` | §1, §3 |
| `labels_pipeline_output_matches_reference` | see below | every split's training positions equal the reference, and none is a test position | ADR-056. The real producer of `t1` |

**`labels_pipeline_output_matches_reference`.** This is the case the older fixtures missed.

- **Prices:** `rng = np.random.default_rng(0)`. Draw the bar gaps first, `rng.integers(1, 1200, 1500)`, and
  cumulate them as seconds from 2026-01-01 UTC. Then
  `close = 100 * exp(cumsum(rng.normal(0, 0.002, 1500)))`.
- **Labels:** `build_triple_barrier_labels` with `LabelConfig(kappa=2.0, ewma_span=50, pt_mult=1.5,
  sl_mult=1.5, max_hp=20, min_ret=0.0)`. Use its `t1` column and index.
- **Preconditions, asserted:** at least 100 events; at least one `t1` is not an event; `step = int(n * 0.02)` is
  at least 1.
- **Splits:** `PurgedKFold(5)` and `CombinatorialPurgedKFold(6, 2)`, both with embargo 0.02.
- **Reference:** plain Python loops in the test file, with no call to `purge.py`. For each test block, `end` is
  its largest `t1`. Drop every event with `t0 <= end` and `t1 >= block start`, then drop the first `step` events
  with `t0 > end`. Blocks come from `np.array_split`, and CPCV combinations from `itertools.combinations`.

## Coverage reachability

| New code | Reached by |
|---|---|
| Duplicate or unsorted raise | `duplicate_t0_raises`, `unsorted_t0_raises` |
| Missing `t1` raise | `missing_t1_raises` |
| `t1` before `t0` raise | `t1_before_t0_raises` |
| Position lookup | every other test |

## Definition of Done

- [ ] Commit 1: `tests/research/validation/test_purge_event_times.py` only, with exactly the 11 manifest
      functions. All 11 are red, each on its own assertion or missing raise and none at collection. The existing
      860 tests stay green.
- [ ] Commit 2: `research/validation/purge.py` only. No test file touched. Docker green.
- [ ] The `research/validation/purge.py` row of the full `scripts/test.sh` run shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 11 over the integration branch: 860 to 871.
- [ ] Every other file in `research/` and `backtest/`, and every existing test file, is byte-identical to the
      integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
