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
task_id: task-16
branch: feature/task-16-pbo-coverage
module: backtest/engine.py       # floor file for the Phase Gate; ledger.py also changes, see Identity
depends_on: [task-15]            # merged to the integration branch (feature/phase2-backtest) first — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_pbo_coverage.py
    functions:
      - test_trial_must_cover_three_quarters_of_the_candidates_days
      - test_coverage_counts_utc_days
      - test_candidate_represents_itself
      - test_other_assets_and_benchmarks_are_not_compared
      - test_trial_order_ignores_the_random_trial_ids
      - test_comparable_trials_share_half_the_candidates_days
      - test_short_trial_does_not_block_its_asset
      - test_short_trial_does_not_shrink_the_pbo_window
      - test_rerun_on_a_short_range_keeps_the_candidates_own_paths
      - test_pbo_unavailable_without_a_comparable_trial
      - test_pbo_trials_is_kept_in_a_snapshot

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than backtest/ledger.py and backtest/engine.py."
  - "Any edit to an existing test file. They are frozen and must stay green unedited."
  - "Any change to N, V, DSR, PSR, the benchmark gate, or the rules for which record wins within a key."
  - "Any change to what assemble_matrix returns or raises, other than the column order in Behavior §3, or to pbo."
  - "Making the 75% a BacktestConfig field or an argument. ADR-059 fixes it."
  - "Filling the missing days of a short trial with zeros. ADR-059 rejects it."
  - "Listing the trials that were left out. pbo_trials gives the count only."
  - "New names in backtest/__init__.py."
  - "scripts/test.sh and the pandas pin: Sergio's own PR."
  - "The HDFStore track_times fix."
  - "QUEUE.md, backtest/CLAUDE.md and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "backtest/ledger.py or backtest/engine.py on the integration branch differs from origin 21eefe2."
  - "A backtest.h5 or ledger.h5 with real entries is found anywhere in the repo."
  - "Any existing test fails or would need an edit."
  - "The implementation seems to need a raise. Behavior lists none. Do not add the line and do not pragma it:
     STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-048, ADR-050, or
     ADR-052 through ADR-059; or the Q1-Q15 lock. The change to ADR-058 stated in ADR-059 is approved and is
     not this trigger."
  - "A new third-party dependency would be required."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 16: PBO compares only trials with similar date coverage

## Identity

- **Modules:** `backtest/ledger.py` and `backtest/engine.py`. They are one contract (choose the trials, use them
  in the gate), approved in one task by Sergio (2026-12-23) as an exception to DEC-2. The Phase Gate floor
  reads only `module`; `ledger.py` is covered by its own Definition of Done line.
- **Task branch:** `feature/task-16-pbo-coverage`
- **Depends on:** `task-15`.
- **Why (ADR-059):** PBO uses the dates that all of an asset's trials share, so one short trial sets the window
  for all of them. With too few shared days, `evaluate_gates` raises for every trial on the asset. With just
  enough, nothing raises and PBO is close to noise. Re-running a strategy on a short range also replaces its full
  run in the matrix.
- **Must merge before S2 closes**, and before any real trial is registered.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`backtest/ledger.py`.** One new constant and one new public function, both added to `__all__`:

```python
MIN_PBO_COVERAGE = 0.75     # share of the candidate's days a trial must cover (ADR-059)

def comparable_trials(records: list, candidate: TrialRecord) -> list: ...
```

`n_trials`, `sr_variance` and `assemble_matrix` keep their signatures.

**`backtest/engine.py`.** `GateResult` gains one field, last:

```python
    pbo_trials: int | None = None           # trials PBO compared, candidate included
```

No function signature in `engine.py` changes. The engine imports `comparable_trials` by name.

## Behavior

**1. `comparable_trials`.** `candidate` is one of `records`. The result is the list of records PBO may compare:

- **Same asset.** Take the records with the candidate's `asset` and apply the existing dedup, which also skips
  benchmarks.
- **The candidate represents itself.** Where a surviving record has the candidate's `strategy_id` and
  `config_hash`, put `candidate` in its place, even if a later run had replaced it.
- **Coverage.** Keep a record only if the days it shares with the candidate are at least `MIN_PBO_COVERAGE` times
  the candidate's days. Exactly 75% is enough.
- **Order.** Keep the dedup order (§3), with the candidate in its survivor's position.

A record's days run from the UTC day of its first event start to the UTC day of its last, both included. Days
without bets count. Shared days are the overlap of two such ranges, and disjoint ranges share none.

The candidate always covers itself, so a registered candidate's result always contains it. The function raises
nothing of its own.

**2. `evaluate_gates`.** Find the candidate's record by `trial_id`, as today, and call `comparable_trials` on the
full ledger.

- **Fewer than 2 comparable trials:** PBO is UNAVAILABLE and `pbo_value` is `None`.
- **Otherwise:** `pbo(assemble_matrix(...))` runs on the comparable trials only.
- **`pbo_trials`** is always set to the number of comparable trials, so it is 1 when only the candidate is left.

`n_trials`, `sr_variance` and the DSR still use the whole ledger. A candidate whose own range is shorter than
`pbo_partitions` days still raises from `assemble_matrix`, which affects only that candidate.

**3. Fixed trial order.** `_dedup_trials` returns its survivors sorted by their key, `(asset, strategy_id,
config_hash)`. Today they come in the order the store returns them, which follows the random `trial_id`. PBO
breaks ties by column order, so running the same trials again can move PBO slightly. Which record survives does
not change. Update the docstring, which says that the order is not significant.

**4. UTC days without `index.values`.** `_daily_returns` reads `returns.index.values`, which pandas has deprecated
for timezone-aware indexes. Put the day lookup in one private helper and use it both there and in §1:

```python
pd.to_datetime(index, utc=True).tz_convert(None).normalize()
```

It gives the same timezone-naive UTC midnights for aware and naive indexes. Results do not change, so no new test
covers this: `test_matrix_day_ignores_the_index_timezone` and `test_exact_inner_join_alignment` already guard it.
The warning does not appear on pandas 2.3.3, the pinned version.

**5. Docstrings.** Cite ADR-059 in each:

- `ledger.py` module docstring: which trials PBO compares, and that N and V still count the rest.
- `comparable_trials`: the coverage rule, how days are counted, and that the candidate represents itself.
- `evaluate_gates`: the PBO bullet, and `pbo_trials` in the list of recorded evidence.
- `_daily_returns`: drop the sentence about `index.values`.

**Every raise the new code may contain:** none.

## Numeric Oracles

### Test harness

All 11 tests are module-level functions in the new file, which imports nothing from other test modules. Import
`backtest.engine as engine`, `backtest.ledger as ledger` and `backtest.storage as storage`, and reach every new
name through them. Never import a new name directly: at commit 1 that breaks collection for the file.

- **Records:** `config_hash="abc"`, `mode="cpcv"`, `sharpe=1.0`, `created_at="2026-02-01"`, `asset="BTC/USD"` and
  a unique `trial_id` unless a row says otherwise. Compare results by `trial_id` or `strategy_id`, never with `==`
  on records, because a record holds a Series. Compare them as sets, except in the order test.
- **`span(a, b)`:** a record's returns with two events only, at 12:00 UTC on day `a` and day `b`, valued .01 and
  -.02. Day 1 is 2026-01-01; days outside 1 to 31 run into the neighbouring months.
- **Engine runs:** `run_cpcv` with the `SignStub`, `y`, `event_returns` and config of `test_run_store.py`, copied,
  and `asset="BTC/USD"`. `pbo_partitions` is 2. The 12 events start at 2026-01-03 00:00 UTC with `t1 = t0`.
  - **Full:** events one day apart, so 12 days.
  - **Short, 1 h apart:** 1 day. **Short, 8 h apart:** 4 days.
  - `"b"` always uses `-sides`. The others use the default `position_fn`.

### Oracle table: ledger

| Case | Input | Expected | Source |
|---|---|---|---|
| `trial_must_cover_three_quarters…` | candidate `span(11, 18)`, 8 days, so 6 are needed. Others, in order: (11, 16), (11, 15), (5, 25), (13, 20), (14, 21), (9, 16), (8, 15), (25, 40). Then a 9-day candidate `span(11, 19)` with (11, 16) and (11, 17) | kept: the candidate, (11, 16), (5, 25), (13, 20), (9, 16). They share 6, 8, 6 and 6 days; the rest share 5, 5, 5 and 0. Then: the candidate and (11, 17), because 7 days are needed | §1 |
| `coverage_counts_utc_days` | candidate `span(1, 4)`, so 3 days are needed. One trial with events at 05:00 UTC on the 3rd and 12:00 UTC on the 4th; one with `span(2, 4)`. Both indexes in `America/Chicago` | only `span(2, 4)` is kept. The first covers 2 UTC days but 3 Chicago days | §1, §4 |
| `candidate_represents_itself` | `"a"` on `span(1, 20)`; `"a"` again on `span(1, 3)`, created a day later; `"b"` on `span(1, 20)` | candidate full `"a"`: full `"a"` and `"b"`. Candidate short `"a"`: short `"a"` and `"b"`. Candidate `"b"`: only `"b"` | §1 |
| `other_assets_and_benchmarks…` | all on `span(1, 20)`: BTC `"a"`; ETH `"a"` and `"b"`; BTC benchmark `"ema"` | candidate BTC `"a"`: only itself | §1 |
| `trial_order_ignores…` | `"c"`, `"a"` and `"b"`, all on `span(1, 20)`, in each of their 6 orders; candidate `"c"` | `comparable_trials` gives `"a"`, `"b"`, `"c"`, and the `assemble_matrix` columns are `a:abc`, `b:abc`, `c:abc`, every time | §3 |
| `comparable_trials_share_half…` | see below | `assemble_matrix(trials, min_overlap=16)` never raises | ADR-059, the reason for 75% |

**`comparable_trials_share_half_the_candidates_days`.** `rng = np.random.default_rng(0)`, 100 rounds. The candidate
is `span(1, 32)`. Each of 8 other trials starts on day `a = rng.integers(-15, 25)` and ends on day
`a + rng.integers(5, 60)`, drawn in that order. Call `assemble_matrix` whenever 2 or more trials are comparable.
Assert that more than 100 other trials were kept in total, so the check is not empty.

### Oracle table: engine

| Case | Input | Expected | Source |
|---|---|---|---|
| `short_trial_does_not_block_its_asset` | full `"a"` and `"b"`; gate `"a"`; register `"short"`, 1 h apart; gate `"a"` again | same `pbo_value`; `pbo_trials` 2 both times; `n_trials` 2, then 3; `sr_variance` equals that of the whole ledger. Gating `"b"` gives `pbo_trials` 2. Gating `"short"` raises matching `overlap`. Today all three raise | §2 |
| `short_trial_does_not_shrink_the_pbo_window` | full `"a"` and `"b"`, and `"short"`, 8 h apart; `engine.pbo` wrapped to record its matrix | matrix shape (12, 2); `pbo_trials` 2; `n_trials` 3. Today it is (4, 3), with no error | §2 |
| `rerun_on_a_short_range_keeps…` | full `"a"` and `"b"`; gate `"a"`; run `"a"` again 8 h apart; gate the first `"a"` again, recording the matrix each time | equal matrices and `pbo_value`; `pbo_trials` 2; `n_trials` 2 | §1, §2 |
| `pbo_unavailable_without…` | full `"a"`, and `"short"`, 8 h apart | PBO UNAVAILABLE, `pbo_value` `None`, `pbo_trials` 1, `n_trials` 2, `dsr_value` set, verdict starts with `provisional_` | §2 |
| `pbo_trials_is_kept_in_a_snapshot` | full `"a"` and `"b"`; gate `"a"`, `save_verdict`, `load_verdicts` | the loaded `GateResult` equals the saved one, and its `pbo_trials` is 2 | ADR-055 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Coverage kept and dropped | `trial_must_cover_three_quarters…` |
| Candidate substitution | `candidate_represents_itself` |
| UTC day helper | `coverage_counts_utc_days` |
| Sorted dedup | `trial_order_ignores…` |
| PBO UNAVAILABLE and computed | `pbo_unavailable_without…`, `short_trial_does_not_block…` |

## Definition of Done

- [ ] Commit 1: `tests/backtest/test_pbo_coverage.py` only, with exactly the 11 manifest functions. All 11 are
      red, each on its own and none at collection. The existing 898 tests stay green.
- [ ] Commit 2: `backtest/ledger.py` and `backtest/engine.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the `ledger.py` **and** `engine.py` rows show `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 11 over the integration branch: 898 to 909.
- [ ] `index.values` no longer appears in `backtest/ledger.py`.
- [ ] Every existing test file is byte-identical to the integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
