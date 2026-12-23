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
task_id: task-15
branch: feature/task-15-asset-ledger
module: backtest/engine.py       # floor file for the Phase Gate; ledger.py, storage.py and metrics.py also change, see Identity
depends_on: [task-14]            # merged to the integration branch (feature/phase2-backtest) first — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_ledger_assets.py
    functions:
      - test_asset_round_trips_through_storage
      - test_same_strategy_on_two_assets_counts_twice
      - test_matrix_sums_returns_by_utc_day
      - test_matrix_day_ignores_the_index_timezone
      - test_matrix_needs_enough_common_days
      - test_matrix_rejects_mixed_assets
      - test_pbo_flat_trial_scores_zero_out_of_sample
      - test_pbo_flat_trial_scores_zero_in_sample
      - test_runs_record_their_asset
      - test_one_trial_per_asset_gates_without_pbo
      - test_pbo_uses_only_the_candidates_asset
      - test_trials_without_shared_events_still_gate

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than backtest/ledger.py, storage.py, metrics.py and engine.py."
  - "Any edit to an existing test file. They are frozen and must stay green unedited."
  - "Adding asset to BacktestConfig or to config_hash. It names the data, not the recipe."
  - "Adding asset to the run store payload. It stays in the ledger under the same trial_id (ADR-055)."
  - "Checking asset against a list of symbols, or normalizing its spelling."
  - "A new check that candidate and benchmark share an asset. The existing check that both cover the same
     events stays as it is."
  - "Any change in metrics.py other than the zero-variance handling inside pbo."
  - "Any change to how ties in the PBO ranking are ordered, or to the CSCV split itself."
  - "Any change to N, V, DSR, PSR, the benchmark gate, or the rules for which record wins within a key."
  - "asset on run_synthetic, which never registers a trial."
  - "The HDFStore track_times fix."
  - "QUEUE.md, backtest/CLAUDE.md and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "Task-14 is not merged to the integration branch."
  - "A backtest.h5 or ledger.h5 with real entries is found anywhere in the repo."
  - "Anything other than evaluate_gates and the tests calls assemble_matrix."
  - "Any existing test fails or would need an edit."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-048, ADR-050, or
     ADR-052 through ADR-058; or the Q1-Q15 lock. The changes to ADR-036, ADR-037 and ADR-054 stated in
     ADR-058 are approved and are not this trigger."
  - "A new third-party dependency would be required."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 15: one ledger, an asset on every trial, daily PBO

## Identity

- **Modules:** `backtest/ledger.py`, `backtest/storage.py`, `backtest/metrics.py` and `backtest/engine.py`.
  They are one contract (record the asset, store it, use it in the gate). It needs an exception to DEC-2, which
  Sergio gives by merging this spec. The Phase Gate floor reads only `module`; the other three are covered by
  their own Definition of Done line.
- **Task branch:** `feature/task-15-asset-ledger`
- **Depends on:** `task-14`.
- **Why (ADR-058):** PBO needs rows that all trials share. BTC and ETH trials share no events, so one trial on
  each makes `evaluate_gates` raise for both from then on. Different label settings on one asset also shrink
  the shared rows.
- **Must merge before S2 closes**, and before any real trial is registered.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`backtest/ledger.py`.** `TrialRecord` gains one field, last:

```python
    asset: str = ""              # traded symbol, e.g. "BTC/USD"; "" = unnamed
```

`n_trials`, `sr_variance` and `assemble_matrix` keep their signatures.

**`backtest/engine.py`.** `run_walk_forward` and `run_cpcv` gain one argument, last, after `ledger_path`:

```python
    asset: str = "",
```

`evaluate_gates` and `run_synthetic` keep their signatures. `storage.py` and `metrics.py` have no signature
change.

## Behavior

**1. Identity.** The dedup key becomes `(asset, strategy_id, config_hash)`. Which record wins within a key does
not change, and benchmarks are still skipped. `n_trials` and `sr_variance` therefore cover every asset, and one
strategy run on two assets is two trials.

**2. Storage.** `append_trial` writes `asset` as one more `storer.attrs` scalar. `load_ledger` reads it through
`str(...)`, like `strategy_id`.

**3. `assemble_matrix`.** After the existing dedup and the existing check for 2 trials:

- **One asset only.** If the remaining records hold more than one asset, raise `ValueError` containing
  `one asset`. Column labels do not include the asset, so two assets could otherwise overwrite each other.
- **Daily rows.** Each trial's returns are summed by the UTC day of the event start.
- **Common range.** Rows run daily from the latest first day to the earliest last day among the trials, both
  included. A day without bets holds 0.0.
- **Minimum.** `min_overlap` now counts days. The existing raise stays, with `overlap` in its message, and also
  covers trials with no days in common.
- **Index.** The matrix index is timezone-naive UTC midnights, whatever timezone the inputs carry. Read the
  days from `index.values`, which is already UTC. Calling `floor("D")` on a timezone-aware index would give
  local days.

Column labels do not change.

**4. `pbo`.** Inside each split, a trial whose returns have zero standard deviation gets a Sharpe of 0, in
sample and out of sample. Today it gets `NaN`, which is skipped in sample and sorts as the best rank out of
sample. Days without bets make this case common.

**5. Runs.** Both run functions pass `asset` through `_register_trial` to the `TrialRecord`. The docstrings say
to use the same symbol string as the data layer, such as `"BTC/USD"`. They also say that a blank or misspelled
asset puts the trial in a separate group for PBO.

**6. `evaluate_gates`.** DSR and PBO become separate decisions:

- **DSR** is UNAVAILABLE while the whole ledger holds fewer than 2 candidate trials, as today.
- **PBO** uses only records with the candidate's asset, which is read from the candidate's own ledger record.
  It is UNAVAILABLE, with `pbo_value` `None`, while that asset has fewer than 2 candidate trials.

`n_trials` and `sr_variance` on `GateResult` still describe the whole ledger. The verdict rule does not change,
so a verdict stays provisional while PBO is UNAVAILABLE.

**7. Docstrings.** Update every place in `ledger.py`, `storage.py` and `engine.py` that gives the dedup key as
`(strategy_id, config_hash)` or describes the inner join on `t0`, and the `pbo` docstring for §4. Cite ADR-058.

**Every raise the new code may contain:** the one-asset raise in §3.

## Numeric Oracles

### Test harness

All 12 tests are module-level functions in the new file, which imports nothing from other test modules. Import
`backtest.engine as engine`, `backtest.ledger as ledger`, `backtest.storage as storage` and
`from backtest import metrics`.

- **Records:** `config_hash="abc"`, `mode="cpcv"`, `created_at="2026-01-10"`, `sharpe=1.0` and
  `asset="BTC/USD"` unless a row says otherwise. Each has a unique `trial_id`.
- **Series A** (January 2026, UTC): 1st 10:00 .01, 1st 15:00 .02, 3rd 09:00 -.01, 5th 12:00 .04.
- **Series B:** 2nd 01:00 .03, 3rd 23:59 .01, 4th 00:00 .02, 6th 05:00 .05.
- **Engine data, `SignStub` and config:** the ones in `test_run_store.py`, copied. `pbo_partitions` is 2. A
  "shift" moves every `t0` and `t1` by that amount.

### Oracle table: ledger, storage and metrics

| Case | Input | Expected | Source |
|---|---|---|---|
| `asset_round_trips_through_storage` | one record with `"BTC/USD"`, one built without `asset` | the second's `asset` is `""`; both load back equal, and `type(...) is str` | §2 |
| `same_strategy_on_two_assets_counts_twice` | strategy `"a"` on BTC with Sharpe 100 (created on the 9th), on BTC with Sharpe 1, and on ETH with Sharpe 3 | `n_trials` 2; `sr_variance` 2.0 | §1 |
| `matrix_sums_returns_by_utc_day` | A and B with `min_overlap=4`; then A and A plus an extra 3rd 11:00 .05, with `min_overlap=5` | days 2 to 5: A `[0, -.01, 0, .04]`, B `[.03, .01, .02, 0]`; days 1 to 5: `[.03, 0, -.01, 0, .04]` and `[.03, 0, .04, 0, .04]` | §3 |
| `matrix_day_ignores_the_index_timezone` | A and B; then A and B with B's index converted to `America/Chicago` | equal frames | §3 |
| `matrix_needs_enough_common_days` | A and B with `min_overlap=5`; A and a trial on the 20th and 21st with `min_overlap=1` | both raise matching `overlap` | §3 |
| `matrix_rejects_mixed_assets` | strategy `"a"` on BTC and on ETH | raises matching `one asset` | §3 |
| `pbo_flat_trial_scores_zero_out_of_sample` | rows `[.02, .01, .01]`, `[.01, -.01, -.02]`, `[0, .02, .01]`, `[0, .01, -.005]`; S = 2 | λ `[ln(1/3), 0]`; PBO 1.0. Today the first λ is `ln 3` and PBO is 0.5 | §4 |
| `pbo_flat_trial_scores_zero_in_sample` | rows `[0, -.01]`, `[0, -.02]`, `[.01, -.01]`, `[.02, -.03]`; S = 2 | λ `[ln 2, ln 2]`; PBO 0.0. Today the losing trial is picked in the first split | §4 |

### Oracle table: engine

| Case | Input | Expected | Source |
|---|---|---|---|
| `runs_record_their_asset` | CPCV and walk-forward, each with `asset="BTC/USD"` and without | the ledger's `(mode, asset)` pairs are each mode with `""` and with `"BTC/USD"` | §5 |
| `one_trial_per_asset_gates_without_pbo` | strategy `"a"` on BTC, and on ETH shifted by 400 days | for both: `n_trials` 2, `dsr_value` set, PBO UNAVAILABLE with `pbo_value` `None`, verdict starts with `provisional_`. Today both raise | §6 |
| `pbo_uses_only_the_candidates_asset` | BTC `"a"` and `"b"` (`-sides`), ETH `"a"`, ETH benchmark `"ema"` (`is_benchmark=True`); `engine.pbo` wrapped to record its matrix | gating BTC `"a"`: `n_trials` 3, `sr_variance` equals that of the whole ledger, `pbo_value` set, and the matrix equals `assemble_matrix` of the BTC records. Gating ETH: PBO UNAVAILABLE, and `pbo` is not called again | §6 |
| `trials_without_shared_events_still_gate` | BTC `"a"`, and BTC `"b"` (`-sides`) shifted by 1 hour | no shared event starts; `pbo_value` is set. Today it raises | §3 |

## Coverage reachability

| New code | Reached by |
|---|---|
| One-asset raise | `matrix_rejects_mixed_assets` |
| Overlap raise, too few and none | `matrix_needs_enough_common_days` |
| Zero-variance handling, both halves | the two `pbo_flat_trial…` tests |
| PBO UNAVAILABLE while DSR is available | `one_trial_per_asset_gates_without_pbo` |
| PBO on one asset | `pbo_uses_only_the_candidates_asset` |
| `asset` default and explicit, both modes | `runs_record_their_asset` |

## Definition of Done

- [ ] Commit 1: `tests/backtest/test_ledger_assets.py` only, with exactly the 12 manifest functions. All 12 are
      red, each on its own and none at collection. The existing 886 tests stay green.
- [ ] Commit 2: the four modules under Identity only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the `ledger.py`, `storage.py`, `metrics.py` **and** `engine.py` rows
      show `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 12 over the integration branch: 886 to 898.
- [ ] Every existing test file is byte-identical to the integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
