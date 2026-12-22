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
task_id: task-12
branch: feature/task-12-trial-identity
module: backtest/ledger.py      # floor file for the Phase Gate; backtest/storage.py also changes, see Identity
depends_on: [task-08]           # merged to the integration branch (feature/phase2-backtest) — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_trial_identity.py
    functions:
      - test_identity_fields_default_to_unnamed_candidate
      - test_strategies_sharing_a_config_count_separately
      - test_rerun_of_same_strategy_and_config_keeps_latest
      - test_cpcv_outranks_later_walk_forward
      - test_walk_forward_only_strategy_still_counts
      - test_benchmarks_excluded_from_every_reduction
      - test_benchmark_only_ledger_has_zero_trials
      - test_matrix_columns_labelled_by_strategy_and_config
      - test_identity_round_trips_through_storage

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to backtest/engine.py. Registration, the default strategy_id, the ledger path and the
     gates are task-09."
  - "Any change to tests/backtest/test_ledger.py or tests/backtest/test_storage.py. They are frozen and
     must stay green unedited."
  - "Any change to backtest/config.py. strategy_id is not a BacktestConfig field and config_hash() does
     not change."
  - "Storing the BacktestConfig recipe itself in the ledger."
  - "save_result and load_result. Verdicts stay keyed by config_hash alone."
  - "Reading ledgers written before this task. None exist, so there is no migration or fallback."
  - "Validating strategy_id or is_benchmark. No new raise."
  - "Running or adapting the EMA benchmark (ADR-050 point 2): S3."
  - ".gitignore, backtest/CLAUDE.md and QUEUE.md: edited by Sergio in the spec PR, not by the agent."

escalation_triggers:
  - "Any frozen test in test_ledger.py or test_storage.py fails or would need an edit."
  - "TrialRecord, _dedup_by_config_hash, append_trial or load_ledger on the integration branch differ
     from origin d178f9a."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-048, or
     ADR-050, ADR-052, ADR-053; or the Q1-Q15 lock. The dedup-key change to ADR-037 and ADR-038 stated
     in Identity is approved and is not this trigger."
  - "A new third-party dependency would be required."
  - "The implementation seems to need a raise, guard or branch that Behavior does not list. Do not add
     the line and do not pragma it: STOP."
  - "A trial ledger file with real trials is found anywhere in the repo."
---

# Task 12: trial identity and benchmark tag (`backtest/ledger.py`, `backtest/storage.py`)

## Identity

- **Modules:** `backtest/ledger.py` and `backtest/storage.py`. One contract, a record field and its
  persistence, so Sergio approved both files in one task (2026-12-21) as an exception to DEC-2. The
  Phase Gate floor reads only `module`; `storage.py` is covered by its own Definition of Done line.
- **Task branch:** `feature/task-12-trial-identity`
- **Depends on:** `task-08`. **Blocks:** `task-09`.
- **Why:** trials are deduped by `config_hash`, which covers the CV recipe and not the strategy. Five
  different estimators under one config count as `N = 1`, and a later walk-forward run replaces the
  CPCV trial of the same config. ADR-050 also requires a benchmark tag, and the record has none.
- **ADR effect (approved 2026-12-21):** the dedup key in ADR-037 and ADR-038 becomes
  `(strategy_id, config_hash)`.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`TrialRecord`** gains two fields, last, in this order. Existing fields and validation are unchanged:

```python
    returns: pd.Series
    strategy_id: str = ""        # "" = unnamed
    is_benchmark: bool = False   # True = ADR-050 benchmark run, never a candidate trial
```

**`backtest/ledger.py` helpers.** Rename the private `_dedup_by_config_hash` to `_dedup_trials` (same
parameter and return type) and add:

```python
def _rank(record) -> tuple:
    """Order records that share an identity: CPCV before walk-forward, then latest."""
```

`n_trials`, `sr_variance`, `assemble_matrix`, `append_trial` and `load_ledger` keep their signatures.
Both modules' `__all__` lists are unchanged.

## Behavior

**1. `_dedup_trials(records)`.** In this order:

- Empty `records` raises the existing `ValueError`, unchanged.
- Skip every record with `is_benchmark` true.
- Key the rest by `(strategy_id, config_hash)` and keep one record per key: the one with the highest
  `_rank`, where `_rank(record) = (record.mode == "cpcv", record.created_at)`. A CPCV record therefore
  beats a walk-forward record of the same key whatever their dates, and within a mode the latest wins.
  On an exact tie the first one seen stays, as today.

The result can be empty when every record is a benchmark. That is not an error here.

**2. Reductions.** `n_trials`, `sr_variance` and `assemble_matrix` all go through `_dedup_trials` and
are otherwise unchanged. For a benchmark-only ledger, `n_trials` returns `0`, and the other two raise
their existing "need >= 2" `ValueError`.

**3. Matrix column labels.** `assemble_matrix` labels a column `f"{strategy_id}:{config_hash}"`, or
just `config_hash` when `strategy_id` is `""`. Labels must be unique per key; labelling by hash alone
would silently drop strategies that share a config.

**4. Storage.** `append_trial` writes `strategy_id` and `is_benchmark` as two more `storer.attrs`
scalars. `load_ledger` reads both by direct key access and normalizes them with `str(...)` and
`bool(...)`, because pytables can return numpy scalars. Benchmark records are loaded like any other:
`load_ledger` still returns the full physical record.

**5. Docstrings.** Update wording in both modules that says trials are deduped by `config_hash`, and
say in `storage.py` that the trial ledger lives in its own file, `backtest/results/ledger.h5`, separate
from the results store. No path constant is added here.

**The new code contains no raise.** The only new branches are the benchmark skip and the label choice.

## Numeric Oracles

### Test harness

All nine tests are module-level functions in the new `tests/backtest/test_trial_identity.py`, which
imports nothing from other test modules. Records share `config_hash = "abc123def456"` and, unless a row
says otherwise, `mode="cpcv"`, `created_at="2026-01-01"`, and
`returns = [0.01, -0.02, 0.03, 0.01]` on four daily UTC timestamps from 2026-01-01.

`sr_variance` oracles are sample variances (`ddof=1`): `{1, 3}` gives 2.0; `{1, 2, 3, 4, 5}` gives 2.5.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `identity_fields_default_to_unnamed_candidate` | record built without the new fields | `strategy_id == ""`; `is_benchmark is False` | Contract |
| `strategies_sharing_a_config_count_separately` | strategies s1–s5, Sharpes 1–5 | `n_trials` 5; `sr_variance` 2.5 | §1. Keying by hash alone gives 1 |
| `rerun_of_same_strategy_and_config_keeps_latest` | "a" Sharpe 100 on 01-01, "a" Sharpe 1 on 01-02, "b" Sharpe 3; "a" records in both list orders | 2; 2.0 | §1 |
| `cpcv_outranks_later_walk_forward` | "a" CPCV Sharpe 1 on 01-01, "a" walk-forward Sharpe 100 on 01-02, "b" Sharpe 3; "a" records in both list orders | 2; 2.0 | §1. ADR-039: CPCV is the gate substrate |
| `walk_forward_only_strategy_still_counts` | "a" walk-forward Sharpe 100 on 01-01 and Sharpe 1 on 01-02, "b" CPCV Sharpe 3 | 2; 2.0 | §1, ADR-037 |
| `benchmarks_excluded_from_every_reduction` | "a" Sharpe 1, "b" Sharpe 3, benchmark "ema" Sharpe 50, and a benchmark also named "a", Sharpe 70, dated 2026-06-01 | 2; 2.0; matrix columns exactly `{"a:abc123def456", "b:abc123def456"}` | §1, §2, ADR-050 |
| `benchmark_only_ledger_has_zero_trials` | one benchmark record | `n_trials` 0; `sr_variance` and `assemble_matrix` raise `ValueError` matching `need >= 2` | §2 |
| `matrix_columns_labelled_by_strategy_and_config` | one unnamed record; "a" with returns doubled; `min_overlap=4` | shape (4, 2); columns `{"abc123def456", "a:abc123def456"}`; values [.01,-.02,.03,.01] and [.02,-.04,.06,.02] (1e-12) | §3 |
| `identity_round_trips_through_storage` | append `"RF(max_depth=5) on ['f']"`, benchmark `"ema"` and an unnamed record to a `tmp_path` file, then load | all three identities unchanged; `type(strategy_id) is str`; `type(is_benchmark) is bool`; `n_trials` 2 | §4 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Benchmark skip | `benchmarks_excluded…`, `benchmark_only…` |
| `_rank` and the keep-highest comparison | `rerun_of_same_strategy…`, `cpcv_outranks…` |
| Both label forms | `matrix_columns_labelled…` |
| Storage read and write | `identity_round_trips…` |

## Definition of Done

- [ ] Commit 1: `tests/backtest/test_trial_identity.py` only, with exactly the 9 manifest functions, all
      red because `TrialRecord` lacks the new fields (`TypeError` or `AttributeError`). The existing 811
      tests stay green.
- [ ] Commit 2: `backtest/ledger.py` and `backtest/storage.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the `backtest/ledger.py` **and** `backtest/storage.py` rows both
      show `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 9 over the integration branch.
- [ ] `test_ledger.py`, `test_storage.py` and `backtest/engine.py` are byte-identical to the integration
      branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
