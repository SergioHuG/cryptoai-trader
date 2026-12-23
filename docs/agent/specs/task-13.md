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
task_id: task-13
branch: feature/task-13-run-store
module: backtest/engine.py       # floor file for the Phase Gate; storage.py and __init__.py also change, see Identity
depends_on: [task-10, task-12]   # both merged to the integration branch (feature/phase2-backtest) first — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_run_store.py
    functions:
      - test_run_entry_round_trips_exactly
      - test_run_entries_are_append_only
      - test_load_run_entry_missing_raises
      - test_verdict_entries_append_only_in_time_order
      - test_load_verdict_entries_missing_raises
      - test_config_keyed_result_functions_are_gone
      - test_registered_runs_reload_equal
      - test_unregistered_and_synthetic_runs_are_not_saved
      - test_results_file_sits_beside_the_ledger_in_use
      - test_failed_run_save_leaves_the_trial_on_record
      - test_regating_reloaded_runs_matches_live
      - test_gate_evidence_recorded
      - test_gate_evidence_none_when_unavailable
      - test_save_verdict_requires_assembled_gates
      - test_verdict_snapshots_round_trip
      - test_snapshot_keeps_the_verdict_a_growing_ledger_changes
  - file: tests/backtest/test_storage.py
    functions: []                # approved edit to a frozen file; class methods only, see Test edits
  - file: tests/backtest/test_public_api.py
    functions: []                # approved edit to a frozen file; no function added, see Test edits

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to backtest/ledger.py, config.py, metrics.py, paths.py or synthetic.py."
  - "Any change to append_trial, load_ledger, TrialRecord, the trial dedup rules or the ledger file's contents."
  - "Any change to how a gate state or the verdict is computed. evaluate_gates only records more."
  - "Any edit to an existing test file beyond the two edits listed under Test edits. tests/backtest/conftest.py
     stays byte-identical."
  - "Saving synthetic or unregistered runs."
  - "Advisory metrics reporting (Sharpe-Lo, HHI, drawdown, time under water): queued for S3."
  - "Listing, searching or deleting stored runs, and any command-line tool."
  - "A repo-tracked config recipe (ADR-053) and the HDFStore track_times fix."
  - "Off-grid t1 and duplicate or unsorted t0 checks: task-11. Every t1 in this task's fixture is on the grid."
  - "QUEUE.md, backtest/CLAUDE.md, .gitignore and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "Task-10 is not merged to the integration branch, or tests/backtest/test_public_api.py there has no
     OWNERS dict or no length-11 assertion."
  - "Anything other than tests/backtest/test_storage.py calls save_result or load_result."
  - "A backtest.h5 or ledger.h5 with real entries is found anywhere in the repo."
  - "Any existing test outside the two listed edits fails or would need an edit."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-037, ADR-039
     through ADR-048, ADR-050, ADR-052 through ADR-055; or the Q1-Q15 lock. The changes to ADR-038 and
     ADR-054 stated in ADR-055 are approved and are not this trigger."
  - "A new third-party dependency would be required."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 13: run store and verdict snapshots

## Identity

- **Modules:** `backtest/storage.py`, `backtest/engine.py` and the export list in `backtest/__init__.py`.
  They are one contract (persist, use, expose), approved in one task by Sergio (2026-12-21) as an exception
  to DEC-2. The Phase Gate floor reads only `module`; the other two are covered by their own Definition of
  Done line.
- **Task branch:** `feature/task-13-run-store`
- **Depends on:** `task-10`, `task-12`.
- **Why (ADR-055):** the ledger keeps only the per-event mean, so a run's φ paths are lost when the session
  ends. The unused `save_result` is keyed by `config_hash`, which a candidate and its benchmark must share,
  so saving both keeps only one. DSR and PBO also change as the ledger grows, so a stored verdict must never
  pass for the current one.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP. Names of private
helpers not listed here are the builder's choice.

**`backtest/storage.py`.** Remove `save_result`, `load_result` and every helper or constant only they use.
Add:

```python
def append_run(trial_id: str, paths: pd.DataFrame, payload: dict, store_path: Path) -> None: ...
def load_run_entry(trial_id: str, store_path: Path) -> tuple[pd.DataFrame, dict]: ...
def append_verdict(trial_id: str, evaluated_at: pd.Timestamp, payload: dict, store_path: Path) -> None: ...
def load_verdict_entries(trial_id: str, store_path: Path) -> list[dict]: ...
```

`__all__` becomes `append_trial`, `load_ledger` and these four.

**`backtest/engine.py`.** `GateResult` gains seven fields, last, in this order. Existing fields are
unchanged:

```python
    dsr_value: float | None = None          # median per-path DSR
    pbo_value: float | None = None
    benchmark_psr: float | None = None      # median paired PSR against the benchmark
    n_trials: int | None = None             # N when the gates were assembled
    sr_variance: float | None = None        # V when the gates were assembled
    benchmark_trial_id: str | None = None
    evaluated_at: pd.Timestamp | None = None
```

New public functions, added to the engine's `__all__`:

```python
def load_run(
    trial_id: str, ledger_path: Path | None = None
) -> tuple[BacktestResult, BacktestConfig]: ...

def save_verdict(result: BacktestResult, ledger_path: Path | None = None) -> None: ...

def load_verdicts(trial_id: str, ledger_path: Path | None = None) -> list[GateResult]: ...
```

`run_walk_forward`, `run_cpcv`, `run_synthetic` and `evaluate_gates` keep their signatures. The engine
imports the four storage functions by name, because a test replaces `backtest.engine.append_run`.

**`backtest/__init__.py`.** Import `load_run`, `save_verdict` and `load_verdicts` from `backtest.engine` and
list them in `__all__` directly after `"evaluate_gates"`. That makes 14 names. Add them to the docstring as
their own group, with one sentence saying that a loaded run has no gates and that `evaluate_gates` gives the
current verdict.

## Behavior

**1. Storage layout.** Both kinds of entry live in one HDF5 file, with the module's existing compression
settings and `format="table"`:

| Entry | Key | Table body |
|---|---|---|
| Run | `/runs/trial_{trial_id}` | the `paths` matrix |
| Verdict | `/verdicts/trial_{trial_id}/at_{evaluated_at.value}` | a one-row Series holding `evaluated_at.value` |

- `payload` is stored as JSON text in one `storer.attrs` entry, never as a pickled dict. Pass the attribute
  through `str(...)` before parsing, because pytables can return `numpy.str_`.
- `paths` is stored without `data_columns`, as today: pytables rejects integer column labels there.

**2. Append-only.** `append_run` and `append_verdict` raise `KeyError` containing `append-only` when the key
already exists, and leave the stored entry unchanged. There is no overwrite option.

**3. Loading entries.**

- Both load functions raise `FileNotFoundError` when the file does not exist, and do not create it.
- `load_run_entry` raises `KeyError` naming the `trial_id` when there is no such run.
- `load_verdict_entries` returns the payloads for exactly that `trial_id`, oldest first by the integer in the
  key, whatever order they were appended in. With none, it raises `KeyError` naming the `trial_id`.

**4. Which file.** The run store is `backtest.h5` in the same directory as the ledger in use:
`ledger_path` when given, otherwise the engine's `DEFAULT_LEDGER_PATH`, read at call time. No new path
constant is added. The existing conftest redirect therefore covers the new file without an edit.

**5. Saving runs.** When a run is registered, the engine appends the ledger record first and the run second.
If the run save fails, the error propagates and the trial stays on record: a failed save never hides a trial
(ADR-037). The payload is:

| Key | Value |
|---|---|
| `created_at` | `result.created_at.isoformat()` |
| `sharpe`, `psr` | the result's scalars |
| `config` | `dataclasses.asdict(config)` |

Strategy, mode and the benchmark tag are not repeated here; they are in the ledger under the same
`trial_id`. With `register_trial=False` nothing is saved, so `run_synthetic` saves nothing.

**6. `load_run`.** Rebuilds the `BacktestConfig` from the payload and returns `(result, config)`.
`config_hash` comes from the rebuilt config, `gates` is `None` (ADR-047: not assembled) and
`null_percentile` is `None`. The pair can go straight back into `evaluate_gates`.

**7. `evaluate_gates` records its evidence.** Gate logic, call order and raises do not change.

- `n_trials` and `evaluated_at` (`pd.Timestamp.now(tz="UTC")`) are always set.
- `sr_variance`, `dsr_value` and `pbo_value` are `None` while `N < 2`.
- `benchmark_psr` and `benchmark_trial_id` are `None` without a benchmark.
- Each value is the one already compared with its threshold. Do not call `psr`, `deflated_sharpe` or `pbo`
  any extra time: frozen tests count those calls.

It still only returns a result. It does not write to the run store.

**8. `save_verdict`.** Raises `ValueError` containing `evaluate_gates` when `result.gates` is `None` or its
`evaluated_at` is `None`. Otherwise it appends one verdict entry holding every `GateResult` field: the four
states as their `.value`, `evaluated_at` as ISO text, the rest as they are. Saving the same evaluation twice
raises the append-only `KeyError`.

**9. `load_verdicts`.** Returns the saved `GateResult` objects, oldest first, each equal to the one saved.
Its docstring says they are historical records and that `evaluate_gates` gives the current verdict.

**10. Docstrings.** Rewrite the parts of the `storage.py` module docstring that describe
`/results/cfg_{config_hash}` and `load_result`, and update the engine's module docstring and
`_register_trial` to mention the run store. Cite ADR-055.

**Every raise the new code may contain:** append-only (§2, one line can serve both functions), missing file
and missing entry (§3), missing gates (§8). Everything else propagates.

## Test edits

Approved by Sergio, 2026-12-21. Nothing else in these two files changes.

**`tests/backtest/test_storage.py`**

- Import: drop `load_result` and `save_result`. Add `import backtest.storage as storage` and reach the new
  functions through it, so commit 1 does not break collection.
- `test_load_existing_store_with_no_trials_raises_key_error`: create the store with
  `storage.append_run("t1", paths, {}, store_path)`, and say `append_run` in its docstring.
- Delete class `TestSaveAndLoadResult` (6 tests). `test_run_store.py` covers the replacements.
- Rename the last class to `TestLedgerAndRunsCoexistence` and its test to
  `test_ledger_and_runs_coexist_in_same_store`. Save with
  `storage.append_run("t1", paths, {"psr": 0.5}, store_path)`, load with `storage.load_run_entry`, and assert
  one ledger record, equal paths and payload `{"psr": 0.5}`.

**`tests/backtest/test_public_api.py`**

- `OWNERS` gains `load_run`, `load_verdicts` and `save_verdict`, all owned by `backtest.engine`.
- The length assertion changes from 11 to 14.

## Numeric Oracles

### Test harness

All 16 new tests are module-level functions in `tests/backtest/test_run_store.py`, which imports nothing from
other test modules. Import `backtest.engine as engine` and `backtest.storage as storage`, and reach every new
name through them. Never import a new name directly: at commit 1 that breaks collection for the file.

- **`SignStub`, data and config:** exactly task-10's Fixture P. CPCV has 3 paths; `psr_benchmark` is 0.1.
- **Trio:** three registered CPCV runs under one config: candidate `"a"` (default `position_fn`), candidate
  `"b"` (`-sides`), and benchmark `"ema"` (`np.clip(sides, 0, None)`, `is_benchmark=True`).
- **Entry paths:** columns 0 and 1, values `[0.1, 0.2]` and `[1/3, -0.4]`, on two daily UTC timestamps from
  2026-01-01.
- **`TS1`, `TS2`:** 2026-01-01 UTC plus 1 and 2 microseconds.
- Frame comparisons use `check_exact=True, check_freq=False`. HDF5 does not keep the index `freq`.

PSR and DSR values are never asserted (ADR-048). Where a value is pinned, `engine.psr` or
`engine.deflated_sharpe` is replaced after the runs.

### Oracle table: storage

| Case | Input | Expected | Source |
|---|---|---|---|
| `run_entry_round_trips_exactly` | entry paths; payload `{"sharpe": 0.1 + 0.2, "psr": 0.5, "config": {"seed": 7, "embargo_pct": 0.0}, "none": None}` | equal frame; columns are `int`; equal payload; `type(seed) is int` | §1 |
| `run_entries_are_append_only` | append `t1`, then `t2` (paths doubled), then `t1` again (paths tripled) | third raises `KeyError` matching `append-only`; `t1` keeps its first paths and payload | §2 |
| `load_run_entry_missing_raises` | no file; then a file holding only `t1` | `FileNotFoundError` and no file created; `KeyError` matching `t2` | §3 |
| `verdict_entries_append_only_in_time_order` | `t1` at `TS2` `{"v": 2}`, `t1` at `TS1` `{"v": 1}`, `t10` at `TS1` `{"v": 10}`, then `t1` at `TS1` again | last raises `KeyError` matching `append-only`; loading `t1` gives `[{"v": 1}, {"v": 2}]` | §2, §3. `t10` guards against prefix matching |
| `load_verdict_entries_missing_raises` | no file; then a file holding only a run for `t1` | `FileNotFoundError` and no file created; `KeyError` matching `t1` | §3 |
| `config_keyed_result_functions_are_gone` | `backtest.storage` | no `save_result`, no `load_result`; `__all__` as a set is the six Contract names | ADR-055 |

### Oracle table: engine

| Case | Input | Expected | Source |
|---|---|---|---|
| `registered_runs_reload_equal` | a walk-forward run and the trio | candidate and benchmark share a `config_hash`; for the walk-forward run, `"a"` and `"ema"`, `load_run` gives an equal config, equal paths, equal `config_hash`, `created_at`, `sharpe`, `psr` and `trial_id`, and `None` for `gates` and `null_percentile` | §5, §6 |
| `unregistered_and_synthetic_runs_are_not_saved` | CPCV and walk-forward with `register_trial=False`; `run_synthetic` | the redirected ledger's directory is empty; `load_run("t1")` raises `FileNotFoundError` | §5 |
| `results_file_sits_beside_the_ledger_in_use` | one run with the default ledger; one with `tmp_path / "other" / "ledger.h5"` | `tmp_path / "backtest.h5"` exists; `other` holds exactly `ledger.h5` and `backtest.h5`; the default run is not found through the other ledger (`KeyError`); names and `st_mtime_ns` in the real `results/` are unchanged | §4 |
| `failed_run_save_leaves_the_trial_on_record` | `engine.append_run` replaced by a function raising `OSError("disk full")` | the run raises that `OSError`; the ledger holds one record, `strategy_id == "a"` | §5 |
| `regating_reloaded_runs_matches_live` | gate the live trio, then gate `load_run` copies of candidate and benchmark with the reloaded config | `GateResult`s equal once `evaluated_at` is made the same | §6 |
| `gate_evidence_recorded` | trio; `deflated_sharpe` returns 0.10, 0.95, 0.97 in turn; `psr` returns 0.5 at `sr_star == 0.1`, otherwise 0.20, 0.80, 0.90 in turn | `n_trials` 2; `sr_variance` 0.0394095729 (1e-9, the task-09 value); `dsr_value` 0.95; `benchmark_psr` 0.80; `pbo_value` equals `metrics.pbo(assemble_matrix(records, min_overlap=2), n_partitions=2)[0]`; `benchmark_trial_id` is the benchmark's; `evaluated_at` lies between timestamps taken before and after | §7, ADR-052 |
| `gate_evidence_none_when_unavailable` | one candidate, no benchmark | `n_trials` 1; `evaluated_at` set; the other five new fields `None` | §7 |
| `save_verdict_requires_assembled_gates` | a run with `gates=None`; the same run with a hand-built `GateResult` and no `evaluated_at` | both raise `ValueError` matching `evaluate_gates` | §8 |
| `verdict_snapshots_round_trip` | save an evaluation without a benchmark, then one with | `load_verdicts` equals `[first.gates, second.gates]`; the first's `benchmark` is `UNAVAILABLE`; saving the second again raises `KeyError` matching `append-only` | §8, §9 |
| `snapshot_keeps_the_verdict_a_growing_ledger_changes` | `deflated_sharpe` returns 0.9 when its third argument is 2, else 0.1; `pbo` returns `(0.0, None)`. Gate and save, register candidate `"c"` (clip), then reload and gate again | reloaded `gates` is `None`; saved snapshot: DSR PASS, `n_trials` 2; new evaluation: DSR FAIL, `n_trials` 3 | ADR-055. The reason for the design |

## Coverage reachability

| New code | Reached by |
|---|---|
| Append-only raise | `run_entries_are_append_only`, `verdict_entries_append_only…` |
| Missing file and missing entry, both load functions | the two `…_missing_raises` tests |
| `save_verdict` raise, both conditions | `save_verdict_requires_assembled_gates` |
| Ledger path default and explicit | `results_file_sits_beside…` |
| Evidence set and `None` | `gate_evidence_recorded`, `gate_evidence_none_when_unavailable` |
| `load_run`, `load_verdicts` | `registered_runs_reload_equal`, `verdict_snapshots_round_trip` |

## Definition of Done

- [ ] Commit 1: the three manifest test files only. Exactly 21 tests are red, each on its own and not at
      collection: all 16 in `test_run_store.py`, the 2 edited tests in `test_storage.py`, and the first 3 in
      `test_public_api.py`. The other 839 stay green.
- [ ] Commit 2: `backtest/storage.py`, `backtest/engine.py` and `backtest/__init__.py` only. No test file
      touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the `engine.py`, `storage.py` **and** `__init__.py` rows all show
      `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 10 over the integration branch (16 added, 6 deleted): 850 to 860.
- [ ] `tests/backtest/conftest.py` and every test file not in the manifest are byte-identical to the
      integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
