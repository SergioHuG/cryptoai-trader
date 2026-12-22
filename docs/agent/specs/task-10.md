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
task_id: task-10
branch: feature/task-10-public-api
module: backtest/__init__.py
depends_on: [task-09, task-12]   # both merged to the integration branch (feature/phase2-backtest) — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_public_api.py
    functions:
      - test_all_is_the_locked_export_list
      - test_exports_are_the_owning_module_objects
      - test_nothing_else_is_public
      - test_package_run_follows_engine_ledger_redirect
      - test_import_loads_no_seam_or_live_stack
      - test_live_stack_does_not_import_backtest

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a backtest/ module other than backtest/__init__.py."
  - "Any change to an existing test file, including tests/backtest/conftest.py and
     tests/test_import_boundary.py. They are frozen and must stay green unedited."
  - "Exporting DEFAULT_LEDGER_PATH, or any alias, copy, property or accessor for it."
  - "Exporting save_result or load_result. Verdict persistence and its storage key are task-13."
  - "Exporting anything from backtest.metrics, backtest.paths or backtest.synthetic, or the ledger
     reductions n_trials, sr_variance and assemble_matrix. They stay importable from their own modules."
  - "Lazy loading: no module-level __getattr__ or __dir__, and no import inside a function."
  - "Advisory metrics reporting (Sharpe-Lo, HHI, drawdown, time under water): queued for S3."
  - "Off-grid t1 and duplicate or unsorted t0 checks: task-11. Every t1 in this task's fixture is on the grid."
  - "The HDFStore track_times fix in backtest/storage.py."
  - "QUEUE.md, backtest/CLAUDE.md and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "Any name in the Contract is missing from its owning module on the integration branch, or
     backtest/__init__.py there holds anything besides its one comment line."
  - "The import in the Contract raises a circular import error."
  - "Any existing test fails or would need an edit."
  - "test_live_stack_does_not_import_backtest is not green at commit 1. That means a live-stack module
     already imports backtest, which is a design question."
  - "The implementation seems to need a raise, guard, function, class or branch. Do not add the line and
     do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-008, ADR-029 through ADR-048,
     ADR-050, ADR-052, ADR-053 or ADR-054; or the Q1-Q15 lock."
  - "A new third-party dependency would be required."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 10: `backtest/__init__.py` public API

## Identity

- **Module:** `backtest/__init__.py`, today a single comment line.
- **Task branch:** `feature/task-10-public-api`
- **Depends on:** `task-09`, `task-12`.
- **Why:** last module of the ADR-030 layout. Callers get one import point for running a backtest,
  gating it and reading the trial ledger.
- **Relation to the build sequence:** this is its "Task 8 — `__init__.py`", with two approved
  differences (Sergio, 2026-12-21):
  - Four names that came later are added: `evaluate_gates`, `GateResult`, `GateState`, `TrialRecord`.
  - The tests go in a new file, `tests/backtest/test_public_api.py`. The existing boundary test is frozen.

## Contract

Below the docstring, `backtest/__init__.py` holds exactly this and nothing else:

```python
from backtest.config import BacktestConfig
from backtest.engine import (
    BacktestResult,
    GateResult,
    GateState,
    evaluate_gates,
    run_cpcv,
    run_synthetic,
    run_walk_forward,
)
from backtest.ledger import TrialRecord
from backtest.storage import append_trial, load_ledger

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "run_walk_forward",
    "run_cpcv",
    "run_synthetic",
    "evaluate_gates",
    "GateResult",
    "GateState",
    "TrialRecord",
    "append_trial",
    "load_ledger",
]
```

Do not add `from __future__ import annotations`: it would put a public name, `annotations`, in the
package namespace and fail `test_nothing_else_is_public`.

## Behavior

**1. Re-export only.** Each exported name is the same object as in its owning module. No wrapper,
subclass, alias or default is introduced, and there is no raise and no branch.

**2. The ledger path stays in the engine.** `DEFAULT_LEDGER_PATH` is not exported. The engine reads its
own global at call time, and `tests/backtest/conftest.py` redirects that global. A copy on the package
would not follow the redirect, and patching the copy would leave runs writing to the real, git-tracked
ledger. The re-exported run functions and `evaluate_gates` do follow the redirect, because they are the
engine's own functions.

**3. Imports are eager.** Importing any `backtest.*` module runs this file, so it now loads scikit-learn
and `research.validation`. That cost is accepted: under a second, once per process, with no importer
outside the tests today. `research.labels`, `research.weights` and `research.validation` work the same way.

**4. The live stack stays out, both ways.** Importing `backtest` must not load `research.seam` or any
live-stack package. In the other direction, `agents/` and `execution/` must not import `backtest`: since
it loads `research.validation`, that would reach `research/` without going through `research/seam.py`
(ADR-008), and `tests/test_import_boundary.py` only looks for `research.*` imports. The ADR-050 EMA
adapter lives in `research/`, so nothing planned needs that import.

**5. Module docstring.** Replace the comment line with a docstring that says:

- what the package is (the AFML statistical evaluation layer, ADR-029) and the exported names by group:
  configuration, runs, gates, trial ledger;
- that statistics are imported from `backtest.metrics` and are not re-exported;
- that the default ledger path is `backtest.engine.DEFAULT_LEDGER_PATH`, is deliberately not re-exported,
  and why (Behavior §2);
- that `append_trial` and `load_ledger` take the store path explicitly, and that `run_walk_forward` and
  `run_cpcv` register their own trials by default, so `append_trial` is not needed after them.

## Numeric Oracles

### Test harness

All six tests are module-level functions in the new `tests/backtest/test_public_api.py`, which imports
nothing from other test modules.

- **Import style.** At module level, import the package and its owning modules as modules
  (`import backtest`, `import backtest.config`, `import backtest.engine`, `import backtest.ledger`,
  `import backtest.storage`). Never write `from backtest import <exported name>`: at commit 1 that breaks
  collection for the whole file, and each test must fail on its own.
- **`OWNERS`**, a module-level dict from exported name to owning module, is the oracle for tests 1 to 3:

| Owning module | Names |
|---|---|
| `backtest.config` | `BacktestConfig` |
| `backtest.engine` | `BacktestResult`, `GateResult`, `GateState`, `evaluate_gates`, `run_cpcv`, `run_synthetic`, `run_walk_forward` |
| `backtest.ledger` | `TrialRecord` |
| `backtest.storage` | `append_trial`, `load_ledger` |

- **`SignStub`**, a local `sklearn.base.BaseEstimator` with no constructor parameters: `fit` stores
  `side_ = float(np.sign(y.sum()))` and returns `self`; `predict` returns `np.full(len(X), side_)`.
- **Fixture P** (the task-09 Fixture G data):
  - `t0`: 12 daily UTC timestamps from 2026-01-01. `t1 = t0`, so it is on the grid.
  - `X`: one column `"f"` holding 0.0 to 11.0.
  - `y = [1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1]`
  - `event_returns = [.02, -.01, .03, .05, -.04, .01, .02, -.03, .04, -.02, .03, .01]`
  - Config: `n_groups=4, n_test_groups=2, n_wf_splits=2, embargo_pct=0.0, n_sims=50, seed=7, burn_in=10,
    pbo_partitions=2, psr_benchmark=0.1, gate_threshold=0.5, pbo_threshold=0.5`

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `all_is_the_locked_export_list` | `backtest.__all__` | length 11, and as a set equal to `set(OWNERS)` | Contract |
| `exports_are_the_owning_module_objects` | every `(name, owner)` in `OWNERS` | `getattr(backtest, name) is getattr(owner, name)` | §1 |
| `nothing_else_is_public` | names in `vars(backtest)` that do not start with `_`, minus values that are modules whose `__name__` starts with `"backtest."` | exactly `set(OWNERS)` | §1, §2. Catches `DEFAULT_LEDGER_PATH`, any hoisted metric, `save_result`, and a stray `import numpy as np` |
| `package_run_follows_engine_ledger_redirect` | Fixture P through `backtest.run_cpcv(..., strategy_id="a")`, then `backtest.evaluate_gates(result, config)`, both without `ledger_path` | see below | §2, ADR-037, ADR-039 |
| `import_loads_no_seam_or_live_stack` | a fresh interpreter, see below | exit code 0; no forbidden module loaded | §4, ADR-008, ADR-031 |
| `live_stack_does_not_import_backtest` | AST scan of every `.py` file under `agents/` and `execution/`, see below | at least one file scanned; no hit | §4, ADR-008 |

**`package_run_follows_engine_ledger_redirect`** asserts, in this order:

1. `backtest.engine.DEFAULT_LEDGER_PATH == tmp_path / "ledger.h5"`. The autouse conftest fixture shares
   this test's `tmp_path`.
2. After the run, `backtest.load_ledger` on that path returns exactly one record. It is a
   `backtest.TrialRecord` with the result's `trial_id`, `mode == "cpcv"`, `strategy_id == "a"`,
   `n_bets == 12` and `sharpe == 0.1403737` (abs 1e-6, the task-09 value).
3. In the gated result, `dsr`, `pbo` and `benchmark` are each `backtest.GateState.UNAVAILABLE`, and
   `verdict` starts with `"provisional_"`. Do not assert `gates.psr` or any PSR value (ADR-048).
4. The real ledger, `Path(backtest.engine.__file__).resolve().parent / "results" / "ledger.h5"`, has the
   same existence and `st_mtime_ns` after the test as before the run.

**`import_loads_no_seam_or_live_stack`** runs `sys.executable -c <code>` with `subprocess.run`, `cwd` at
the repo root and output captured. The code imports `sys` and `backtest`, reads `backtest.run_cpcv` (this
is what makes it red at commit 1), and prints, space-separated, each name in `sys.modules` that is
`research.seam` or whose first dotted part is `agents`, `execution`, `notifications`, `database` or
`api`. Assert `returncode == 0` with `stderr` as the message, then that stripped `stdout` is `""`.

**`live_stack_does_not_import_backtest`** parses each file with `ast` and never imports it. A hit is an
`ast.Import` alias, or an `ast.ImportFrom` module with `level == 0`, whose first dotted part is
`backtest`.

## Coverage reachability

The module is a docstring, four imports and `__all__`. Importing the package executes every line. There
is no raise, function or branch to reach.

## Definition of Done

- [ ] Commit 1: `tests/backtest/test_public_api.py` only, with exactly the 6 manifest functions.
      **Five red, one green by design:**
      - Tests 1, 2 and 4 fail with `AttributeError` on a missing `backtest` name.
      - Test 3 fails its set comparison, because the package has no public names yet.
      - Test 5 fails its return-code assertion, whose message shows the child's `AttributeError` on
        `run_cpcv`.
      - `test_live_stack_does_not_import_backtest` is a guard and passes from the start.
      - The existing 844 tests stay green.
- [ ] Commit 2: `backtest/__init__.py` only. No test file touched. Docker green.
- [ ] The `backtest/__init__.py` row of the full `scripts/test.sh` run shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 6 over the integration branch.
- [ ] Every other file in `backtest/` and every existing test file is byte-identical to the integration
      branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
