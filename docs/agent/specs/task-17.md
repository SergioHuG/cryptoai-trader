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
task_id: task-17
branch: feature/task-17-trading-costs
module: backtest/engine.py       # floor file for the Phase Gate; config.py also changes, see Identity
depends_on: [task-16]            # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/backtest/test_trading_costs.py
    functions:
      - test_cost_and_short_switch_have_no_default
      - test_cost_must_be_zero_or_more_and_below_one
      - test_short_switch_must_be_a_bool
      - test_cost_and_short_switch_change_the_hash
      - test_each_trade_pays_the_cost_and_flat_pays_nothing
      - test_cost_scales_with_position_size
      - test_long_only_makes_shorts_flat_and_free
      - test_long_only_applies_after_position_fn
      - test_walk_forward_returns_are_net
      - test_cpcv_paths_and_scalars_are_net
      - test_synthetic_null_is_fitted_to_net_returns
      - test_registered_run_keeps_net_returns_and_settings
      - test_changing_the_cost_is_a_new_trial
      - test_benchmark_must_pay_the_same_cost
      - test_long_only_run_that_never_trades_raises_unrecorded
  # Approved edits to frozen files: two new config fields and nothing else, see Test edits.
  - file: tests/backtest/test_config.py
    functions: []
  - file: tests/backtest/test_engine.py
    functions: []
  - file: tests/backtest/test_engine_cpcv.py
    functions: []
  - file: tests/backtest/test_engine_gates.py
    functions: []
  - file: tests/backtest/test_ledger_assets.py
    functions: []
  - file: tests/backtest/test_overlap_inflation.py
    functions: []
  - file: tests/backtest/test_pbo_coverage.py
    functions: []
  - file: tests/backtest/test_public_api.py
    functions: []
  - file: tests/backtest/test_run_store.py
    functions: []
  - file: tests/research/validation/test_purge_event_times.py
    functions: []

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than backtest/config.py and backtest/engine.py."
  - "Any edit to an existing test file beyond the two config fields under Test edits."
  - "A default for round_trip_cost or allow_short in BacktestConfig. ADR-061 requires that a run cannot leave
     them out by accident."
  - "Setting the S3 values (0.013 and False) anywhere in the code. The S3 runner passes them (ADR-066)."
  - "Bumping BacktestConfig.schema_version. The two new fields already change every hash, and no trial is
     registered."
  - "The break-even cost, the buy-and-hold line, or any other report (task-24)."
  - "Maker fees, fee tiers, borrowing costs, or a cost that varies by date or asset."
  - "Recording runs that never trade. They raise before being recorded, as today (ADR-063)."
  - "Any change to PSR, DSR, PBO, the benchmark gate, the ledger or the run store."
  - "New names in backtest/__init__.py."
  - "QUEUE.md, backtest/CLAUDE.md and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "backtest/config.py or backtest/engine.py on main differs from origin 3a18caf."
  - "A backtest.h5 or ledger.h5 with real entries is found anywhere in the repo."
  - "Any file outside the ten under Test edits builds a BacktestConfig, apart from load_run in engine.py."
  - "After commit 2, any existing test fails, or needs an edit beyond the two fields."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-029 through ADR-048, ADR-050, or
     ADR-052 through ADR-066; or the Q1-Q15 lock. The changes to ADR-031 and ADR-038 stated in ADR-061 are
     approved and are not this trigger."
  - "A new third-party dependency would be required."
  - "Any test run creates or changes a file under backtest/results/."
---

# Task 17: returns net of trading costs, and a long-only switch

## Identity

- **Modules:** `backtest/config.py` and `backtest/engine.py`. They are one contract (declare the two settings,
  apply them), approved in one task by Sergio (2026-12-24) as an exception to DEC-2. The Phase Gate floor reads
  only `module`; `config.py` is covered by its own Definition of Done line.
- **Task branch:** `feature/task-17-trading-costs`
- **Depends on:** `task-16`.
- **Why (ADR-061):** the gates score returns before fees, so a strategy could pass and still lose money. The
  engine also lets a strategy go short, which S3 does not allow.
- **Must merge before any real trial is registered.**

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`backtest/config.py`.** `BacktestConfig` gains two required fields, between `pbo_threshold` and
`schema_version`:

```python
    round_trip_cost: float
    allow_short: bool
```

**`backtest/engine.py`.** The private `_fit_predict_returns` gains two arguments, last:

```python
def _fit_predict_returns(
    estimator, X, y, event_returns, train_pos, test_pos, position_fn,
    sample_weight=None,
    round_trip_cost: float = 0.0,
    allow_short: bool = True,
) -> pd.Series: ...
```

They have defaults only because frozen tests call this private function directly. No public signature changes.

## Behavior

**1. The two settings.**

- `round_trip_cost` is the cost of one full trade, in and out, as a fraction of the position: `0.013` is 1.3%.
  It must satisfy `0 <= round_trip_cost < 1`. NaN fails.
- `allow_short` must be a real `bool`. `0`, `1`, `"False"`, `None` and `np.True_` all fail, because a string such
  as `"False"` would otherwise count as true, and `1` would hash differently from `True`.
- Both are part of `config_hash()`, which needs no change.

**2. Net returns.** In `_fit_predict_returns`, in this order:

1. Get the positions from `position_fn`, as today.
2. If `allow_short` is false, every negative position becomes zero.
3. Return `position * event_return - abs(position) * round_trip_cost`.

So a flat position costs nothing, half a position pays half the cost, and a blocked short pays nothing.

**3. Both callers pass the settings.** `run_walk_forward` and `run_cpcv` pass `config.round_trip_cost` and
`config.allow_short`. `run_synthetic` needs no change: it uses `run_walk_forward`, so its null is fitted to net
returns. Everything later (Sharpe, PSR, overlap factor, ledger, run store, gates) already works from the
returned paths.

**4. Consequences that need no code.**

- The benchmark must have the candidate's `config_hash`, so it always pays the same cost under the same switch.
- A strategy with only short signals never trades when shorts are off. `sharpe` then raises `zero variance`
  before anything is recorded.

**5. Docstrings.** Cite ADR-061 in each:

- `BacktestConfig`: the two attributes. In the module docstring, add both to the list of what a config fixes.
- `_fit_predict_returns`: the formula, the order of the steps, and why the two defaults exist.
- `run_walk_forward` and `run_cpcv`: paths are net of costs.
- `BacktestResult`: `paths` holds net returns.

**Every raise the new code may contain:** two in `BacktestConfig.__post_init__`, both `ValueError`:

| Condition | Message contains |
|---|---|
| not `0 <= round_trip_cost < 1` | `round_trip_cost` |
| `allow_short` is not a `bool` | `allow_short` |

## Test edits

Approved by Sergio, 2026-12-24. Ten frozen files build a `BacktestConfig`, and each needs the two new fields. The
values are always `round_trip_cost=0.0` and `allow_short=True`, which reproduce today's results exactly. No
assertion, name or other value changes.

| File | Where | Lines added |
|---|---|---|
| `tests/backtest/test_config.py` | `_valid_kwargs`, and both configs in `test_hash_is_stable_across_field_order_in_kwargs` | 4 |
| `tests/backtest/test_engine.py` | `_fixture_a` | 2 |
| `tests/backtest/test_engine_cpcv.py` | `_config` | 2 |
| `tests/backtest/test_engine_gates.py` | `_config` | 2 |
| `tests/backtest/test_ledger_assets.py` | `_config` | 2 |
| `tests/backtest/test_overlap_inflation.py` | `_config` | 2 |
| `tests/backtest/test_pbo_coverage.py` | `_config` | 2 |
| `tests/backtest/test_public_api.py` | `test_package_run_follows_engine_ledger_redirect` | 2 |
| `tests/backtest/test_run_store.py` | `_config` | 2 |
| `tests/research/validation/test_purge_event_times.py` | `_walk_forward` | 2 |

Add each field on its own line after `pbo_threshold`. The two configs in the hash test are the exception: they
pack several fields per line, so add one line to each, and in the second put the new fields first, in reverse
order. Lines are only added, never changed or removed: 22 in total.

## Numeric Oracles

### Test harness

All 15 tests are module-level functions in the new file, which imports nothing from other test modules. Import
`backtest.engine as engine`, `backtest.ledger as ledger`, `backtest.storage as storage`,
`from backtest import metrics` and `from backtest.config import BacktestConfig`.

- **`SideStub`:** an estimator whose `predict` returns the `side` column of `X`, whatever it was trained on.
  `fit` must set an attribute ending in an underscore, such as `self.fitted_ = True`; otherwise sklearn's
  `Pipeline` raises `NotFittedError`.
- **Config:** `n_groups=4, n_test_groups=2, n_wf_splits=2, embargo_pct=0.0, n_sims=50, seed=7, burn_in=10,
  pbo_partitions=2, psr_benchmark=0.1, gate_threshold=0.5, pbo_threshold=0.5, round_trip_cost=0.01,
  allow_short=True`, unless a row says otherwise.
- **Seam data:** 5 daily events, returns `[.02, -.01, .03, .05, -.04]`, train on `[0, 1]`, test on `[2, 3, 4]`,
  test sides `[1, 0, -1]`, default `position_fn` unless a row says otherwise.
- **Run data:** 12 daily events from 2026-01-01 UTC, `y` all 1, `t1 = t0`, so no overlap. Sides, returns and net
  results, returns in hundredths, cost 0.01:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Side | 1 | -1 | 0 | 1 | 1 | -1 | 1 | 0 | -1 | 1 | 1 | -1 |
| Event return | 2 | -1 | 3 | 5 | -4 | 1 | 2 | -3 | 4 | -2 | 6 | -5 |
| **`BOTH_SIDES`** (net, shorts on) | 1 | 0 | 0 | 4 | -5 | -2 | 1 | 0 | -5 | -3 | 5 | 4 |
| **`LONG_ONLY`** (net, shorts off) | 1 | 0 | 0 | 4 | -5 | 0 | 1 | 0 | 0 | -3 | 5 | 0 |

Compare returns with an absolute tolerance of 1e-12. Pass `register_trial=False` except in the ledger tests. The
`conftest.py` redirect keeps every registered run in `tmp_path`, at `engine.DEFAULT_LEDGER_PATH`.

### Oracle table: config

| Case | Input | Expected | Source |
|---|---|---|---|
| `cost_and_short_switch_have_no_default` | leave out each field in turn | `TypeError` naming that field | §1 |
| `cost_must_be_zero_or_more…` | 0.0 and 0.999; then -0.001, 1.0 and NaN | the first two are accepted; the rest raise `ValueError` matching `round_trip_cost` | §1 |
| `short_switch_must_be_a_bool` | `False`; then `0`, `1`, `"False"`, `None`, `np.True_` | `False` is accepted; the rest raise `ValueError` matching `allow_short` | §1 |
| `cost_and_short_switch_change_the_hash` | costs 0.01 and 0.013, each with shorts on and off | 4 different hashes | §1 |

### Oracle table: the shared function

Results in hundredths, for the three test events.

| Case | Input | Expected | Source |
|---|---|---|---|
| `each_trade_pays_the_cost…` | cost 0.01 | `[2, 0, 3]` (3 - 1, 0, 4 - 1) | §2 |
| `cost_scales_with_position_size` | cost 0.01, sides times 0.5; then times 2 | `[1, 0, 1.5]`; `[4, 0, 6]` | §2 |
| `long_only_makes_shorts_flat_and_free` | cost 0.01, shorts off | `[2, 0, 0]` | §2 |
| `long_only_applies_after_position_fn` | cost 0.01, shorts off, `position_fn=np.negative` | `[0, 0, -5]`: the long becomes a blocked short, and the short becomes a long that loses 4 and pays 1 | §2 |

### Oracle table: runs, ledger and gates

| Case | Input | Expected | Source |
|---|---|---|---|
| `walk_forward_returns_are_net` | shorts on, then off | the path is the last 8 values of `BOTH_SIDES`, then of `LONG_ONLY` | §3 |
| `cpcv_paths_and_scalars_are_net` | shorts on, then off | 3 paths, each equal to `BOTH_SIDES`, then `LONG_ONLY`. `sharpe` equals `metrics.sharpe` of path 0, and `psr` equals `metrics.psr` of path 0 with `sr_star=0.1` (wiring only, ADR-048) | §3 |
| `synthetic_null_is_fitted_to_net_returns` | shorts off; `engine.fit_ou` wrapped to record its input | called once, with the last 8 values of `LONG_ONLY` | §3 |
| `registered_run_keeps_net_returns…` | shorts off, `run_cpcv`, `strategy_id="a"` | the one ledger record's returns equal `LONG_ONLY`. `load_run` gives back an equal config, with `allow_short is False`, and the same `config_hash` | §3 |
| `changing_the_cost_is_a_new_trial` | same `strategy_id`, costs 0.01, 0.013 and 0.013 again | `n_trials` is 2 | ADR-061 |
| `benchmark_must_pay_the_same_cost` | candidate with the default config; benchmarks with cost 0.0, then with shorts off | `evaluate_gates` raises matching `same config_hash` both times | §4 |
| `long_only_run_that_never_trades…` | all sides -1, shorts off; `run_walk_forward`, then `run_cpcv`, both registering | each raises matching `zero variance`; no ledger file exists | §4 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Both raises | `cost_must_be_zero_or_more…`, `short_switch_must_be_a_bool` |
| Long-only branch, taken and not taken | `long_only_makes_shorts_flat…`, `each_trade_pays_the_cost…` |
| Net formula | `cost_scales_with_position_size` |
| Settings passed by both callers | `walk_forward_returns_are_net`, `cpcv_paths_and_scalars_are_net` |

## Definition of Done

- [ ] Commit 1: the 11 manifest test files only. Exactly 116 tests are red: the 15 new ones, and 101 existing ones
      in the ten edited files. None is red at collection. Every red is a `TypeError` about `round_trip_cost`,
      except `cost_and_short_switch_have_no_default`, which fails because the message names the other field. The
      other 808 tests stay green.
- [ ] Commit 2: `backtest/config.py` and `backtest/engine.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the `config.py` **and** `engine.py` rows show `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 15 over the integration branch: 909 to 924.
- [ ] `git diff main --numstat` on the ten edited files shows 22 lines added and 0 removed.
- [ ] Every test file not in the manifest is byte-identical to the integration branch.
- [ ] No file under `backtest/results/` is created or changed by a test run.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
