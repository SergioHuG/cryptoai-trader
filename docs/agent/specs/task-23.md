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
task_id: task-23
branch: feature/task-23-s3-runner
module: research/s3_run.py    # floor file for the Phase Gate
depends_on: [task-22]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/test_s3_run.py
    functions:
      - test_settings_are_the_approved_ones
      - test_versions_are_those_the_tests_run_on
      - test_events_outside_the_window_or_in_the_crash_are_left_out
      - test_nothing_after_the_window_is_used
      - test_bars_that_end_early_raise
      - test_event_during_warm_up_raises
      - test_benchmark_reads_the_trades_of_the_window
      - test_strategy_id_names_everything_that_makes_a_trial
      - test_engine_gets_returns_before_costs
      - test_check_saves_nothing_and_run_saves_six_trials
      - test_wrong_version_stops_before_any_trial

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file."
  - "Running this module on real bars or trades, in either mode. Only Sergio does that."
  - "Writing to backtest/results/ledger.h5. A test that does so has registered a fake trial."
  - "Gates, verdicts, the checkpoint and any printed score (task-24)."
  - "Strategies 3 and 4. Their tasks wait for the checkpoint (ADR-063)."
  - "A way to score a strategy without registering it, or to choose another ledger. That would hide a trial."
  - "Settings as arguments. ADR-062 to ADR-066 fix every one, and a change is a new trial."
  - "Building bars or downloading trades."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/s3_run.py already exists on main."
  - "Any existing test fails."
  - "backtest/results/ledger.h5 or backtest/results/backtest.h5 appears in the working tree after a test run."
  - "One of the three pinned hashes differs from the oracle."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-050 or ADR-060 to ADR-066."
  - "A new third-party dependency would be required."
---

# Task 23: the S3 runner

## Identity

- **Module:** `research/s3_run.py`
- **Task branch:** `feature/task-23-s3-runner`
- **Depends on:** `task-22`, and through it tasks 17 to 21.
- **Why (ADR-063):** strategies 1 and 2 and the EMA benchmark each run once per asset, with every setting fixed in
  writing beforehand. This module holds those settings in one place and connects the finished parts.

Sergio runs it as `python -m research.s3_run check|run --bars <store> --trades <folder>`.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__` lists every name below, in this order.

```python
ASSETS = {"BTC/USD": "XBTUSD.csv", "ETH/USD": "ETHUSD.csv"}      # asset -> Kraken's file name
LABELS: LabelConfig
WEIGHTS: WeightConfig
BACKTEST: BacktestConfig
STRATEGIES = {"S1": PRICE_FEATURES, "S2": PRICE_FEATURES + FLOW_FEATURES}

class EventSet(NamedTuple):      # five parts on the same index, the events' start times
    features: pd.DataFrame       # all eight features
    up: pd.Series                # 1 if the label is up, else 0
    returns: pd.Series           # event returns BEFORE costs
    t1: pd.Series                # end of each event
    weight: pd.Series

def check_versions() -> None: ...
def prepare_events(bars: pd.DataFrame) -> EventSet: ...
def benchmark_sides(trade_file: str | Path, events: pd.DatetimeIndex) -> pd.Series: ...
def strategy_id(name: str) -> str: ...
def run_asset(asset: str, events: EventSet, sides: pd.Series) -> dict[str, BacktestResult]: ...
def main(argv: list[str] | None = None) -> None: ...
```

The tests also replace these private module constants, so their names are fixed:

| Constant | Value |
|---|---|
| `_MODEL` | `LongCutoffForest()` |
| `_TRADES_START` | 2019-08-01 UTC |
| `_START` | 2020-01-01 UTC |
| `_END` | 2026-10-01 UTC, not included |

They are read when a function is called, never copied into another constant or a default argument. The same goes for
the functions the tests replace (`build_triple_barrier_labels`, `build_features`, `read_trades`, `build_candles`,
`ema_side`, `run_cpcv`, `benchmark_sides`): import them by name into the module.

## Behavior

**1. Settings**

| Setting | Value | Source |
|---|---|---|
| `LABELS` | `kappa=8, ewma_span=240, pt_mult=12, sl_mult=12, max_hp=240, min_ret=0.00325` | ADR-062 |
| `WEIGHTS` | `decay_c=1` | ADR-065 |
| `BACKTEST` | `n_groups=10, n_test_groups=2, n_wf_splits=9, embargo_pct=0.01, n_sims=1000, seed=0, burn_in=100, pbo_partitions=16, psr_benchmark=0.0, gate_threshold=0.95, pbo_threshold=1.0, round_trip_cost=0.013, allow_short=False` | ADR-066 |
| Crash window | from 2021-02-22 14:15 up to 15:00 UTC, 15:00 not included | ADR-062, note of 2026-12-26 |

Type the numbers exactly as shown: `0` and `0.0`, or `1` and `1.0`, give different hashes.

**2. `check_versions`** raises unless pandas is 2.3.3 and scikit-learn is 1.9.0, the versions pinned in
`scripts/test.sh`. Another version can change the forest's trades. Read the versions when called.

**3. `prepare_events`**, in this order:

1. Drop every bar from `_END` on, before anything is computed. Those months are held back (ADR-060).
2. Raise if no bar is left, or if the last one is more than a day before `_END`.
3. Label all remaining bars with `build_triple_barrier_labels`. It already drops events that have not ended.
4. Keep the events that start at `_START` or later and not in the crash window. An event that starts earlier and is
   still open during the crash stays.
5. Take the features from `build_features` on all remaining bars, at the kept events. Raise if any is missing. The
   warm-up ends in October 2019, so a missing value here means something is wrong, not that the event can be dropped.
6. Compute the weights with `build_sample_weights` from the **kept** events only: an event that is not trained on
   must not make others look less unique.

`up` is 1 where the label's `bin` is 1. `returns` is the label's `ret` as it is: the engine takes off the cost, so
taking it off here would charge it twice.

**4. `benchmark_sides`** is `read_trades` from `_TRADES_START` to `_END`, then `build_candles`, then `ema_side`.

**5. `strategy_id`** returns a JSON text. The engine's own default would miss a change in labels, weights or model
settings (ADR-054, ADR-062, ADR-065).

| Key | Value | In |
|---|---|---|
| `name` | `S1`, `S2` or `EMA` | all |
| `labels` | the hash of `LABELS` | all |
| `events` | `2020-01-01 until 2026-10-01, without 2021-02-22 14:15 to 15:00`, built from the constants | all |
| `features` | the strategy's list | S1, S2 |
| `model` | `{class name: get_params()}` of `_MODEL` | S1, S2 |
| `weights` | the hash of `WEIGHTS` | S1, S2 |

**6. `run_asset`** calls `run_cpcv` three times, for S1, S2 and EMA in that order, and returns the results by name.

- S1 and S2 use `_MODEL` on their own columns. EMA uses `EmaBenchmark()` on `sides.to_frame()`.
- All three get the same target, returns, `t1`, weights and `BACKTEST`, the asset, and their `strategy_id`. Only EMA
  gets `is_benchmark=True`.
- Leave `ledger_path` and `register_trial` alone, so that every run is registered in the tracked ledger.

**7. `main`**

1. Takes the mode, `check` or `run`, then `--bars` (the bar store) and `--trades` (the folder with Kraken's files).
   The file names come from `ASSETS`, so that nobody can swap two paths.
2. Checks the versions.
3. Prepares the events and the benchmark sides of **both** assets, and prints the number of events and the first and
   last one. Nothing is registered until both assets are ready.
4. In `check` mode, stops there. No model is trained and no return is printed.
5. In `run` mode, calls `run_asset` per asset and prints the trial ids. It prints no score: verdicts count only at the
   checkpoint (ADR-063).

The module ends with the usual `if __name__ == "__main__":` line.

**8. Docstrings.** Say in:

- the module: the two commands, that `run` registers real trials and only Sergio runs it, and that any changed setting
  is a new trial.
- `run_asset`: that running the same thing again adds a record but not a trial (ADR-054), and that a strategy that
  fails because it never trades still uses a trial and must be noted by hand (ADR-063).

**Every raise the new code may contain:** three.

| Condition | Type | Message contains |
|---|---|---|
| another pandas or scikit-learn version | `RuntimeError` | the versions found |
| the bars end more than a day early | `ValueError` | `last day` |
| a feature is missing at an event in the window | `ValueError` | `warming up` |

## Numeric Oracles

### Test harness

All 11 tests are module-level functions in the new file. Import `research.s3_run` inside a helper, never at the top
of the file: at commit 1 a top-level import breaks collection. Everything it uses already exists.

- **Ledger, first of all:** an autouse fixture points `backtest.engine.DEFAULT_LEDGER_PATH` at `tmp_path`, as
  `tests/backtest/conftest.py` does. That conftest does not cover `tests/research/`, so without this fixture the tests
  would write fake trials to the real ledger.
- **`_bars(n=8000, seed=0)`:** `rng = np.random.default_rng(seed)`, then in this order
  `dollars = rng.uniform(1, 3, n)`, `close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))` and `buy = dollars * rng.uniform(0, 1, n)`. One bar every
  15 minutes from 2026-01-01 00:15 UTC, with only `close`, `dollar_volume` and `buy_dollar_volume`. They run into
  2026-03-25.
- **`_short_window(monkeypatch, end="2026-03-20", start="2026-01-20")`:** moves `_TRADES_START` to 2026-01-01 and
  `_START` and `_END` onto those bars.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `settings_are…` | the module | every value in §1, both strategy lists and `ASSETS`. Hashes: labels `0a51f21ac935`, weights `4e70a2dcce61`, backtest `5bdad1c2ab5a` | ADR-062 to 066 |
| `versions_are…` | the versions installed; then pandas, and separately scikit-learn, shown as `9.9.9` | passes, and `scripts/test.sh` pins the same two; each fake version raises with `9.9.9` | §2 |
| `events_outside…` | made-up labels starting 1 microsecond before 2020, at 2020-01-01, 1 microsecond before the crash window, at 14:15, 1 microsecond before 15:00, at 15:00 and on 2026-09-29; bins 1, 1, -1, 1, 1, 0, 1 | events 2, 3, 6 and 7 stay, in all five parts. `up` is 1, 0, 0, 1. Returns are unchanged. Weights equal `build_sample_weights` on the four alone | §3 |
| `nothing_after…` | `_bars()`, and the same bars cut at `_END` | both give equal events, over 60 of them, all ending before `_END`. The features equal `build_features` at the events | ADR-060 |
| `bars_that_end…` | the last bar at 2026-03-19 00:00, then at 2026-03-18 23:45, then no bars | the first passes; the others raise matching `last day` | §3 |
| `event_during_warm…` | `_START` at 2026-01-01 | raises matching `warming up` | §3 |
| `benchmark_reads…` | stand-ins for the three functions | `read_trades` gets the file, 2019-08-01 and 2026-10-01, and each result goes to the next function | §4 |
| `strategy_id_names…` | S1, S2, EMA; then `_MODEL` with `cutoff=0.8` | the JSON holds exactly the keys and values in §5; the changed model gives another id | §5 |
| `engine_gets…` | a stand-in for `run_cpcv`, three events | three calls in order, with the right model, columns, target, returns, `t1`, weights, settings, id, asset and benchmark flag, and no other argument | §6 |
| `check_saves…` | both assets' `_bars` (seeds 0 and 1) in a store and as trade files; `_MODEL` with 15 trees and leaf 5; `check`, then `run` | `check` reads `XBTUSD.csv` then `ETHUSD.csv`, prints both assets and writes no ledger. `run` registers six CPCV records: S1, S2 and EMA for each asset, with that asset's number of events, and prints their ids. `evaluate_gates` accepts ETH's S2 with ETH's EMA, and counts 4 trials | §7 |
| `wrong_version…` | `run` with a fake version and missing files | raises `RuntimeError` and writes no ledger | §7 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Version raise | `versions_are…` |
| Early-end raise | `bars_that_end…` |
| Warm-up raise | `event_during_warm…` |
| Both modes of `main` | `check_saves…` |

## Definition of Done

- [ ] Commit 1: `tests/research/test_s3_run.py` only, with exactly the 11 manifest functions. All 11 are red with
      `ModuleNotFoundError`, each on its own and none at collection. The existing 977 tests stay green.
- [ ] Commit 2: `research/s3_run.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `s3_run.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 11 over the integration branch: 977 to 988.
- [ ] After the full run, `git status` shows nothing under `backtest/results/`, and no `backtest.h5` is there either
      (git ignores that one, so look for it).
- [ ] Every existing file is byte-identical to the integration branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
