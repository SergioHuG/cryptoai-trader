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
task_id: task-24
branch: feature/task-24-s3-report
module: research/s3_report.py    # floor file for the Phase Gate
depends_on: [task-23]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/test_s3_report.py
    functions:
      - test_newest_run_of_todays_settings_is_loaded
      - test_missing_run_raises
      - test_trade_stats_worked_by_hand
      - test_advisory_stats_worked_by_hand
      - test_advisory_stats_are_medians_of_the_metrics
      - test_by_year_worked_by_hand
      - test_buy_and_hold_pays_one_round_trip
      - test_checkpoint_follows_adr_063
      - test_report_prints_and_saves_every_verdict
      - test_other_bars_than_the_runs_raise

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file."
  - "Running this module on the real ledger or real bars. Only Sergio does that."
  - "Writing to anything under backtest/results/. A test that does so has saved a fake trial or verdict."
  - "Training a model or scoring a strategy. The report only reads saved runs."
  - "The walk-forward check and the synthetic comparison of ADR-039. Both need training. They wait until a
     strategy passes."
  - "Changing how the gates or metrics are computed, or adding another metric."
  - "Charts, files and the held-back data."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/s3_report.py already exists on main."
  - "Any existing test fails."
  - "Any file besides .gitkeep appears under backtest/results/ after a test run."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-039, ADR-055, ADR-061, ADR-063 or
     ADR-066."
  - "A new third-party dependency would be required."
---

# Task 24: the S3 report

## Identity

- **Module:** `research/s3_report.py`
- **Task branch:** `feature/task-24-s3-report`
- **Depends on:** `task-23`, whose settings and strategy ids it reads.
- **Why (ADR-063):** after `s3_run run` has saved six runs, this report applies the gates to the four strategy runs,
  saves the verdicts and says what the checkpoint decides. It is the first place where any score is shown.

Sergio runs it as `python -m research.s3_report --bars <store>`.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__` lists every name below, in this order.

```python
CHECKPOINT_PSR = 0.80

def load_runs(asset: str) -> dict[str, BacktestResult]: ...
def trade_stats(paths: pd.DataFrame) -> dict[str, float]: ...
def advisory_stats(paths: pd.DataFrame) -> dict[str, float]: ...
def by_year(paths: pd.DataFrame) -> pd.DataFrame: ...
def buy_and_hold(close: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float: ...
def checkpoint(gated: dict[str, BacktestResult]) -> str: ...
def main(argv: list[str] | None = None) -> None: ...
```

`paths` is always `BacktestResult.paths`: one row per event, one column per CPCV path, net of costs.

Import `BACKTEST` and `prepare_events` from `research.s3_run` by name into the module, and read them when a function is
called: the tests replace both there. Read the ledger's place as `backtest.engine.DEFAULT_LEDGER_PATH`, also when
called.

## Behavior

**1. `load_runs`** returns the runs of `S1`, `S2` and `EMA` on one asset, in that order. A record in the ledger belongs
to a name when all four match: the asset, `strategy_id(name)`, the hash of `BACKTEST`, and the mode `cpcv`. If there
are several, take the newest. Load it with `load_run`. Raise if there is none, and name the strategy and the asset.

**2. `trade_stats`.** A trade is an entry of `paths` that is not 0. All trades of all paths count together.

| Key | Value |
|---|---|
| `trades per path` | number of trades ÷ number of paths |
| `winning trades` | share of trades above 0 |
| `net return per trade` | their mean |
| `break-even cost` | that mean + `BACKTEST.round_trip_cost`: the cost at which the average trade earns nothing (ADR-061) |

**3. `advisory_stats`** (ADR-039). Each is worked out per path with `backtest.metrics`, then the median over the paths
is taken. If it is missing (NaN) for any path, the result is missing too.

| Key | Per path |
|---|---|
| `yearly Sharpe (Lo)` | `sharpe_lo(path, q)`, with q = number of events ÷ years from the first to the last event start, a year being 365.25 days |
| `HHI of gains` | `hhi_positive(path)` |
| `HHI of losses` | `hhi_negative(path)` |
| `HHI over months` | `hhi_temporal` of the start times of the path's trades |
| `worst drawdown` | largest drawdown from `drawdown_tuw(path)` |
| `longest years under water` | largest time under water from the same call |

**4. `by_year`** has one row per calendar year (UTC) of the event start, in which any path has a trade, and the columns
`trades per path` and `net return per trade`, defined as in §2.

**5. `buy_and_hold`** is `close[end] / close[start] - 1 - BACKTEST.round_trip_cost`.

**6. `checkpoint`** takes the four gated results by name and follows ADR-063:

| If | The text starts with | and names |
|---|---|---|
| any verdict is exactly `pass` | `PASS` | each trial that passed, before the first full stop |
| else, any `psr` is at least 0.80 | `CONTINUE` | each trial that reached it, joined by `, ` |
| else | `STOP` | nothing: S3 ends |

A `provisional_pass` is not a pass.

**7. `main`**

1. For each asset in `ASSETS`: load the runs and the bars, and call `prepare_events` on the bars. Raise, naming the
   asset, if the events differ from the index of the EMA run's paths: then the bars are not the ones that were run.
   `evaluate_gates` already checks the strategies against EMA.
2. Apply `evaluate_gates` to S1 and S2, with `BACKTEST` and the same asset's EMA run as the benchmark.
3. Only when both assets are done, save the four verdicts with `save_verdict`, then print. An error on the second
   asset must leave nothing saved and nothing printed.
4. Train nothing, register nothing.

**8. The printout.** For each asset, in order:

- `=== BTC/USD: 1330 events, 2020-01-03 to 2026-09-28`: the asset, the number of events, the first event start and the
  last event end.
- A table with the columns S1, S2 and EMA, and these rows in this order: `Sharpe per event`, `PSR`, `PSR gate`, `DSR`,
  `DSR gate`, `PSR against EMA`, `EMA gate`, `PBO (report only)`, `trials counted`, `verdict`, `worst path's PSR`, then
  the rows of §2 and §3. The gate rows show the state's value, such as `fail`.
- A table with a row per year and, for S1, S2 and EMA in turn, the two columns of §4.
- `buy and hold over the same dates, net: 12.3%`, from the first event start to the last event end.

Numbers have four decimals, and a missing value is `-`. EMA has no gates, so those cells are `-`. After both assets
come the sentence `Drawdown and years under water assume the whole account on every trade, one after another.` and
`Checkpoint: ` with the text of §6.

**9. Docstrings.** Say in:

- the module: the command, that it needs all six runs, that it saves a dated verdict each time it runs (ADR-055), and
  that verdicts count only at the checkpoint and at the end (ADR-063).
- `advisory_stats`: that none of these is a gate, and that the yearly Sharpe is rough and can be missing.

**Every raise the new code may contain:** two, both `ValueError`.

| Condition | Message contains |
|---|---|
| a strategy or the benchmark has no saved run | its name and asset, like `S2 on BTC/USD` |
| the bars give other events than the runs | the asset |

## Numeric Oracles

### Test harness

All 10 tests are module-level functions in the new file. Import `research.s3_report` inside a helper, never at the top
of the file: at commit 1 a top-level import breaks collection. `research.s3_run`, `EmaBenchmark` and everything from
`backtest` already exist.

- **Ledger, first of all:** an autouse fixture points `backtest.engine.DEFAULT_LEDGER_PATH` at `tmp_path`, as in
  `tests/research/test_s3_run.py`. The run store sits next to the ledger, so this covers the verdicts too.
- **`_events(n=100, seed=0, drift=0.0)`:** an `EventSet` with one event every 6 days from 2026-01-01, each lasting 6
  hours, returns from `np.random.default_rng(seed).normal(drift, 0.05, n)`, weights 1 and no features.
- **`_run(asset, name, events, seed=0, share=0.5, runner=run_cpcv, **changed)`:** registers a cheap run. It gives
  `EmaBenchmark()` a side that is 1 where `np.random.default_rng(seed).random(n) < share`, else 0, with `BACKTEST` and
  the `strategy_id(name)` of the runner.
- **`_six_runs()`:** BTC with `seed=1, drift=0.05`, ETH with `seed=2, drift=0.02`; S1, S2 and EMA with run seeds 0, 1
  and 2 and shares 0.8, 0.8 and 0.1. BTC's two strategies then pass every gate and ETH's fail.
- **`_saved_bars`:** a store with a rising close at every event start and end, and a stand-in for `prepare_events` that
  returns the matching events.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `newest_run…` | two CPCV runs per name on BTC; then an ETH run, a run with another strategy id and a walk-forward run | the second run of each name, in the order S1, S2, EMA | §1 |
| `missing_run…` | S1 and EMA only; then S2 added; then `BACKTEST` with a cost of 0.01 | raises matching `S2 on BTC/USD`; passes; raises matching `S1 on BTC/USD` | §1 |
| `trade_stats…` | rows (0.05, 0.01), (0, -0.02), (-0.03, 0), (0, 0) | 2 trades per path, half winning, 0.0025 per trade, break-even 0.0155 | (0.05 + 0.01 − 0.02 − 0.03) ÷ 4 |
| `advisory_stats_worked…` | events on 2025-01-01 00:00, 2025-07-02 15:00 and 2026-01-01 06:00; three paths: 0.1, then -0.5, -0.2 or -0.1, then 0.1 | keys in the order of §3; worst drawdown 0.2; 1.0 year under water; HHI over months 0; both other HHIs missing | §3 |
| `advisory_stats_are…` | 300 random events, one every 3 days from 2024, three paths, about 30% traded, the first path without losses | each value is `np.median` of the metric on the three paths; `HHI of losses` is missing | §3 |
| `by_year…` | rows (0.1, 0), (0.2, 0.3), (0, 0), (-0.1, 0) on 2024-12-31 23:59, 2025-01-01, 2025-06-01, 2026-01-01 | 2024: 0.5 and 0.1; 2025: 1 and 0.25; 2026: 0.5 and -0.1 | §4 |
| `buy_and_hold…` | closes 100, 90, 150, 10; first to third | 0.487 | 0.5 − 0.013 |
| `checkpoint…` | PSRs 0.7999 and 0.1, both `fail`; then 0.80 `fail`, 0.1 `fail`, 0.9 `provisional_pass`; then 0.85 `fail` and 0.96 `pass` | `STOP`; `CONTINUE` naming the first and third; `PASS` naming the second | §6 |
| `report_prints…` | `_six_runs()` | every row in §8 shows the values from `evaluate_gates`, §2, §3 and §4 for the right asset and column, found by its label. Four verdicts are saved, equal to `evaluate_gates` apart from the time, and none for EMA. The ledger has no new record. The buy-and-hold line and the checkpoint text are right | §7, §8 |
| `other_bars…` | `_six_runs()`, but ETH's events lack the last one | raises naming `ETH/USD`; nothing is printed and no verdict is saved | §7 |

`advisory_stats_worked…` makes numpy and pandas warn about too few values. That is expected.

## Coverage reachability

| New code | Reached by |
|---|---|
| Missing-run raise | `missing_run…` |
| Other-bars raise | `other_bars…` |
| All three checkpoint texts | `checkpoint…` |

## Definition of Done

- [ ] Commit 1: `tests/research/test_s3_report.py` only, with exactly the 10 manifest functions. All 10 are red with
      `ModuleNotFoundError`, each on its own and none at collection. The existing 988 tests stay green.
- [ ] Commit 2: `research/s3_report.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `s3_report.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 10 over the integration branch: 988 to 998.
- [ ] After the full run, `backtest/results/` holds only `.gitkeep` (git ignores `backtest.h5`, so look for it).
- [ ] Every existing file is byte-identical to the integration branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
