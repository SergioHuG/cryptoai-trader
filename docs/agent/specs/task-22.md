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
task_id: task-22
branch: feature/task-22-ema-benchmark
module: research/ema_benchmark.py    # floor file for the Phase Gate
depends_on: [task-18, task-19]       # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/test_ema_benchmark.py
    functions:
      - test_candles_worked_by_hand
      - test_rule_sees_the_last_100_closed_candles
      - test_last_signal_stands_until_the_opposite_one
      - test_event_uses_only_candles_closed_by_then
      - test_later_candles_never_change_a_side
      - test_matches_the_live_rule_written_a_second_way
      - test_event_after_the_last_candle_raises
      - test_benchmark_runs_through_the_engine

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file, including agents/technical.py, agents/coordinator.py and data/kraken.py.
     The benchmark is the live rule, so the rule must not change for it."
  - "Writing the EMA, RSI or volume checks again in the module. Only the test holds a second version."
  - "The live stop, target and confidence. The benchmark uses the candidate's barriers (ADR-050)."
  - "Tuning the candle length, the 100 candles or how long a signal stands."
  - "Turning shorts into flat positions or taking off costs. The engine does both (ADR-061)."
  - "Running the benchmark on real data, its strategy_id and its ledger entry (task-23)."
  - "Leaving out events in the February 2021 crash (task-23)."
  - "Storing candles or sides. They are recomputed on each run."
  - "QUEUE.md, .coveragerc, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/ema_benchmark.py already exists on main."
  - "Any existing test fails."
  - ".coveragerc on main still lists agents/technical.py."
  - "agents/technical.py shows Miss above 0 in the full run."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-050, ADR-060 or ADR-061."
  - "A new third-party dependency would be required."
---

# Task 22: the EMA benchmark

## Identity

- **Module:** `research/ema_benchmark.py`
- **Task branch:** `feature/task-22-ema-benchmark`
- **Depends on:** `task-18`, whose frames it reads, and `task-19`, for the test count.
- **Why (ADR-050):** every S3 strategy must beat the live EMA rule on the same events. The rule only signals on the
  candle where the averages cross, so ADR-050 (note of 2026-12-26) lets its last signal stand until the opposite
  one.

ADR-050 also takes `agents/technical.py` off the coverage exclusions, because it now feeds a hard gate. Sergio does
that in the spec PR. The existing tests already cover the file fully.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__ = ["build_candles", "ema_side", "EmaBenchmark"]`

```python
def build_candles(trades: Iterable[pd.DataFrame]) -> pd.DataFrame: ...
def ema_side(candles: pd.DataFrame, events: pd.DatetimeIndex) -> pd.Series: ...

class EmaBenchmark(BaseEstimator):
    def fit(self, X, y=None, sample_weight=None): ...
    def predict(self, X): ...
```

- **`build_candles`** takes what `read_trades` yields and returns the columns `open`, `high`, `low`, `close` and
  `volume` (float64). The index is a UTC `DatetimeIndex` in nanoseconds named `close_time`.
- **`ema_side`** returns integers 1 (long), -1 (short) or 0 (no signal yet), on `events`, named `ema_side`.
- **`EmaBenchmark`** is given to the engine with `X = ema_side(...).to_frame()`.

## Behavior

**1. Candles.** Each covers 15 minutes from a quarter-hour. A trade exactly on the quarter-hour belongs to the candle
that starts then. The index is the time the candle **closes**, 15 minutes after its start.

- A quarter-hour without trades still gets a candle: its four prices are the last close and its volume is 0. There is
  one candle for every quarter-hour from the first trade to the last.
- The result must not depend on how the trades are split into frames, and only the current frame's trades may be held.
  Reduce each frame to candles, then combine candles that share a start.

**2. The rule.** Call `TechnicalAnalyst().analyze` from `agents/technical.py` once per candle, with that candle and
the 99 before it, oldest first. 100 is the number the live coordinator fetches. The first 99 candles get no call.

- Turn each row into a `Candle` from `data/kraken.py`: prices and volume as `Decimal(str(value))`, `timestamp` the
  candle's **start**, `timeframe` `"15m"`. The rule does not read `symbol`, so any text will do.
- Convert each row once, not once per window.

**3. The standing side.** It starts at 0. A long signal sets it to 1 and a short signal to -1. No signal leaves it
unchanged, however old it is.

**4. The side at an event** is the standing side after the last candle that closed at or before the event. An event
before the first candle closes gets 0. A candle that is still open at the event must not be used.

**5. Coverage.** Raise if an event comes after the last candle's close. Otherwise a short trade file would leave an
old signal standing without anyone noticing.

**6. The estimator.** `fit` learns nothing: it sets `self.fitted_ = True`, which sklearn's Pipeline needs, and returns
`self`. `predict` returns the `ema_side` column of `X` as an array.

**7. Docstrings.** Say in:

- the module: that this is ADR-050's benchmark, never a strategy, and that the rule itself lives in
  `agents/technical.py`.
- `ema_side`: that the last signal stands however old it is, that only closed candles are used, and that a full S3
  run takes under a minute per asset.

**Every raise the new code may contain:** one, a `ValueError` in `ema_side`.

| Condition | Message contains |
|---|---|
| an event is after the last candle's close | `candles end` |

`build_candles` without any frame gives pandas' own `ValueError`. Add nothing for it.

## Numeric Oracles

### Test harness

All 8 tests are module-level functions in the new file. Import `research.ema_benchmark` inside a helper, never at the
top of the file: at commit 1 a top-level import breaks collection. `TechnicalAnalyst`, `CANDLES_TO_FETCH`,
`DEFAULT_TIMEFRAME`, `BacktestConfig` and `run_cpcv` already exist and can be imported at the top.

- **Times** count from 2026-01-01 UTC. Candle i, counted from 0, closes at (i + 1) × 15 minutes.
- **`_candles(close, volume=None)`:** a frame in the Contract format with open = close, high = close + 1, low =
  close - 1, and volume 1 unless given.
- **`_script(monkeypatch, signals)`:** replaces `TechnicalAnalyst.analyze`. The stand-in records each window it gets,
  and returns an object with `direction` `"long"` or `"short"` when the window's last close is a key of `signals`,
  else `None`. With closes 1000, 1001, …, candle i has the close 1000 + i.
- **`_float_rule(candles)`:** a second version of the rule in pandas, with floats and the whole history:
  `ewm(span=9)` and `ewm(span=21)` for the averages, `ewm(alpha=1/14)` for the RSI (all with `adjust=False`), and a
  20-candle mean for the volume. A side counts from candle 99 on.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `candles_worked…` | (seconds, price, volume): (0, 10, 1), (5, 12, 2), (9, 8, 3), (899.9, 9, 4), (900, 14, 5), (901, 13, 6), (2700, 8, 7), (2701, 7, 8), in frames of 1, 3 and 8 | four candles (open, high, low, close, volume): 10, 12, 8, 9, 10; 14, 14, 13, 13, 11; 13, 13, 13, 13, 0; 8, 8, 7, 7, 15. They close at 0:15, 0:30, 0:45 and 1:00 | §1 |
| `rule_sees_the_last…` | closes 1000 … 1102, volumes 0.1, 1.1, … 102.1, no signals | 4 calls of 100 candles each, ending at closes 1099 to 1102. The very last candle is a `Candle` with 1102.0, 1103.0, 1101.0, 1102.0 and 102.1 as text, its start time and `15m`. `CANDLES_TO_FETCH` is 100 and `DEFAULT_TIMEFRAME` is `15m` | §2 |
| `last_signal_stands…` | closes 1000 … 1129; long at 1100 and 1103, short at 1110, long at 1120; one event per candle | 100 zeros, ten 1s, ten -1s, ten 1s | §3 |
| `event_uses_only…` | closes 1000 … 1104; long at 1100, short at 1101; events at the very start, one microsecond before candle 100 closes, as it closes, 1 s later, one microsecond before candle 101 closes, as it closes | 0, 0, 1, 1, 1, -1 | §4 |
| `later_candles…` | 400 random candles, then only the first 300; real rule | the first 300 sides are equal | §4 |
| `matches_the_live…` | 1,500 candles: `rng = np.random.default_rng(0)`, `close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1500)))`, then `volume = rng.exponential(1, 1500)`; real rule | every side equals `_float_rule`, with over 300 long and over 300 short | §2, §3 |
| `event_after_the_last…` | 100 candles, no signals; an event as the last one closes; an event 1 s later | the first gives 0; the second raises matching `candles end` | §5 |
| `benchmark_runs…` | `run_cpcv` with `EmaBenchmark()`, 60 daily events, sides 1, 0, -1 repeating, random returns, sample weights of 1, cost 0.013, `allow_short=False`, `n_groups=6`, `n_test_groups=2`, `register_trial=False` | 5 paths, each equal to `return - 0.013` where the side is 1 and 0 elsewhere | §6, ADR-061 |

The second version of the rule agrees with the live one on this input, but it can differ on others when a value sits
almost exactly on a limit. If only this test fails, check the module first. Do not change the seed: STOP.

## Coverage reachability

| New code | Reached by |
|---|---|
| The raise | `event_after_the_last…` |
| Quarter-hour without trades | `candles_worked…` |
| Both signal directions | `last_signal_stands…` |
| `fit` and `predict` | `benchmark_runs…` |

## Definition of Done

- [ ] Commit 1: `tests/research/test_ema_benchmark.py` only, with exactly the 8 manifest functions. All 8 are red with
      `ModuleNotFoundError`, each on its own and none at collection. The existing 969 tests stay green.
- [ ] Commit 2: `research/ema_benchmark.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the rows for `ema_benchmark.py` and `agents/technical.py` both show
      `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 8 over the integration branch: 969 to 977.
- [ ] Every existing file is byte-identical to the integration branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
