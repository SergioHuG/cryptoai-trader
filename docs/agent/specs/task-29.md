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
task_id: task-29
branch: feature/task-29-closed-candles
module: agents/coordinator.py    # floor file for the Phase Gate
depends_on: [task-28]            # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/unit/test_coordinator_closed_candles.py
    functions:
      - test_rule_gets_100_candles_without_the_open_one
      - test_candle_counts_as_closed_from_the_moment_it_ends
      - test_candles_to_fetch_counts_closed_candles
      - test_clock_is_read_before_the_request
      - test_every_supported_timeframe_has_its_own_length
      - test_open_candle_cannot_signal_until_it_closes
      - test_open_candle_does_not_hide_the_signal_before_it
      - test_default_clock_is_the_current_utc_time
      - test_timeframe_without_a_length_is_an_error_result

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to agents/technical.py, agents/risk.py, data/kraken.py or research/ema_benchmark.py. The rule is
     ADR-050's benchmark and must not change."
  - "Any edit to an existing test file, including tests/unit/test_coordinator.py."
  - "Acting on each candle only once, a run loop, and a check for stale or missing candles. They belong to PAPER."
  - "Long-only, position sizing, the risk gate's capital check, and the signal's confidence as a number."
  - "Any network call in the tests, or a run against the real Kraken API."
  - "QUEUE.md, .coveragerc, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - ".coveragerc on main still lists agents/coordinator.py. The Phase Gate cannot read its coverage then."
  - "agents/coordinator.py on main differs from 62900d9."
  - "Any existing test fails or seems to need an edit."
  - "The implementation seems to need a new raise. This task adds none: do not add one and do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-003, ADR-006, ADR-049 or ADR-050."
  - "A new third-party dependency would be required."
---

# Task 29: the coordinator reads closed candles only

## Identity

- **Module:** `agents/coordinator.py`
- **Task branch:** `feature/task-29-closed-candles`
- **Depends on:** `task-28`, for the test count only.
- **Why (ADR-050, Plan Hub S5):** Kraken's newest candle is always the one still open, and the coordinator passes it
  to the EMA rule today. That goes wrong in two ways:
  - **False signals:** a cross on the open candle can be gone by the time the candle closes.
  - **Missed signals:** the rule only signals on the last candle it gets. Just after a close, that is a new candle
    with almost no volume, so a real signal on the candle before it is never seen.

  The benchmark in `research/ema_benchmark.py` already reads closed candles only. After this task, live does too.

`.coveragerc` leaves this module out today, although its tests cover it fully. Sergio removes that line in the PR that
commits this spec.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

```python
CANDLES_TO_FETCH = 100      # unchanged; it now counts closed candles

class SignalCoordinator:
    def __init__(
        self,
        system_state: SystemState,
        client: KrakenClient | None = None,
        analyst: TechnicalAnalyst | None = None,
        risk: RiskGate | None = None,
        timeframe: str = DEFAULT_TIMEFRAME,
        candles_to_fetch: int = CANDLES_TO_FETCH,
        clock: Callable[[], datetime] = ...,     # new, last; default: the time now, aware, UTC
    ): ...
```

No other public name is added or changed. `CoordinatorResult` stays as it is.

## Behavior

**1. When a candle has closed.** `Candle.timestamp` is the candle's start. A candle has closed when
`timestamp + length <= now`, so exactly at its end it counts as closed. Decide by time, never by position in the list:
Kraken's answer may not hold the new candle yet right after a close, and dropping the last one would then lose a
closed candle.

**2. Lengths.** 15 minutes, 1 hour, 4 hours and 1 day for `15m`, `1h`, `4h` and `1d`, the four in
`SUPPORTED_TIMEFRAMES`. Keep them in a private constant in this module.

**3. The request.** Ask for `candles_to_fetch + 1` candles. Of those returned, the rule gets the newest
`candles_to_fetch` closed ones, oldest first. If fewer have closed, it gets those: the rule itself returns no signal
below 35 candles.

**4. The clock is read once per `evaluate_symbol` call, before the request.** A candle that closes while the request
is running may come back unfinished. With a clock read afterwards it would count as closed.

**5. Errors.** All of this happens inside the existing `try` of step 1. A failure there, such as a timeframe without a
length, gives the existing `Candle fetch failed: ...` result, so one symbol never stops the other.

**6. Docstrings and comments.** Update the module docstring's step 1 and the comment on `CANDLES_TO_FETCH`. Say in
`evaluate_symbol` that the rule sees closed candles only, and that two calls within the same candle return the same
signal, so the caller has to act on each candle once.

**Raises:** no new ones.

## Numeric Oracles

### Test harness

All 9 tests are module-level functions in the new file. The client is a mock. No test sleeps or uses the network.

- **Noon** is 2026-01-05 12:00 UTC. Unless stated otherwise, candles are 15 minutes long.
- **The series:** 101 candles, the newest starting at noon. Closes alternate between 100 and 101, and the newest
  closes at 101. Open equals close, high is close + 1, low is close - 1, and every volume is 100. Prices are `Decimal`.
- **"The rule gets"** means the list passed to a mocked `analyze`, compared with `==`. In each of these tests, also
  check that `result.error is None`: an error would otherwise pass unnoticed.
- The two signal tests use the real `TechnicalAnalyst` and `risk_gate`.

### Cases

| Test | Setup | Expected |
|---|---|---|
| `..._without_the_open_one` | now 12:07 | the rule gets the first 100, the last one starting at 11:45; the client was called with exactly `symbol="BTC/USD"`, `timeframe="15m"`, `limit=101`; `CANDLES_TO_FETCH == 100` |
| `..._from_the_moment_it_ends` | now one microsecond before 12:15, then 12:15 | the first 100, then the last 100 |
| `..._counts_closed_candles` | 51 candles, `candles_to_fetch=50`, now 12:00 | the first 50; `limit=51` |
| `..._before_the_request` | the clock says 12:14:59, and the fetch moves it on by 2 seconds | the first 100 |
| `..._its_own_length` | each timeframe with candles of its length; now one microsecond before the newest ends, then exactly at its end | the first 100, then the last 100; the four names equal `SUPPORTED_TIMEFRAMES` |
| `..._until_it_closes` | the newest candle's volume is 300; now 12:07, then 12:15 | no signal; then long, entry 101, stop 99, target 105 |
| `..._the_signal_before_it` | 100 candles, the newest starting at 11:45 with volume 300, plus one starting at 12:00 with close 101 and volume 1; now 12:00:05 | long, entry 101, stop 99, target 105 |
| `..._current_utc_time` | no `clock` given; the newest candle started one minute before the real time | the first 100 |
| `..._is_an_error_result` | `timeframe="2h"` with a mocked client that returns candles | `error` contains `Candle fetch failed`; `analyze` is not called |

**The signal by hand.** The averages cross on every step of the series. With equal volumes the ratio is 1, and the
rule needs more than 1, so nothing signals. A volume of 300 gives 300 / 110 = 2.73. The stop is the lowest low of the
last 5 candles, 100 - 1 = 99. The target is 101 + 2 × (101 - 99) = 105.

## Definition of Done

- [ ] Commit 1: the new test file only. All 9 tests are red: eight because `clock` does not exist yet, and
      `test_default_clock_is_the_current_utc_time` because the rule still gets the open candle.
- [ ] Commit 2: `agents/coordinator.py` only. Docker green, 1,022 + 9 = 1,031 tests.
- [ ] `agents/coordinator.py` and `agents/technical.py` both show Miss 0, without pragmas.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope

See `out_of_scope` in the frontmatter, which is authoritative.

## Escalation Triggers

See `escalation_triggers` in the frontmatter. Hitting any of them is an automatic STOP per PROTOCOL.md §5.
