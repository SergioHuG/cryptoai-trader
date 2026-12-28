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
task_id: task-31
branch: feature/task-31-simulated-fills
module: execution/paper.py       # floor file for the Phase Gate
depends_on: [task-30]            # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/unit/test_paper.py
    functions:
      - test_costs_match_the_risk_gate
      - test_entry_fills_above_the_ask
      - test_exits_worked_by_hand
      - test_the_first_exit_counts
      - test_only_the_stop_counts_in_the_candle_a_trade_opens_in
      - test_candles_before_and_after_the_moment_of_opening
      - test_unverified_close
      - test_money_worked_by_hand
      - test_a_stop_never_costs_more_than_the_risk_gate_allows
      - test_impossible_trades_raise

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a file other than execution/paper.py and the new test file."
  - "Reading a clock, Kraken, the database or Telegram. This module only gets values and returns values."
  - "Equity, cash, the daily loss limit, and when a cycle runs (tasks 33 and 38)."
  - "The second risk check, the smaller of two sizes, and what happens after a rejection (task-37)."
  - "Deciding that a gap is too long for the candle history (task-38). This task only gives the closing price."
  - "Shorts, partial fills, order books and any real order."
  - "QUEUE.md, .coveragerc, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - ".coveragerc on main still lists execution/paper.py. The Phase Gate cannot read its coverage then."
  - "execution/paper.py on main differs from 62900d9."
  - "agents/risk.py on main has no ROUND_TRIP_COST (task-30 is not merged)."
  - "Any existing test fails or seems to need an edit."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-006, ADR-061 or ADR-070."
  - "A new third-party dependency would be required."
---

# Task 31: the rules for simulated fills

## Identity

- **Module:** `execution/paper.py`, today a docstring without code
- **Task branch:** `feature/task-31-simulated-fills`
- **Depends on:** `task-30`, for `ROUND_TRIP_COST` and the test count.
- **Why (ADR-069, ADR-070):** the PAPER plumbing needs one set of rules for the price a simulated trade opens and
  closes at, and for the money it takes and returns. The live cycle and the replay after a gap will both use it.

By committing this spec, Sergio gives the confirmation that the root `CLAUDE.md` asks for before anything in
`execution/` is touched. `live.py` stays empty.

`.coveragerc` leaves this file out today. Sergio removes that line in the PR that commits this spec.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

```python
FEE = Decimal("0.006")              # on entry and again on exit (ADR-061)
SLIPPAGE = Decimal("0.0005")        # on entry and again on exit (ADR-061)
CANDLE_LENGTH = timedelta(minutes=15)


class ExitReason(str, Enum):        # the values are the trade's status in the database
    STOP = "closed_sl"
    TARGET = "closed_tp"
    UNVERIFIED = "closed_unverified"


@dataclass(frozen=True)
class OpenTrade:
    entry_price: Decimal            # the fill, slippage included
    stop_loss: Decimal
    take_profit: Decimal
    size: Decimal
    opened_at: datetime


@dataclass(frozen=True)
class Exit:
    price: Decimal                  # the fill, slippage included
    reason: ExitReason
    closed_at: datetime             # when the candle that shows it closed


def fill_entry(ask: Decimal) -> Decimal: ...
def find_exit(trade: OpenTrade, candles: list[Candle]) -> Exit | None: ...
def close_unverified(price: Decimal, at: datetime) -> Exit: ...
def cost_to_open(trade: OpenTrade) -> Decimal: ...
def proceeds(trade: OpenTrade, exit_price: Decimal) -> Decimal: ...
```

`Candle` comes from `data/kraken.py`. Its `timestamp` is the candle's start.

## Behavior

All trades are long (ADR-061). Everything is `Decimal`.

**1. `fill_entry`** is the ask plus slippage: `ask × (1 + SLIPPAGE)`.

**2. `find_exit`** gets closed 15-minute candles, oldest first, and returns the first exit, or `None`.

- **Which candles count:** a candle that ended at or before `opened_at` is skipped. If `opened_at` lies inside a
  candle, after its start, that is the candle the trade opens in. One that starts exactly at `opened_at` is an
  ordinary candle.
- **Stop:** reached when the low is at or below the stop. The price is the stop, or the candle's open if that is lower.
- **Target:** reached when the high is at or above the target. The price is the target, never better.
- **Both in one candle:** the stop counts, whatever the open was.
- **In the candle the trade opens in:** only the stop counts, and its price is always the stop. Part of that candle is
  from before the trade, so its open and its high say nothing certain.
- **Slippage:** the exit's price is the price above times `(1 - SLIPPAGE)`.
- **`closed_at`** is the end of the candle that shows the exit.

**3. `close_unverified`** takes slippage off the given price in the same way, with the reason `UNVERIFIED` and
`closed_at = at`. It is for a gap longer than Kraken's candle history.

**4. Money.** `cost_to_open` is `size × entry_price × (1 + FEE)`. `proceeds` is `size × exit_price × (1 - FEE)`, where
`exit_price` already includes slippage. The profit is `proceeds - cost_to_open`, so no function returns it.

**5. Rounding.** Every result has 8 decimals, like the database, and is rounded against the trade: the entry price and
`cost_to_open` up, the exit price and `proceeds` down.

**6. Docstrings.** Say in the module docstring that no order leaves this module, that it reads no clock, database or
network, and that it handles long trades only. `find_exit` gives the four cautious readings: both touched, an open
below the stop, a target never better, and the candle the trade opens in.

**Every raise the new code may contain:** one, a `ValueError` when an `OpenTrade` is created.

| Condition | Message contains |
|---|---|
| not `stop_loss < entry_price < take_profit`, or `size` not above 0 | `stop < entry < target` |

This also keeps shorts out.

## Numeric Oracles

### Test harness

All 10 tests are module-level functions in the new file. Import `execution.paper` inside a helper, never its names at
the top of the file: at commit 1 that would break collection. `ROUND_TRIP_COST`, `RiskGate`, `SystemState` and
`Candle` can be imported at the top.

- **Noon** is 2026-01-05 12:00 UTC. "Candle n" starts n quarter-hours after noon.
- **The trade:** entry 50,000, stop 49,000, target 52,000, size 0.05, opened at 12:01, which is inside candle 0.
- **A quiet candle:** open 50,000, high 50,100, low 49,900, close 50,000. A test names only the prices it changes.
- **The two usual fills:** stop 49,000 × 0.9995 = `48975.5`; target 52,000 × 0.9995 = `51974`.
- Compare price, reason and `closed_at` each time.

### Cases

| Test | Setup | Expected |
|---|---|---|
| `..._match_the_risk_gate` | - | the two rates as in the Contract; 2 × (`FEE` + `SLIPPAGE`) equals `ROUND_TRIP_COST` in `agents/risk.py` |
| `..._above_the_ask` | ask 50,000 | `50025` |
| | ask 0.12345678 | `0.12351851` (0.12351850839 rounded up) |
| `..._worked_by_hand` (exits) | candle 1, high 52,000 | target, `51974`, closed at 12:30 |
| | candle 1, low 49,000 | stop, `48975.5` |
| | candle 1, high 52,000 and low 49,000 | stop, `48975.5` |
| | candle 1, open 48,500, low 48,400 | stop, `48475.75` |
| | candle 1, open 52,500, high 52,600, low 52,400 | target, `51974` |
| | candle 1, open 52,500, high 52,600, low 48,900 | stop, `48975.5` |
| | candle 1, high 51,999.99, low 49,000.01 | `None` |
| | no candles | `None` |
| `..._first_exit_counts` | candle 1 quiet, candle 2 high 52,100, candle 3 low 48,900 | target, closed at the end of candle 2 |
| | candle 1 quiet, candle 3 low 48,900 | stop, closed at the end of candle 3 |
| `..._a_trade_opens_in` | candle 0, open 48,500, low 48,400 | stop at `48975.5`, not at the open; closed at 12:15 |
| | candle 0, high 52,500 | `None` |
| | the same, then candle 1 with open 52,300 and high 52,400 | target, closed at 12:30 |
| `..._moment_of_opening` | opened at 12:15; candle 0 with high 52,500 and low 48,000 | `None` |
| | opened at 12:15; candle 1 with high 52,500 | target, closed at 12:30 |
| `..._unverified_close` | price 50,000.00000001 at noon | `Exit` with `49975`, `UNVERIFIED`, noon; the reason's value is `closed_unverified` |
| `..._worked_by_hand` (money) | the trade | `cost_to_open` is `2515`: 2,500 × 1.006 |
| | exit at 51,974, then at 48,975.5 | `proceeds` is `2583.1078`, then `2434.08235` |
| | size 0.00000003, entry and exit 50,000.01 | `cost_to_open` `0.00150901`, `proceeds` `0.00149100` |
| `..._the_risk_gate_allows` | every mix of ask 97,000.1 and 2,212.37 with stop distance 0.2%, 1.72%, 5% and 30% | see below |
| `..._impossible_trades_raise` | stop 50,000 · target 50,000 · stop 51,000 with target 48,000 · size 0 | `ValueError`, `stop < entry < target` |

**For the risk gate test:** the entry is `fill_entry(ask)`. The stop is the entry less the distance, rounded to cents,
and the target is twice as far above. The real `RiskGate` sizes the trade for $10,000 of equity and cash with no open
position. Candle 1 opens at the ask and falls to exactly the stop. Then:

- the loss, `cost_to_open - proceeds`, is above 0, and at most both `risk_amount` and $100
- `cost_to_open` is at most a third of $10,000

## Definition of Done

- [ ] Commit 1: the new test file only. All 10 tests are red, because `execution/paper.py` has no code yet.
- [ ] Commit 2: `execution/paper.py` only. Docker green, 1,037 + 10 = 1,047 tests.
- [ ] `execution/paper.py` shows Miss 0, without pragmas.
- [ ] `tests/test_import_boundary.py` stays green: nothing here imports from `research/`.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope

See `out_of_scope` in the frontmatter, which is authoritative.

## Escalation Triggers

See `escalation_triggers` in the frontmatter. Hitting any of them is an automatic STOP per PROTOCOL.md §5.
