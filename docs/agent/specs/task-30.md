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
task_id: task-30
branch: feature/task-30-risk-sizing
module: agents/risk.py           # floor file for the Phase Gate
depends_on: [task-29]            # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/unit/test_risk_sizing.py
    functions:
      - test_new_limits_are_the_approved_ones
      - test_sizes_worked_by_hand
      - test_cash_limits_the_size
      - test_no_cash_rejects
      - test_three_positions_fit_without_leverage
      - test_size_is_the_largest_that_meets_every_limit
  # Edits to a frozen file, exactly as listed under Test edits.
  - file: tests/unit/test_risk.py
    functions: []

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than agents/risk.py, including notifications/formatter.py and agents/coordinator.py."
  - "Any edit to an existing test file beyond the diff under Test edits."
  - "Changing the four existing constants, checks 1 to 5, check_kill_switch or RejectionReason."
  - "Counting costs in the minimum reward-to-risk ratio of 1.5. ADR-006 leaves it as it is."
  - "Blocking shorts, or checking that the stop is on the right side of the entry. Both belong to PAPER."
  - "Working out equity, cash or open positions. The caller supplies them."
  - "QUEUE.md, CLAUDE.md files and the other docs: edited by Sergio, not by the agent."

escalation_triggers:
  - "agents/risk.py or tests/unit/test_risk.py on main differs from 62900d9."
  - "The diff under Test edits does not apply cleanly."
  - "After commit 2, any existing test fails, or needs an edit beyond that diff."
  - "The implementation seems to need a raise. This task adds none: do not add one and do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-006 or ADR-061."
  - "A new third-party dependency would be required."
---

# Task 30: the risk gate sizes a trade by what it can lose

## Identity

- **Module:** `agents/risk.py`
- **Task branch:** `feature/task-30-risk-sizing`
- **Depends on:** `task-29`, for the test count only.
- **Why (ADR-006, amended 2026-12-28):** today the gate sizes a trade so that the price move to the stop costs 1% of
  equity. It ignores trading costs, so the real loss is larger. It also rejects a close stop, because the position
  would cost more than the account. Now the 1% includes costs, and a close stop makes the trade smaller.

By committing this spec, Sergio gives the explicit instruction that `agents/risk.py` and `CLAUDE.md` require for a
change to the risk limits, and approves the edits under Test edits.

## Contract

Names must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

```python
MAX_POSITION_FRACTION: Decimal = Decimal(1) / Decimal(3)    # new, next to the four existing constants
ROUND_TRIP_COST: Decimal = Decimal("0.013")                 # new; half on entry, half on exit (ADR-061)
```

The four existing constants, every signature and every dataclass field stay as they are. Two meanings are now fixed:

| Field | Meaning |
|---|---|
| `SystemState.total_capital` | equity: cash plus open positions at market price |
| `RiskValidationResult.risk_amount` | what this trade loses at its stop, costs included. No longer always 1% of equity |

## Behavior

Checks 1 to 5 stay as they are. Checks 6 and 7 are replaced.

**1. Two amounts per unit bought or sold.**

- Loss at the stop: `|entry - stop| + entry × ROUND_TRIP_COST`. Both halves of the cost are counted on the entry
  price, as in the backtest (ADR-061).
- Money needed: `entry × (1 + ROUND_TRIP_COST / 2)`, the price plus the entry half of the cost.

**2. The size** is the largest that meets all three limits:

- the loss at the stop is at most `MAX_RISK_PER_TRADE_PCT` of equity
- the money needed is at most `MAX_POSITION_FRACTION` of equity
- the money needed is at most `available_capital`

**3. Rounding.** Round the size down to 8 decimals. Rounding to the nearest could break a limit.

**4. `risk_amount`** is the loss at the stop for the rounded size, rounded to cents.

**5. Rejection.** If the size is zero or negative after rounding, reject with `INSUFFICIENT_CAPITAL` and a message that
names the available capital. A trade is no longer rejected for costing more than the cash.

**6. Decimal throughout.** Turn `MAX_RISK_PER_TRADE_PCT` into a `Decimal` through its text, as the code does today.
Shorts use the same formulas.

**7. Comments.** Say what the 1% now means at `MAX_RISK_PER_TRADE_PCT`, and give the two meanings in the table above
at their fields.

**Raises:** no new ones.

## Test edits

These are the only edits to a frozen file. Apply this diff as it is, in commit 1, with `git apply --unidiff-zero`:

```diff
diff --git a/tests/unit/test_risk.py b/tests/unit/test_risk.py
index fbe7f74..a75c25f 100644
--- a/tests/unit/test_risk.py
+++ b/tests/unit/test_risk.py
@@ -236,2 +236,7 @@ class TestPositionSizing:
-        """With $10,000 capital and $500 risk distance, position should be 0.2 BTC."""
-        result = risk_gate.validate(valid_long_signal, healthy_state)
+        """With $10,000 capital and a $2,000 stop, costs included, 0.03927729 BTC."""
+        signal = {
+            **valid_long_signal,
+            "stop_loss": Decimal("40000"),
+            "take_profit": Decimal("46000"),
+        }
+        result = risk_gate.validate(signal, healthy_state)
@@ -239,4 +244,4 @@ class TestPositionSizing:
-        # Max risk = $10,000 * 1% = $100
-        # Risk distance = $42,000 - $41,500 = $500
-        # Position size = $100 / $500 = 0.2 BTC
-        assert result.position_size == Decimal("0.20000000")
+        # Max loss = $10,000 * 1% = $100
+        # Loss per BTC = $2,000 to the stop + 1.3% of $42,000 = $2,546
+        # Position size = $100 / $2,546, rounded down
+        assert result.position_size == Decimal("0.03927729")
@@ -249 +254 @@ class TestPositionSizing:
-            "stop_loss": Decimal("41999"),   # $1 risk distance → huge position size
+            "stop_loss": Decimal("41999"),   # $1 risk distance
@@ -254 +259 @@ class TestPositionSizing:
-            available_capital=Decimal("100"),  # Very low available capital
+            available_capital=Decimal("0"),  # Nothing left to trade with
@@ -272,3 +277,3 @@ class TestShortSignals:
-        # Max risk = $10,000 * 1% = $100
-        # Risk distance = |$2,200 - $2,300| = $100
-        # Position size = $100 / $100 = 1.0 ETH
+        # Max loss = $10,000 * 1% = $100
+        # Loss per ETH = $100 to the stop + 1.3% of $2,200 = $128.60
+        # Position size = $100 / $128.60, rounded down
@@ -275,0 +281 @@ class TestShortSignals:
+        assert result.position_size == Decimal("0.77760497")
```

| Test | Why |
|---|---|
| `test_position_size_respects_one_percent_rule` | Costs are counted now. With the old $500 stop, the third of equity would decide, so the stop is wider and the 1% still decides |
| `test_position_size_correct_for_short` | Costs are counted now. The test only described the size in a comment, so it now checks it |
| `test_rejects_insufficient_capital` | $100 of cash now gives a small trade, so the test uses no cash |

## Numeric Oracles

### Test harness

All 6 tests are module-level functions in the new file. Unless stated otherwise, equity and cash are both $10,000,
the entry is $50,000, no position is open, and the target is twice as far from the entry as the stop. Prices and
amounts are `Decimal`. Read the two new constants through the module inside a test, not with an import at the top of
the file: at commit 1 that import would break collection.

### Cases

At $50,000, costs add $650 per BTC to the loss, and the money needed is $50,325 per BTC.

| Test | Setup | Expected |
|---|---|---|
| `..._the_approved_ones` | - | a third and `0.013`; as a float, the cost equals `BACKTEST.round_trip_cost` in `research/s3_run.py`, imported inside the test |
| `..._worked_by_hand` | stop $49,750 | size `0.06623613`, risk `59.61`. The third decides: 3,333.33 / 50,325 |
| | stop $48,500 | size `0.04651162`, risk `100.00`. The loss decides: 100 / 2,150 |
| | stop $47,500 | size `0.03174603`, risk `100.00`: 100 / 3,150 |
| | short, stop $51,500 | the same as $48,500 |
| `..._limits_the_size` | stop $49,750, cash $1,000 | approved, size `0.01987083`, risk `17.88` |
| | stop $49,750, equity $11,000, cash $3,300 | size `0.06557377` |
| `..._no_cash_rejects` | stop $49,750, cash `0`, then `-25`, then `0.0001` | rejected with `INSUFFICIENT_CAPITAL`, size `None`. The last one rounds down to zero |
| `..._without_leverage` | stop $49,750, 0, 1 and 2 open positions; after each trade, take size × 50,325 off the cash and keep equity at $10,000 | size `0.06623613` each time; between $0 and one cent of cash is left |
| `..._meets_every_limit` | every mix of the values below | the size meets all three limits; 0.00000001 more breaks at least one; `risk_amount` equals size × loss per unit, to the cent. Over all mixes, each of the three limits decides at least once |

For the last test, work out the three limits in the test itself, from the formulas in Behavior and the numbers 0.013
and 3, not from the module:

- equity: 10,000 and 7,213.57
- cash: equal to equity, 2,999.99 and 150.5
- entry: 97,000.1 and 2,212.37
- stop: entry × (1 - d), for d = -0.1, -0.03, -0.002, 0.004, 0.017, 0.0173 and 0.06. A negative d is a short

## Definition of Done

- [ ] Commit 1: the new test file and the diff. Red: 5 of the 6 new tests, plus
      `test_position_size_respects_one_percent_rule` and `test_position_size_correct_for_short`.
      `test_no_cash_rejects` and the edited `test_rejects_insufficient_capital` already pass, because today's gate
      rejects those trades too.
- [ ] Commit 2: `agents/risk.py` only. Docker green, 1,031 + 6 = 1,037 tests.
- [ ] `agents/risk.py` shows Miss 0, without pragmas.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope

See `out_of_scope` in the frontmatter, which is authoritative.

## Escalation Triggers

See `escalation_triggers` in the frontmatter. Hitting any of them is an automatic STOP per PROTOCOL.md §5.
