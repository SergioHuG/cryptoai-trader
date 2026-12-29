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
task_id: task-39
branch: feature/task-39-risk-sides
module: agents/risk.py           # floor file for the Phase Gate
depends_on: [task-30, task-31]   # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/unit/test_risk_sides.py
    functions:
      - test_a_long_with_a_price_on_the_wrong_side_is_rejected
      - test_a_short_with_a_price_on_the_wrong_side_is_rejected
      - test_an_unknown_direction_is_rejected
      - test_the_message_names_the_trade
      - test_prices_in_order_are_sized_as_before
      - test_a_halt_says_when_trading_resumes

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a file other than agents/risk.py and the new test file."
  - "Any edit to an existing test file."
  - "Changing a constant, the position size, the minimum ratio of 1.5, check_kill_switch or RejectionReason."
  - "Blocking shorts (task-36). The gate still accepts a short whose prices are in order."
  - "Saving the halt or lifting it at 00:00 UTC (task-33). This task only corrects the message."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "agents/risk.py on main was changed by anything other than task-30."
  - "Any existing test fails or seems to need an edit."
  - "The implementation seems to need a raise. This task adds none: do not add one and do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-006 or ADR-070."
  - "A new third-party dependency would be required."
---

# Task 39: the risk gate checks the sides of a trade

## Identity

- **Module:** `agents/risk.py`
- **Task branch:** `feature/task-39-risk-sides`
- **Depends on:** `task-30`, which rewrites the sizing in this file, and `task-31`, for the test count only.
- **Why:** the gate only measures how far the stop and the target are from the entry, not on which side. A long with
  its entry at 48,900 and its stop at 49,000 is approved today. That can happen when the price falls through the stop
  while a request waits for an answer (ADR-070, point 4). A direction other than `long` or `short` is approved too.

By committing this spec, Sergio gives the explicit instruction that `CLAUDE.md` requires for a change to the risk gate.
No limit changes.

The number is out of order because tasks 32 to 38 are reserved. This task runs before task-37.

## Contract

No name, signature, constant or dataclass field changes.

## Behavior

**1. The new check** comes after the check for missing fields and before the minimum ratio. A signal passes only if:

| `direction` | Prices |
|---|---|
| `"long"` | `stop_loss < entry_price < take_profit` |
| `"short"` | `take_profit < entry_price < stop_loss` |

Two equal prices fail. Any other direction fails, including `"LONG"`: the words are compared as they are. Compare
the prices after they are turned into `Decimal`, as the code does today.

**2. The rejection** has the reason `INVALID_SIGNAL` and a message that gives the direction, the entry, the stop and
the target.

**3. The old check for an entry equal to the stop goes.** The new check covers it, so its lines could never run and
would count as Miss.

**4. The kill switch message** says "Manual reset required" today. ADR-070, point 7, lets trading resume by itself, so
it now says that the daily loss limit was reached and that there are no new trades until 00:00 UTC. When the gate
rejects for this reason does not change.

**Raises:** no new ones.

## Numeric Oracles

### Test harness

All 6 tests are module-level functions in the new file. Equity and cash are $10,000, no position is open and the
day's result is 0. "Rejected" means: not approved, reason `INVALID_SIGNAL`, and no position size.

### Cases

| Test | Entry, stop, target | Expected |
|---|---|---|
| `test_a_long_...` | 48,900 · 49,000 · 52,000 (the price fell through the stop) | rejected |
| | 49,000 · 49,000 · 52,000 (exactly at the stop) | rejected |
| | 52,100 · 49,000 · 52,000 (past the target) | rejected |
| | 52,000 · 49,000 · 52,000 (exactly at the target) | rejected |
| | 50,000 · 51,000 · 48,000 (a short's prices) | rejected |
| | 50,000 · 49,000 · 48,000 | rejected |
| | 50,000 · 51,000 · 52,000 | rejected |
| `test_a_short_...` | 51,100 · 51,000 · 48,000 | rejected |
| | 51,000 · 51,000 · 48,000 | rejected |
| | 47,900 · 51,000 · 48,000 | rejected |
| | 48,000 · 51,000 · 48,000 | rejected |
| | 50,000 · 49,000 · 52,000 (a long's prices) | rejected |
| | 50,000 · 49,000 · 48,000 | rejected |
| | 50,000 · 51,000 · 52,000 | rejected |
| `test_an_unknown_...` | 50,000 · 49,000 · 52,000 with `LONG`, `buy` and `flat` | rejected each time |
| `test_the_message_...` | long, 48,900 · 49,000 · 52,000 | the message contains `long`, `48900`, `49000` and `52000` |
| `test_prices_in_order_...` | long, 50,000 · 48,500 · 53,000 | size `0.04651162`, as in task-30 |
| | short, 50,000 · 51,500 · 47,000 | size `0.04651162` |
| | long, 49,000.01 · 49,000 · 52,000 | approved |
| `test_a_halt_...` | long, 50,000 · 48,500 · 53,000, with the kill switch active | reason `KILL_SWITCH_ACTIVE`; the message contains `00:00 UTC` and not `Manual` |

## Definition of Done

- [ ] Commit 1: the new test file only. 5 of the 6 tests are red. `test_prices_in_order_are_sized_as_before` already
      passes: it guards what must not change.
- [ ] Commit 2: `agents/risk.py` only. Docker green, 1,047 + 6 = 1,053 tests.
- [ ] `agents/risk.py` shows Miss 0, without pragmas.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope

See `out_of_scope` in the frontmatter, which is authoritative.

## Escalation Triggers

See `escalation_triggers` in the frontmatter. Hitting any of them is an automatic STOP per PROTOCOL.md §5.
