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
task_id: task-20
branch: feature/task-20-bar-features
module: research/features/bar_features.py    # floor file for the Phase Gate
depends_on: [task-21]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/features/test_bar_features.py
    functions:
      - test_columns_are_the_eight_features_in_order
      - test_ffd_weights_and_daily_steps
      - test_ffd_of_a_steady_rise
      - test_trends_are_returns_over_expected_volatility
      - test_vol_change_is_short_over_long_volatility
      - test_flow_weighs_bars_by_dollars_and_vpin_does_not
      - test_flow_is_negative_when_sellers_lead
      - test_warm_up_rows_are_missing
      - test_later_bars_never_change_a_feature
      - test_bars_out_of_order_raise
      - test_impossible_bar_values_raise

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file, including data/bars.py and research/features/volatility.py. This task only
     adds files."
  - "Building, storing or loading bars (task-19), or reading trades (task-18)."
  - "Adding, dropping or tuning a feature. ADR-064 fixes all eight, and a change is a new trial (ADR-063)."
  - "Making the windows, d or the number of weights into parameters."
  - "Picking the event rows, dropping the warm-up, or choosing a strategy's columns (task-23)."
  - "Scaling or clipping the features. The model is a forest, which does not need it."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/features/bar_features.py already exists on main."
  - "Any existing test fails."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-060, ADR-062 or ADR-064."
  - "A new third-party dependency would be required. scipy is already installed."
---

# Task 20: the eight S3 features

## Identity

- **Module:** `research/features/bar_features.py`
- **Task branch:** `feature/task-20-bar-features`
- **Depends on:** `task-21`, for the test count only. It does not need the bars from task-19: the tests make
  their own.
- **Why (ADR-064):** strategies 1 and 2 use a fixed list of eight features, measured at a bar's close from that
  bar and earlier ones.

## Bar format

This fixes the columns that task-19 will write and this task reads. They are today's `BAR_COLUMNS` from
`data/bars.py` plus one new column, `buy_dollar_volume` (ADR-064).

| Column | Type | Meaning |
|---|---|---|
| index, named `bar_end_ts` | UTC `DatetimeIndex`, strictly increasing | time of the bar's last trade |
| `bar_start_ts` | int64 | time of the first trade, epoch milliseconds |
| `open`, `high`, `low`, `close` | float64 | prices in dollars |
| `volume` | float64 | amount traded, in BTC or ETH |
| `dollar_volume` | float64 | sum of price × amount over all trades |
| `buy_dollar_volume` | float64 | the same sum over trades where the buyer was the taker |
| `num_ticks` | int64 | number of trades |

Sell dollars are not stored: they are `dollar_volume - buy_dollar_volume`. This task reads only `close`,
`dollar_volume`, `buy_dollar_volume` and the index.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__ = ["PRICE_FEATURES", "FLOW_FEATURES", "build_features"]`

```python
PRICE_FEATURES = ["ffd_price", "trend_1d", "trend_5d", "trend_20d", "vol_change"]
FLOW_FEATURES = ["flow_1d", "flow_5d", "vpin"]

def build_features(bars: pd.DataFrame) -> pd.DataFrame: ...
```

Strategy 1 uses `PRICE_FEATURES`. Strategy 2 uses `PRICE_FEATURES + FLOW_FEATURES`.

## Behavior

`build_features` returns one row per bar, on the same index, with the columns `PRICE_FEATURES + FLOW_FEATURES` in
that order. It does not change `bars`.

**1. Checks**, in this order:

1. Raise unless the index is strictly increasing, with no repeats.
2. Raise if any bar has a `close` or `dollar_volume` that is missing, infinite, zero or negative, or a
   `buy_dollar_volume` that is missing, below 0 or above `dollar_volume`. Exactly 0 and exactly `dollar_volume`
   are both fine: every trade in a bar can be on one side.

Without the second check, a bad bar would leave missing features that look like warm-up.

**2. Features.** "A day" is 24 bars. `vol` is `ewma_vol(close, span=240)`, and `net` is
`2 * buy_dollar_volume - dollar_volume`, which is buy dollars minus sell dollars.

| Column | Definition | First row with a value |
|---|---|---|
| `ffd_price` | sum over k = 0…55 of `w[k] * log(close)` taken `24 * k` bars earlier | 1320 |
| `trend_1d` | `log(close / close 24 bars earlier) / (vol * sqrt(24))` | 240 |
| `trend_5d` | the same over 120 bars, with `sqrt(120)` | 240 |
| `trend_20d` | the same over 480 bars, with `sqrt(480)` | 480 |
| `vol_change` | `ewma_vol(close, span=24) / vol` | 240 |
| `flow_1d` | sum of `net` over the last 24 bars ÷ sum of `dollar_volume` over the same bars | 23 |
| `flow_5d` | the same over 120 bars | 119 |
| `vpin` | mean over the last 50 bars of `abs(net) / dollar_volume` | 49 |

- The weights are `w[0] = 1` and `w[k] = w[k-1] * (k - 1 - 0.4) / k`, so they start 1, -0.4, -0.12, -0.064. There
  are exactly 56 of them. Do not cut them off by size: a strict 0.001 cutoff stops at 55.
- Every window includes the current bar and never a later one.
- Use `ewma_vol` from `research/features/volatility.py`. Do not write a second volatility function.
- Rows before a feature has enough bars are NaN. Do not fill them or drop them. All eight have a value from row
  1320 on.

**3. Docstrings.** Say in:

- the module: what the features are for, that ADR-064 fixes them, and that a change is a new trial.
- `build_features`: the columns it needs, that a row uses only that bar and earlier ones, and that rows are NaN
  during the warm-up of 1,320 bars.

**Every raise the new code may contain:** two, both `ValueError`.

| Condition | Message contains |
|---|---|
| the index is not strictly increasing | `increasing` |
| a bar has an impossible price or volume | `impossible` |

A missing column gives pandas' own `KeyError`, and an empty frame gives `ewma_vol`'s own error. Add nothing for
either.

## Numeric Oracles

Every expected number is worked out by hand or by a second method, never by calling the new code.

### Test harness

All 11 tests are module-level functions in the new file. Import from `research.features.bar_features` inside a
helper or test function, never at the top of the file: at commit 1 a top-level import breaks collection.
`ewma_vol` already exists, so it can be imported at the top.

- **`_bars(close, dollars=1.0, buy=0.5)`:** a frame with only `close`, `dollar_volume` and `buy_dollar_volume`, in
  that order, on hourly UTC times from 2026-01-01, with the index named `bar_end_ts`.
- **`_random_bars(n=1500, seed=0)`:** `rng = np.random.default_rng(seed)`, then in this order
  `dollars = rng.uniform(1, 3, n)`, `close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))` and
  `buy = dollars * rng.uniform(0, 1, n)`.
- **Weights, second method:** `w[k] = (-1) ** k * scipy.special.binom(0.4, k)`.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `columns_are_the_eight…` | `_random_bars()` | both lists are exactly those in Contract. The result has those eight columns in order and the same index. `bars` is unchanged | ADR-064 |
| `ffd_weights…` | 1,500 bars with a log price of 0, except 1 at row 100 | from row 1320 on, `ffd_price` is `w[k]` at row `100 + 24 * k` for k = 0…55 and 0 everywhere else, to 1e-12. Row 1420 holds the last weight, -0.000988 | §2 |
| `ffd_of_a_steady_rise` | 1,400 bars, log price `3 + 0.001 * row` | row 1350 equals the sum of `w[k] * (3 + 0.001 * (1350 - 24 * k))`, to 1e-9 | §2 |
| `trends_are_returns…` | `_random_bars()`, rows 600 and 1499 | each trend equals its definition worked out from single closes and `ewma_vol(close, span=240)`, to 1e-9 | §2 |
| `vol_change…` | `_random_bars()` | equals `ewma_vol` span 24 ÷ span 240 on every row, NaN included | §2 |
| `flow_weighs_bars…` | 200 bars at a constant price, alternating $1 all bought and $3 half bought | last 20 rows: both flows 0.25, `vpin` 0.5, to 1e-12 | (1 + 0) ÷ 4; (1 + 0) ÷ 2 |
| `flow_is_negative…` | 200 bars of $1 at a constant price: 190 bars 75% bought, then 10 bars all sold | last row: `flow_1d` = (14 × 0.5 − 10) ÷ 24 = −0.125; `flow_5d` = (110 × 0.5 − 10) ÷ 120 = 0.375; `vpin` = (40 × 0.5 + 10) ÷ 50 = 0.6 | §2 |
| `warm_up_rows…` | `_random_bars()` | the first row with a value is as in the §2 table for all eight, and nothing is missing from row 1320 on | §2 |
| `later_bars_never…` | `_random_bars()`: cut after 1,400 bars; then every value from row 1400 on multiplied by 7 | the first 1,400 rows equal the full run both times | ADR-064 |
| `bars_out_of_order…` | 300 bars reversed; 300 bars whose last time repeats the one before | each raises matching `increasing` | §1 |
| `impossible_bar_values…` | 300 bars. One value at a time in row 7: `close` NaN, infinite, 0; `dollar_volume` NaN, infinite, 0; `buy_dollar_volume` NaN, -0.1, 3.1. Then both volumes 0 in row 7 | the untouched bars pass; each bad case raises matching `impossible` | §1 |

With a constant price the trend columns are NaN (0 ÷ 0). The two flow tests must not look at them.

## Coverage reachability

| New code | Reached by |
|---|---|
| Order raise | `bars_out_of_order…` |
| Bad-value raise | `impossible_bar_values…` |
| All eight features | `warm_up_rows…` |

## Definition of Done

- [ ] Commit 1: `tests/research/features/test_bar_features.py` only, with exactly the 11 manifest functions. All
      11 are red with `ModuleNotFoundError`, each on its own and none at collection. The existing 936 tests stay
      green.
- [ ] Commit 2: `research/features/bar_features.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `bar_features.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 11 over the integration branch: 936 to 947.
- [ ] Every existing file is byte-identical to the integration branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
