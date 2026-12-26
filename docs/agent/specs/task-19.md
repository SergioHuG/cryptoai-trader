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
task_id: task-19
branch: feature/task-19-dollar-bars
module: data/dollar_bars.py    # floor file for the Phase Gate
depends_on: [task-18]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/data/test_dollar_bars.py
    functions:
      - test_bar_columns_worked_by_hand
      - test_bar_closes_after_all_trades_at_the_same_time
      - test_size_is_the_mean_of_the_30_days_before
      - test_bar_open_at_midnight_keeps_its_size
      - test_no_bars_in_the_first_30_days
      - test_last_open_bar_is_left_out
      - test_matches_a_trade_by_trade_count
      - test_buy_dollars_never_exceed_the_total
      - test_day_without_trades_raises
      - test_no_closed_bar_raises
      - test_save_and_load_round_trip
      - test_trade_file_to_features

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file. The old data/bars.py stays as it is until a later cleanup task."
  - "Building bars from a real Kraken file. The tests make their own trades."
  - "Tuning 24 bars a day or the 30 days, or making them parameters. Any other count is a trial (ADR-060)."
  - "Resuming a build that stopped halfway. A full build takes minutes, so it starts again."
  - "The S3 dates, the store's location and a command to run the build (task-23)."
  - "Reviewing bars per day, serial correlation and normality (ADR-060, decision 7)."
  - "15-minute candles for the EMA benchmark (task-22)."
  - "Storing labels or weights. They are recomputed on each run (ADR-060)."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "data/dollar_bars.py already exists on main."
  - "Any existing test fails."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "The bars differ from the trade-by-trade count in any trade, not only in the last digits of a sum."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-060 or ADR-064."
  - "A new third-party dependency would be required."
---

# Task 19: S3 dollar bars

## Identity

- **Module:** `data/dollar_bars.py`
- **Task branch:** `feature/task-19-dollar-bars`
- **Depends on:** `task-18`, whose frames it reads.
- **Why (ADR-060):** S3 uses Kraken dollar bars, 24 a day on average, with a bar size that follows recent volume.
  The old `build_dollar_bars` uses one fixed size, reads from the API and has three known bugs.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__ = ["build_bars", "save_bars", "load_bars"]`

```python
def build_bars(trades: Iterable[pd.DataFrame]) -> pd.DataFrame: ...
def save_bars(bars: pd.DataFrame, symbol: str, store_path: Path) -> None: ...
def load_bars(symbol: str, store_path: Path) -> pd.DataFrame: ...
```

`trades` is what `read_trades` yields: frames with `price`, `volume` and `taker_buy` on a UTC index, in time order.
The caller starts them at midnight UTC, so that the first day is a full one.

`build_bars` returns one row per bar, in the format fixed by the task-20 spec, with the columns in this order:

| Column | Type | Meaning |
|---|---|---|
| index, named `bar_end_ts` | UTC `DatetimeIndex` in nanoseconds, strictly increasing | time of the last trade |
| `bar_start_ts` | int64 | time of the first trade, in whole epoch milliseconds, rounded down |
| `open`, `high`, `low`, `close` | float64 | first, highest, lowest and last price |
| `volume` | float64 | sum of `volume` |
| `dollar_volume` | float64 | sum of `price * volume` |
| `buy_dollar_volume` | float64 | sum of `price * volume` where `taker_buy` is True |
| `num_ticks` | int64 | number of trades |

## Behavior

**1. Bar size.** A bar's size is set by the UTC day of its first trade: the dollars traded over the 30 days before
that day, divided by 30 and by 24. A bar still open at midnight keeps its size.

**2. Where bars start.** The first bar starts with the first trade of the 31st day. Trades in the first 30 days
only count towards sizes.

**3. When a bar closes.** Add trades until their dollars reach the size (equal is enough). Then add every other
trade with that same timestamp, and close. The next bar starts from zero with the next trade: dollars above the size
are not carried over.

**4. The end of the data.** A bar closes only once a later trade has been seen. The last bar is therefore always
left out, even if it has reached its size. There is no short bar at the end.

**5. Pieces.** The result must not depend on how the trades are split into frames. One timestamp, one bar or one day
can span several frames. Do not load all trades at once: keep only the current frame and the trades of the bar that
is still open.

**6. Missing days.** Raise if a whole UTC day between two trades has none, and name the first such day. Averaging
over a gap would make the size too small.

**7. Buy dollars.** `buy_dollar_volume` must never exceed `dollar_volume`, not even by a rounding error, because
`build_features` raises on it. Set the dollars of the other trades to 0 and sum the same number of terms. Summing a
shorter list adds in a different order and can come out larger. For the same reason, do not take a bar's totals
from the difference of two running totals.

**8. Storage.** `save_bars` writes to an HDF5 store with `format="table"`, compressed like the other stores
(`complevel=5`, `complib="blosc"`), under the key `/{symbol}/daily_24_trailing_30d/bars`. The symbol part comes from
`symbol_to_key` in `data/hdf5_keys.py`, and the numbers from the constants in this module, so that the key names the
bar rule (ADR-060). Saving again replaces that symbol's bars and leaves the other symbol's alone. `load_bars` returns
exactly what was saved.

**9. Docstrings.** Say in:

- the module: that ADR-060 fixes the rule, and that any other number of bars a day is a trial.
- `build_bars`: the size rule, the closing rule, the 30 days without bars, the missing last bar, and that trades must
  start at midnight UTC.

**Every raise the new code may contain:** two, both `ValueError`, both in `build_bars`.

| Condition | Message contains |
|---|---|
| a day between two trades has none | the date, like `2026-01-31` |
| no bar closed | `no bar` |

`load_bars` on a missing file or symbol gives pandas' own `FileNotFoundError` or `KeyError`. Add nothing for either.

## Numeric Oracles

### Test harness

All 12 tests are module-level functions in the new file. Import from `data.dollar_bars` inside a helper or test
function, never at the top of the file: at commit 1 a top-level import breaks collection. `read_trades` and
`build_features` already exist.

- **Days** count from day 0, 2026-01-01 UTC. A trade is written `(day, seconds, price, volume, side)`.
- **`_warm_up(days=30, dollars=2400)`:** one trade a day at noon, price 1. It makes the size on day 30 exactly 100:
  2,400 × 30 ÷ 30 ÷ 24.
- **`_build(*pieces)`:** `build_bars(iter(pieces))`.
- **`_random_trades(days=36, per_day=300, seed=0)`:** random prices, volumes and sides, at times rounded to whole
  minutes so that many trades share one.
- **`_count_by_hand(trades)`:** a second method. A plain Python loop over single trades that follows §1 to §4, with no
  cumulative sums and no searching.

Prices are 1 unless given, so a trade's volume is its dollars. Trades below come after `_warm_up()` unless stated.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `bar_columns…` | day 30: 3 × $10 `b` at 0.5 s, 5 × $12 `s` at 1 s, 2 × $11 `b` at 2.25 s, 1 × $50 `s` at 3 s | one bar ending at 2.25 s: open 10, high 12, low 10, close 11, `volume` 10, `dollar_volume` 112, `buy_dollar_volume` 52, 3 trades, start at 500 ms. Types and column order as in Contract | Contract |
| `bar_closes_after…` | day 30: $60 at 0 s; $50, $70 and $5 at 1 s; $100 at 2 s; $1 at 3 s. In frames of 1, 2, 33 and all rows | dollars 185 then 100, with 4 trades then 1, every time | §3, §5 |
| `size_is_the_mean…` | no `_warm_up`. Day d trades $720 × (d + 1) at noon, d = 0…30. Day 31: $494, $1, $494, $0.50, $0.50, $1, one second apart | day 31's size is 2 + 3 + … + 31 = 495. Dollars 22,320, 495, 495, with 1, 2 and 3 trades | §1 |
| `bar_open_at_midnight…` | day 30: $74,350 at 0 s, $50 at 23:59:59. Day 31: $49, $1, $199, $1, $1, one second apart | the size is 100 on day 30 and (29 × 2,400 + 74,400) ÷ 720 = 200 on day 31. Dollars 74,350, 100, 200, with 1, 3 and 2 trades | §1 |
| `no_bars_in_the_first…` | day 30: three trades of $100 | the first bar ends at day 30, 0 s | §2 |
| `last_open_bar…` | day 30: $100, then $500 | one bar, of $100 | §4 |
| `matches_a_trade…` | `_random_trades()`, in frames of 50, of 1,000 and whole | over 100 bars, equal to `_count_by_hand`: sums to 1e-9 relative, times and counts exactly | §1–§5 |
| `buy_dollars_never…` | `_random_trades(per_day=3000)` with about 99% buys, and sells of 1e-18 BTC | buy dollars are at most total dollars in every bar | §7 |
| `day_without_trades…` | `_warm_up(33)` without day 3, then without day 30; in frames of 1 and whole | each raises with the missing date | §6 |
| `no_closed_bar…` | no frames at all; `_warm_up()` alone; plus $99 on day 30 | each raises matching `no bar` | §4 |
| `save_and_load…` | save 5 BTC bars, then ETH bars, then all BTC bars, to one store | both load back exactly equal, index included. An unknown symbol raises `KeyError` | §8 |
| `trade_file_to_features` | `_random_trades()` written as a Kraken CSV and read by `read_trades` in pieces of 1,000 rows | the bars equal those built directly from the trades, and `build_features` accepts them | task-18, task-20 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Missing-day raise | `day_without_trades…` |
| No-bar raise | `no_closed_bar…` |
| A bar that does not reach its size in a frame | `matches_a_trade…` |
| A bar that reaches it at the frame's last timestamp | `bar_closes_after…` |

## Definition of Done

- [ ] Commit 1: `tests/data/test_dollar_bars.py` only, with exactly the 12 manifest functions. All 12 are red with
      `ModuleNotFoundError`, each on its own and none at collection. The existing 957 tests stay green.
- [ ] Commit 2: `data/dollar_bars.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `dollar_bars.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 12 over the integration branch: 957 to 969.
- [ ] Every existing file is byte-identical to the integration branch, and no data file is committed.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
