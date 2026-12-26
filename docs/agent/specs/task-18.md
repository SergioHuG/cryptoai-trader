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
task_id: task-18
branch: feature/task-18-kraken-trades
module: data/kraken_trades.py    # floor file for the Phase Gate
depends_on: [task-20]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/data/test_kraken_trades.py
    functions:
      - test_returns_time_price_volume_and_taker_side
      - test_columns_are_found_by_name
      - test_window_includes_start_and_excludes_end
      - test_chunk_size_does_not_change_the_trades
      - test_times_are_right_to_the_microsecond
      - test_stops_reading_after_the_window
      - test_only_trades_in_the_window_are_checked
      - test_time_going_back_or_missing_raises
      - test_impossible_trades_raise
      - test_no_trades_in_the_window_raises

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file, including data/bars.py and data/kraken.py. This task only adds files."
  - "Opening, asking for or downloading a real Kraken file. The tests write their own small files."
  - "Building, sizing or storing bars, and grouping trades that share a timestamp (task-19)."
  - "Unzipping, or working out a file name from an asset name."
  - "Hard-coding the S3 dates. The caller passes them (task-23)."
  - "Raising on gaps in trade_id. The BTC file is known to have five."
  - "Reading the recorder's files, or comparing them with Kraken's."
  - "Decimal. Bars are stored as float64 (task-20 spec, Bar format)."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "data/kraken_trades.py already exists on main."
  - "Any existing test fails."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-060 or ADR-064."
  - "A new third-party dependency would be required."
---

# Task 18: read Kraken's trade files

## Identity

- **Module:** `data/kraken_trades.py`
- **Task branch:** `feature/task-18-kraken-trades`
- **Depends on:** `task-20`, for the test count only.
- **Why (ADR-060):** S3's bars are built from Kraken's downloadable trade files. The BTC file has 109.7 million
  rows (5.7 GB) and the ETH file 67.0 million, so they are read in pieces.

## File format

One CSV per pair, with a header row and one trade per line, sorted by time:

```
timestamp,price,volume,type,order_type,misc,trade_id
```

| Column | Meaning |
|---|---|
| `timestamp` | seconds since 1970 in UTC, with decimals |
| `price` | dollars per BTC or ETH |
| `volume` | amount of BTC or ETH |
| `type` | `b`: the buyer was the taker. `s`: the seller was the taker |

- **`type` is the taker's side.** Kraken's page only says "buy" and "sell". Sergio checked it on both files on
  2026-12-25: when the price moved on a `b` trade it went up about 4 times in 5, and on an `s` trade it went down
  about as often.
- Many trades share a timestamp: 19.2 million in the BTC file, often because one order fills in several parts.
- `order_type`, `misc` and `trade_id` are not used.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__ = ["read_trades"]`

```python
def read_trades(
    path: str | Path, start: pd.Timestamp, end: pd.Timestamp, chunk_rows: int = 2_000_000
) -> Iterator[pd.DataFrame]: ...
```

It is a generator. Each frame it yields has:

| Part | Type | Meaning |
|---|---|---|
| index, named `time` | UTC `DatetimeIndex` in nanoseconds, never going back | trade time, to the microsecond |
| `price` | float64 | dollars |
| `volume` | float64 | BTC or ETH |
| `taker_buy` | bool | True where `type` is `b` |

## Behavior

For each piece of `chunk_rows` rows, in this order:

1. **Read** with `pd.read_csv` and `chunksize`, only the four columns in File format, found by name. Read the three
   numbers as float64. Close the file when done, also after an error (`with`).
2. **Check the time order** of every row read, in the window or not. Raise if a timestamp is missing or earlier
   than the one before it. The comparison carries on from the previous piece. Equal timestamps are fine.
3. **Keep** the trades with `start <= timestamp < end`. Compare seconds with seconds, before converting to dates.
4. **Check the kept trades.** Raise if a price or volume is missing, infinite, zero or negative, or if `type` is
   anything but `b` or `s`. Rows outside the window are not checked.
5. **Convert** the seconds to whole microseconds with `np.round`, then to the UTC index. A float64 holds a time in
   seconds to about a quarter of a microsecond, so finer digits would be noise.
6. **Yield** the frame. Skip a piece with no trades in the window.
7. **Stop reading** once a timestamp has reached `end`.

After the last piece, raise if no trade was in the window. This also catches a file whose timestamps are in
milliseconds or nanoseconds.

**Docstrings.** Say in:

- the module: which files it reads, that `type` is the taker's side, and that the files stay outside the repo.
- `read_trades`: the columns and index it yields, that `start` is included and `end` is not, that it raises only
  once it is iterated, and that trades with the same time can be split between two frames, so the caller must not
  treat the end of a frame as the end of a timestamp (ADR-060's closing rule, task-19).

**Every raise the new code may contain:** three, all `ValueError`. Each message names the file.

| Condition | Message contains |
|---|---|
| a timestamp is missing or goes back | `time order` |
| a kept trade has an impossible price, volume or type | `impossible` |
| no trade is in the window | `no trades` |

A missing column or header gives pandas' own `ValueError` about `usecols`. Text in a number column also gives
pandas' own error. Add nothing for either.

## Numeric Oracles

### Test harness

All 10 tests are module-level functions in the new file. Import `read_trades` inside a helper, never at the top of
the file: at commit 1 a top-level import breaks collection.

- **Window:** 2026-01-01 to 2026-01-02 UTC. `T0 = 1767225600` is its start in seconds and `DAY = 86400`.
- **`_file(tmp_path, rows, header=HEADER)`:** writes the header and rows to a CSV and returns its path.
- **`_row(seconds, price="100.5", volume="0.25", side="b")`:** one line of the file, as text.
- **`_read(path, start, end, **kwargs)`:** `list(read_trades(...))`. Without `list` nothing runs and nothing raises.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `returns_time…` | two trades: `T0` + 0.5 s, 100.5, 0.25, `b`; `T0 + 60`, 99.0, 2, `s` | one frame, exactly equal to one written by hand: times 00:00:00.5 and 00:01:00, `taker_buy` True then False, and the types in Contract | Contract |
| `columns_are_found…` | columns in another order with an unknown extra one; then a file with `side` instead of `type`; then a file with no header | the values land in the right columns; the other two raise matching `usecols` in either case | §1 |
| `window_includes…` | trades at `T0 - 0.000001`, `T0`, `T0 + DAY - 0.000001`, `T0 + DAY` | only the second and third | §3 |
| `chunk_size_does_not…` | 8 trades: `T0` - 9, - 8, - 7, + 0, + 5, + 5, + 5, + 9 | one frame of 5 by default; five frames of 1 with `chunk_rows=1`; frames of 3 and 2 with `chunk_rows=3`. Joined together, all three are equal | §2, §6 |
| `times_are_right…` | 5,000 random times in the window with 7 decimals (`np.random.default_rng(0)`, sorted) | each time is within 0.9 microseconds of the text, compared with `Decimal`. Rounding down would miss by up to 1. Times never go back | §5 |
| `stops_reading…` | `chunk_rows=2`: `T0`, `T0 + DAY`, then a row that goes back in time | one trade and no raise, because the third row is never read | §7 |
| `only_trades_in…` | a price of 0 at `T0 - 1`, a good trade at `T0`, a type of `x` at `T0 + DAY` | one trade and no raise | §4 |
| `time_going_back…` | times `[1, 0]`, `[0, 5, 4]`, `[missing, 0]` and `[0, missing, 1]` after `T0`, each with `chunk_rows` 1, 2 and 10 | each raises matching `time order` | §2 |
| `impossible_trades…` | a good trade, then one that is bad in one way: price or volume 0, -1, empty or `inf`; type `B` or empty | each raises matching `impossible` | §4 |
| `no_trades_in…` | a file with only a header; one trade at `T0 - 1`; at `T0 + DAY`; at `T0` in milliseconds; at `T0` in nanoseconds | each raises matching `no trades` | §7 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Time-order raise | `time_going_back…` |
| Bad-trade raise | `impossible_trades…` |
| Empty-window raise | `no_trades_in…` |
| Skipping a piece, and stopping early | `chunk_size_does_not…`, `stops_reading…` |

## Definition of Done

- [ ] Commit 1: `tests/data/test_kraken_trades.py` only, with exactly the 10 manifest functions. All 10 are red
      with `ModuleNotFoundError`, each on its own and none at collection. The existing 947 tests stay green.
- [ ] Commit 2: `data/kraken_trades.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `kraken_trades.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 10 over the integration branch: 947 to 957.
- [ ] Every existing file is byte-identical to the integration branch, and no CSV file is committed.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
