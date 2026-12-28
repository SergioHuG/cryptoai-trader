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
task_id: task-25
branch: feature/task-25-regime-features
module: research/features/regime_features.py    # floor file for the Phase Gate
depends_on: [task-24]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/features/test_regime_features.py
    functions:
      - test_entropy_of_simple_patterns
      - test_entropy_matches_a_plain_count
      - test_sadf_matches_plain_regressions
      - test_sadf_rises_in_a_bubble_and_ignores_the_price_level
      - test_warm_up_rows_are_missing
      - test_later_bars_never_change_a_feature
      - test_columns_index_and_input

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file, including research/features/bar_features.py and research/s3_run.py. The runner
     gets strategy 3 in a later task."
  - "Running anything on real bars, or registering a trial."
  - "Adding, dropping or tuning a feature. ADR-067 fixes both, and a change is a new trial (ADR-063)."
  - "Making the windows, the pattern length or the lag into parameters."
  - "Lempel-Ziv entropy, order-flow entropy and other break tests (rejected in ADR-067)."
  - "A cache or a background job for SADF (ADR-067 amends ADR-012 for S3)."
  - "Meta-labeling (strategy 4)."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/features/regime_features.py already exists on main."
  - "Any existing test fails."
  - "The implementation seems to need a raise. This module has none: do not add one and do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-064 or ADR-067."
  - "A new third-party dependency would be required, such as statsmodels."
---

# Task 25: entropy and SADF

## Identity

- **Module:** `research/features/regime_features.py`
- **Task branch:** `feature/task-25-regime-features`
- **Depends on:** `task-24`, for the test count only.
- **Why (ADR-067):** strategy 3 is strategy 2's eight features plus these two.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__ = ["REGIME_FEATURES", "entropy", "sadf", "build_regime_features"]`

```python
REGIME_FEATURES = ["entropy", "sadf"]

def entropy(close: pd.Series) -> pd.Series: ...
def sadf(close: pd.Series) -> pd.Series: ...
def build_regime_features(close: pd.Series) -> pd.DataFrame: ...
```

`close` is the `close` column of the S3 bars. Every result has one row per bar, on the same index. The series are named
after their function. `build_regime_features` has the columns `REGIME_FEATURES`, in that order. `close` is not changed.

## Behavior

A row uses only its own bar and earlier ones. Rows without enough bars are NaN: do not fill or drop them.

**1. `entropy`.** For the bar in row t:

1. Take the last 240 bars, t − 239 to t. Each is 1 if it closed above the bar before it, else 0. An unchanged close
   is 0.
2. Read them as 238 overlapping patterns of 3 bars. There are 8 possible patterns.
3. With p the share of each pattern that occurs, the value is `-sum(p * log2(p)) / 3`: 0 when the pattern never
   varies, close to 1 when the bars look random.

The first value is in row 240, because the oldest bar needs the close before it.

**2. `sadf`.** For the bar in row t, with y = `log(close)`:

1. For every window length n from 120 to 480, regress y[i] − y[i−1] on a constant, y[i−1] and y[i−1] − y[i−2], by
   ordinary least squares, over the n rows i = t − n + 1 to t.
2. The ADF statistic is the coefficient of y[i−1] divided by its standard error, with n − 3 degrees of freedom.
3. The value is the largest of the 361 statistics.

The first value is in row 481. Before that the longest window does not fit, and a shorter list of windows would be a
different feature.

A plain loop over windows and bars would take hours on 63,000 bars. The windows of one bar are nested, so add the rows
from newest to oldest with running sums of the products, and solve all 361 small systems at once with numpy. Subtract
y[t] from the level first: the constant absorbs it, and the sums stay accurate. This takes about 0.2 ms per bar. Do not
keep running sums over the whole series, because they lose accuracy.

**3. Docstrings.** Say in:

- the module: that ADR-067 fixes both features for strategy 3, that a change is a new trial, and how they differ from
  AFML: plug-in entropy instead of Lempel-Ziv, and 480 bars instead of all history.
- `build_regime_features`: that rows are NaN for the first 481 bars, and that a full S3 history takes about 15 seconds
  per asset.

**Raises:** none. `build_features` already checks the prices of the same bars, and the runner stops on a missing
feature. Prices that never move for 120 bars give numpy's own `LinAlgError`.

## Numeric Oracles

### Test harness

All 7 tests are module-level functions in the new file. Import `research.features.regime_features` inside a helper,
never at the top of the file: at commit 1 a top-level import breaks collection.

- **`_close(log_price)`:** a Series of `exp(log_price)` named `close`, on hourly UTC times from 2026-01-01, with the
  index named `bar_end_ts`.
- **`_random_close(n=700, seed=0)`:** `_close(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))`.
- **`_entropy_by_hand(close, row)`:** a second method. It builds the text of 240 ones and zeros, counts its 238 pieces of
  length 3 with `Counter`, and applies the formula with `math.log2`.
- **`_sadf_by_hand(close, row)`:** a second method. A plain loop over the 361 windows with `np.linalg.lstsq`, and the
  standard error from the residuals.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `entropy_of_simple…` | 300 bars that always rise; 300 bars that rise and stand still in turn | 0; 1/3, since two patterns occur equally often (1 bit ÷ 3) | §1 |
| `entropy_matches…` | `_random_close()`, rows 240, 241, 500 and 699 | equal to `_entropy_by_hand`, to 1e-9. The last value is between 0.95 and 1 | §1 |
| `sadf_matches…` | `_random_close()`, rows 481, 598 and 699 | equal to `_sadf_by_hand`, to 1e-6 relative. In row 598 the shortest window decides | §2 |
| `sadf_rises…` | `_random_close(seed=1)`; the same with a bubble in the last 150 bars, `np.cumsum(0.002 * np.exp(np.arange(150) / 75))` added to the log price; the same with 7 added to every log price | the bubble's last value is more than 3 higher; the shifted prices give the same values, to 1e-6 relative | §2 |
| `warm_up_rows…` | `_random_close()` | the first values are in rows 240 and 481, and nothing is missing from row 481 on | §1, §2 |
| `later_bars…` | `_random_close()`, whole and cut after 600 bars | the first 600 rows are equal, to 1e-9 relative | ADR-067 |
| `columns_index…` | `_random_close(n=500)` | both columns in order, equal to the two functions, on the same index. `close` is unchanged | Contract |

## Definition of Done

- [ ] Commit 1: `tests/research/features/test_regime_features.py` only, with exactly the 7 manifest functions. All 7 are
      red with `ModuleNotFoundError`, each on its own and none at collection. The existing 998 tests stay green.
- [ ] Commit 2: `research/features/regime_features.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `regime_features.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 7 over the integration branch: 998 to 1005.
- [ ] Every existing file is byte-identical to the integration branch, `backtest/results/ledger.h5` included.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
