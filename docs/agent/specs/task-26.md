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
task_id: task-26
branch: feature/task-26-filtered-forest
module: research/models/filtered.py    # floor file for the Phase Gate
depends_on: [task-25]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/models/test_filtered_forest.py
    functions:
      - test_settings_are_the_approved_ones
      - test_matches_two_forests_built_by_hand
      - test_trades_are_some_of_the_first_models_trades
      - test_filter_helps_when_the_signal_depends_on_a_new_feature
      - test_missing_values_raise_in_every_feature
      - test_too_few_picks_to_split_never_trades
      - test_runs_through_the_engine

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file, including research/models/forest.py and research/models/__init__.py. The class
     is imported from its own module."
  - "Building a third kind of forest. Both models are LongCutoffForest."
  - "Choosing the base strategy, its strategy_id, or adding strategy 4 to the runner (a later task)."
  - "Running anything on real data, or registering a trial."
  - "Tuning a setting. ADR-065 and ADR-068 fix them all, and a change is a new trial (ADR-063)."
  - "The first model's probability as an input, a win-after-costs target, or bet sizes (ADR-068)."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/models/filtered.py already exists on main."
  - "Any existing test fails."
  - "The implementation seems to need a raise. This module has none: do not add one and do not pragma it: STOP."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-065 or ADR-068."
  - "A new third-party dependency would be required."
---

# Task 26: the strategy 4 model

## Identity

- **Module:** `research/models/filtered.py`
- **Task branch:** `feature/task-26-filtered-forest`
- **Depends on:** `task-25`, for the test count only.
- **Why (ADR-068):** in strategy 4, a second forest decides which trades of the best strategy to take. The engine only
  calls `fit` and `predict`, so both models live in one estimator.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

`__all__ = ["FilteredForest"]`

```python
class FilteredForest(BaseEstimator):
    def __init__(self, base_features, n_estimators=500, min_samples_leaf=25, max_samples=0.35,
                 cutoff=0.75, filter_cutoff=0.5, random_state=0): ...
    def fit(self, X: pd.DataFrame, y, sample_weight=None): ...      # returns self
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...           # 1 = long, 0 = no trade
```

- `base_features` is the list of the base strategy's columns. It has no default.
- `cutoff` belongs to the first model and `filter_cutoff` to the second. The other four settings are the same for both.
- `__init__` only stores its arguments, unchanged, as sklearn's `clone` requires.
- After `fit`, `first_` and `second_` are the two fitted `LongCutoffForest` objects.

## Behavior

**1. `fit`**

1. Fit `first_` on `X[base_features]` with `y` and the weights: a `LongCutoffForest` with `cutoff`.
2. Pick the training events whose **out-of-bag** up-probability in `first_` is above `first_.cutoff_`. That is about a
   quarter. Do not use `first_.predict` here: a forest is overconfident on events it was trained on, so the second
   model would learn from picks that look better than new ones do.
3. Fit `second_` on the picked events only, with all columns of `X`, their `y` and their weights: a `LongCutoffForest`
   with `filter_cutoff`.

`y` and `sample_weight` can be Series or arrays, and `sample_weight` can be `None`. Select the picked events by
position.

**2. `predict`** returns 1 where both models say 1, else 0. The first model gets `X[base_features]` and the second gets
all of `X`.

**3. Docstrings.** Say in the class:

- that ADR-065 and ADR-068 fix the settings and that a change is a new trial.
- that the second model learns from only about a quarter of the training events. A tree needs at least 50 different
  events to split once, so with fewer than about 170 picks (about 680 training events) it cannot split, every event gets
  the same probability, and nothing is traded.

**Raises:** none of its own. `LongCutoffForest` already raises on missing values, on a target with one class and on an
event that was never out of bag, and those errors pass through.

## Numeric Oracles

### Test harness

All 7 tests are module-level functions in the new file. Import `research.models.filtered` inside a helper, never at the
top of the file: at commit 1 a top-level import breaks collection. `LongCutoffForest`, `BacktestConfig` and `run_cpcv`
already exist.

- **`_events(n=1200, seed=0)`:** `rng = np.random.default_rng(seed)`; four normal features `a`, `b`, `c`, `d` on
  daily UTC times from 2026-01-01; `signal = a * (c > 0)`; `y` is 1 where `signal + rng.normal(0, 0.7, n)` is above 0, else -1;
  weights `rng.uniform(0.2, 2, n)`. The random draws happen in that order. The signal only works while `c` is positive.
- **`_filtered(**settings)`:** `FilteredForest(["a", "b"], **settings)`. The first model never sees `c`.
- **`_by_hand(X, y, weight, cutoff)`:** a second method without `LongCutoffForest`: a `RandomForestClassifier` with
  100 trees and ADR-065's other settings, its out-of-bag up-probabilities, and their `cutoff` quantile.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `settings_are…` | the defaults | the values in Contract. The five settings shared with `LongCutoffForest` equal its defaults. `get_params()` survives a round trip through JSON, which `strategy_id` needs, and `clone` keeps it | ADR-065, ADR-068 |
| `matches_two…` | train on the first 901 events, predict the rest, 100 trees; with weights, then without | equal to two forests from `_by_hand`: the first on `a` and `b` with 0.75, the second on its out-of-bag picks with all four features and 0.5. The probabilities of `second_.forest_` match to 1e-12, and so do all trades. `fit` returns the model | §1, §2 |
| `trades_are_some…` | train on 900 events, 100 trees | every trade is also a trade of a plain `LongCutoffForest` on `a` and `b`, and between 20% and 80% of those are kept | §2 |
| `filter_helps…` | `_events(n=2000, seed=1)`, train on 1,500 | the mean `signal` of the trades is more than 1.3 times that of the first model's trades | ADR-068 |
| `missing_values…` | a NaN in `a`, then in `d`, at `predict`; `a` all NaN at `fit` | each raises matching `missing` | `LongCutoffForest` |
| `too_few…` | train on 400 events, so about 100 picks | the first model trades, the combined one never does | §3 |
| `runs_through…` | `run_cpcv` on `_events(n=300)` with 40 trees and leaf 5, returns `0.05 * y`, cost 0.013, long-only, `register_trial=False` | between 3% and 30% of the entries are traded, each at `0.05 * y - 0.013` | ADR-061 |

With 901 training events, the first cutoff falls exactly on one event's probability. That event is not picked.

## Definition of Done

- [ ] Commit 1: `tests/research/models/test_filtered_forest.py` only, with exactly the 7 manifest functions. All 7 are
      red with `ModuleNotFoundError`, each on its own and none at collection. The existing 1005 tests stay green.
- [ ] Commit 2: `research/models/filtered.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the row for `filtered.py` shows `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 7 over the integration branch: 1005 to 1012.
- [ ] Every existing file is byte-identical to the integration branch, `backtest/results/ledger.h5` included.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
