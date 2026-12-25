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
task_id: task-21
branch: feature/task-21-long-cutoff-forest
module: research/models/forest.py    # floor file for the Phase Gate; the new package __init__.py also counts, see DoD
depends_on: [task-17]                # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/models/test_long_cutoff_forest.py
    functions:
      - test_default_settings_are_those_of_adr_065
      - test_goes_long_above_the_out_of_bag_cutoff
      - test_a_probability_equal_to_the_cutoff_does_not_trade
      - test_target_is_up_or_not_up
      - test_sample_weights_reach_the_forest
      - test_same_seed_repeats_and_clone_is_unfitted
      - test_trades_about_a_quarter_of_new_events
      - test_picks_events_that_go_up_more_often
      - test_missing_or_infinite_features_raise
      - test_target_without_both_classes_raises
      - test_events_never_out_of_bag_raise
      - test_engine_run_matches_fitting_by_hand

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to an existing file. This task only adds files."
  - "Changing or tuning any setting in ADR-065, or adding one it does not name."
  - "Features, labels, sample weights, or anything that reads real data (task-18 to task-20, task-23)."
  - "Building strategy_id (task-23)."
  - "Meta-labeling, position sizing, short signals, or a predict_proba method."
  - "n_jobs. Trees added up in a different order could move a probability across the cutoff."
  - "Sequential bootstrap. ADR-065 rejects it."
  - "Checking the range of the settings. ADR-065 fixes them."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "A research/models/ package already exists on main."
  - "Any existing test fails."
  - "The implementation seems to need a raise that Behavior does not list. Do not add the line and do not
     pragma it: STOP."
  - "A test comparing with the plain RandomForestClassifier fails although both use the same settings and
     seed."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-020, ADR-031, ADR-040, or ADR-060
     through ADR-066."
  - "A new third-party dependency would be required."
---

# Task 21: the S3 model, with its trade cutoff

## Identity

- **Module:** `research/models/forest.py`, plus the package's new `__init__.py`.
- **Task branch:** `feature/task-21-long-cutoff-forest`
- **Depends on:** `task-17`. It does not need task-18 to task-20, so it can be built before them.
- **Why (ADR-065):** strategies 1 to 3 use one forest with fixed settings. It goes long only on the events it
  rates highest. The engine only calls `predict()` (ADR-031), so the cutoff has to live inside the estimator.

## Contract

Signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`research/models/forest.py`**, with `__all__ = ["LongCutoffForest"]`:

```python
class LongCutoffForest(BaseEstimator):
    def __init__(self, n_estimators=500, min_samples_leaf=25, max_samples=0.35,
                 cutoff=0.75, random_state=0): ...
    def fit(self, X: pd.DataFrame, y, sample_weight=None): ...    # returns self
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...         # 1 = long, 0 = no trade
```

Fitted attributes: `forest_` (the fitted `RandomForestClassifier`) and `cutoff_` (a `float`).

**`research/models/__init__.py`** re-exports `LongCutoffForest` in its `__all__`.

`__init__` only stores its arguments, so `sklearn.base.clone` works.

## Behavior

**1. `fit`**, in this order:

1. Raise if `X` has a missing or infinite value.
2. The target is 1 where `y == 1` and 0 everywhere else, so `y` can be the label itself: 1, 0 or -1.
3. Raise unless both target classes are present.
4. Fit `RandomForestClassifier` with the five constructor settings and these fixed ones:
   `criterion="entropy"`, `max_features=None`, `class_weight="balanced_subsample"`, `oob_score=True`. Leave
   everything else at sklearn's default. Pass `sample_weight` on.
5. Raise if any training event was in every tree's sample. sklearn only warns, and gives that event a
   probability of 0 for both classes in `oob_decision_function_`.
6. `cutoff_` is `np.quantile` of the out-of-bag up-probabilities at `cutoff`, with numpy's default method.

**2. `predict`.** Raise if `X` has a missing or infinite value. Return 1 where the up-probability is strictly
above `cutoff_`, otherwise 0, as integers.

**3. Why the feature check.** sklearn's forest accepts NaN and would train on it without a word. A NaN here
means a feature was used before its warm-up ended.

**4. Docstrings.**

- Module: what the estimator is for, citing ADR-065.
- Class: the settings, that they are fixed by ADR-065 and not to be tuned, both fitted attributes, and what
  `y` may hold.
- `fit`: that `cutoff_` comes from out-of-bag probabilities of the training events only, so it never sees test
  events.

**Every raise the new code may contain:** three, all `ValueError`. The first is used by both `fit` and
`predict`; put it in one private helper.

| Condition | Message contains |
|---|---|
| `X` has a missing or infinite value | `missing or infinite` |
| the target has only one class | `both` |
| an event was never out of bag | `out of bag` |

## Numeric Oracles

Forest probabilities can change between sklearn versions, so no probability is written here. The oracle is a
plain `RandomForestClassifier` built in the test with the same settings and seed: the results must be equal, not
close.

### Test harness

All 12 tests are module-level functions in the new file. Do not add a `tests/research/models/__init__.py`; it is
not in the manifest. Import `LongCutoffForest` inside a helper or test function, never at the top of the file: at
commit 1 a top-level import breaks collection.

- **`_model(**overrides)`:** `LongCutoffForest` with `n_estimators=60` and `min_samples_leaf=5` unless overridden.
- **`_data(n=300, seed=0, strength=1.0)`:** `rng = np.random.default_rng(seed)`. `X` is
  `rng.normal(size=(n, 3))` with columns `a`, `b`, `c`, on daily UTC times from 2026-01-01. `y` is 1 where
  `strength * a + rng.normal(size=n) > 0`, otherwise -1.
- **`_reference(X, up, sample_weight=None)`:** the plain forest with 60 trees, leaf 5 and every other setting
  from Behavior §1, seed 0, and `np.quantile` of its out-of-bag up-probabilities at 0.75.
- **Weights:** `np.linspace(0.1, 2, len(X))`.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `default_settings…` | `LongCutoffForest()`, then fitted on `_data()` | `get_params()` is exactly the five defaults. The fitted `forest_` has `n_estimators=500`, `criterion="entropy"`, `max_features=None`, `min_samples_leaf=25`, `max_samples=0.35`, `bootstrap=True`, `class_weight="balanced_subsample"`, `oob_score=True`, `random_state=0`, `max_depth=None`, `n_jobs=None` | ADR-065 |
| `goes_long_above…` | fit on seed 0, predict seed 1 | `cutoff_` equals the reference cutoff. Predictions equal `reference probability > cutoff` and contain both 0 and 1. With `cutoff=0.5`, `cutoff_` is the reference median | §1, §2 |
| `a_probability_equal…` | after fitting, set `cutoff_` to the up-probability of training row 3 | row 3 gives 0; every row with a higher probability gives 1 | §2 |
| `target_is_up_or_not_up` | first 40 labels set to 0 | `cutoff_` equals that of a reference fitted on `y == 1` | §1 |
| `sample_weights_reach…` | fit with the weights | `cutoff_` equals the weighted reference, and differs from the unweighted fit | §1 |
| `same_seed_repeats…` | a fitted model, its `clone`, and seed 1 | the clone has the same params and no `cutoff_`; fitted, it gives the same `cutoff_`. Seed 1 gives a different one | Contract |
| `trades_about_a_quarter…` | 1,000 events with `strength=0`; 2,000 new events, seed 1; 200 trees, leaf 25 | between 15% and 35% of new events trade (0.229 in the trial build) | ADR-065 |
| `picks_events_that_go_up…` | 1,000 events; 1,000 new, seed 1; leaf 25 | over 75% of chosen events go up, against under 55% of all (0.80 and 0.49 in the trial build) | §2 |
| `missing_or_infinite…` | one cell set to NaN, then to infinity | `fit` and `predict` each raise matching `missing or infinite` | §1–§3 |
| `target_without_both…` | `y` all 1; all -1; and `y * 0.01`, as if returns were passed by mistake | each raises matching `both` | §1 |
| `events_never_out_of_bag…` | `n_estimators=1` | raises matching `out of bag`. Filter sklearn's own warning with `@pytest.mark.filterwarnings("ignore:Some inputs do not have OOB scores")` | §1 |
| `engine_run_matches…` | `run_walk_forward` on `_data()`, with the weights, `t1 = t0`, `event_returns = y * 0.05`, `n_wf_splits=2`, no embargo, cost 0.013, `allow_short=False`, `register_trial=False` | equals fitting by hand on events 0–99, then 0–199, predicting the next 100 each time, and taking `side * (event return - 0.013)`. Tolerance 1e-12. Some events trade and some do not | ADR-031, ADR-061 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Feature check in `fit` and in `predict` | `missing_or_infinite…` |
| One-class raise | `target_without_both…` |
| Never-out-of-bag raise | `events_never_out_of_bag…` |
| Cutoff and prediction | `goes_long_above…` |

## Definition of Done

- [ ] Commit 1: `tests/research/models/test_long_cutoff_forest.py` only, with exactly the 12 manifest functions.
      All 12 are red with `ModuleNotFoundError`, each on its own and none at collection. The existing 924 tests
      stay green.
- [ ] Commit 2: `research/models/__init__.py` and `research/models/forest.py` only. No test file touched. Docker
      green.
- [ ] In the full `scripts/test.sh` run, the rows for both new files show `Miss = 0`. Zero pragmas.
- [ ] Test count rises by exactly 12 over the integration branch: 924 to 936.
- [ ] Every existing file is byte-identical to the integration branch.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
