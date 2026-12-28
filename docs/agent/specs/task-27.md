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
task_id: task-27
branch: feature/task-27-strategy-3
module: research/s3_run.py       # floor file for the Phase Gate; s3_report.py also changes, see Identity
depends_on: [task-26]            # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/test_strategy_3.py
    functions:
      - test_events_carry_all_ten_features
      - test_missing_regime_feature_at_an_event_raises
      - test_strategy_3_is_a_new_trial_and_the_old_ids_stand
      - test_run_asset_runs_the_named_strategies_only
      - test_only_limits_what_the_command_registers
      - test_base_strategy_follows_adr_068
      - test_decision_after_strategy_3
  # Edits to frozen files, exactly as listed under Test edits. One old test is removed there.
  - file: tests/research/test_s3_run.py
    functions: []
  - file: tests/research/test_s3_report.py
    functions: []

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than research/s3_run.py and research/s3_report.py."
  - "Any edit to an existing test file beyond the diff under Test edits."
  - "Strategy 4: its strategy_id, its place in the runner, or an import of FilteredForest (a later task)."
  - "Running either module on real bars, trades or the real ledger. Only Sergio does that."
  - "Changing a setting, a feature, or the strategy_id text of S1, S2 or EMA. The saved runs are found by it."
  - "The walk-forward check and the synthetic comparison (ADR-039), and anything on the held-back data."
  - "Setting OPENBLAS_NUM_THREADS in code. It goes in the docstring only."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/s3_run.py, research/s3_report.py or either edited test file on main differs from ada8119."
  - "The diff under Test edits does not apply cleanly."
  - "After commit 2, any existing test fails, or needs an edit beyond that diff."
  - "The implementation seems to need a new raise. This task adds none: do not add one and do not pragma it:
     STOP."
  - "Any file under backtest/results/ is created or changed by a test run."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-039, ADR-054, ADR-055 or ADR-060
     through ADR-068."
  - "A new third-party dependency would be required."
---

# Task 27: strategy 3 in the runner and the report

## Identity

- **Modules:** `research/s3_run.py` and `research/s3_report.py`. The report reads the runner's list of strategies,
  so changing one without the other breaks it. By committing this spec, Sergio approves this exception to DEC-2 and
  the edits under Test edits. The Phase Gate floor reads only `module`. `s3_report.py` has its own line under
  Definition of Done.
- **Task branch:** `feature/task-27-strategy-3`
- **Depends on:** `task-26`, for the test count only.
- **Why (ADR-067, ADR-068):** strategy 3 adds entropy and SADF to strategy 2. After its run, the report has to say
  whether S3 is over or what strategy 4 filters.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`research/s3_run.py`:** `__all__` stays as it is.

```python
STRATEGIES = {"S1": PRICE_FEATURES, "S2": PRICE_FEATURES + FLOW_FEATURES,
              "S3": PRICE_FEATURES + FLOW_FEATURES + REGIME_FEATURES}
_NAMES = (*STRATEGIES, _BENCHMARK)                  # S1, S2, S3, EMA

def run_asset(asset: str, events: EventSet, sides: pd.Series, names=_NAMES) -> dict[str, BacktestResult]: ...
```

**`research/s3_report.py`:** `CHECKPOINT_PSR` and `checkpoint` are removed. In `__all__`, `base_strategy` and
`decision` take the place of `checkpoint`, in that order.

```python
def base_strategy(runs: dict[str, BacktestResult]) -> str: ...
def decision(gated: dict[str, dict[str, BacktestResult]]) -> str: ...     # by asset, then by name, EMA included
```

Import `build_regime_features` by name into `research.s3_run`: the tests replace it there.

## Behavior

### The runner

**1. `prepare_events`** puts the two columns of `build_regime_features(close)` after the eight of
`build_features(bars)`. Both work on all bars before `_END`, and the events are picked afterward. The existing
"warming up" raise now covers all ten columns.

**2. `run_asset`** runs only the strategies in `names`, in that order. The rest of each call stays as it is.

**3. The command** gets `--only`, which takes one or more of `S1`, `S2`, `S3` and `EMA` and defaults to all four.
argparse rejects any other name. `main` passes the choice to `run_asset`. `check` accepts the option and still
registers nothing.

**4. `strategy_id`** does not change. S3 gets its own id because its name and features differ.

### The report

**5. `load_runs`** now needs S1, S2, S3 and EMA, in that order. This follows from `STRATEGIES`, so only its
docstring changes.

**6. `base_strategy`** takes one asset's results and returns the strategy with the highest `psr`, never EMA. On an
exact tie, it returns the one with fewer features (ADR-068, point 1). Do not round.

**7. `decision`**

| If | The text starts with | and says |
|---|---|---|
| any verdict is exactly `pass` | `PASS` | each one that passed, like `S3 on ETH/USD`, joined by `, `, before the first full stop; that strategy 4 doesn't run; that the walk-forward check, the synthetic comparison and the held-back data come next |
| else | `STRATEGY 4` | the base of each asset, joined by ` and `, like `S1 on BTC/USD and S3 on ETH/USD`; that this must be written into ADR-068 before strategy 4 runs |

A `provisional_pass` is not a pass. The PSR of 0.80 no longer matters: it was the rule for the checkpoint, which is
done (ADR-063).

**8. `main`** gates S1, S2 and S3, and saves those six verdicts. The tables get a column for S3. The last line
starts with `Decision: ` instead of `Checkpoint: `. The order of work and both raises stay as they are.

**9. Docstrings.** Update every one that names two strategies, six runs, eight features or the checkpoint. Also say:

- in `s3_run`: the `--only` option, and that preparing takes about four times as long unless
  `OPENBLAS_NUM_THREADS=1` is set.
- in `s3_report`: that the checkpoint after S2 said to go on, and what follows S3 (ADR-068).

**Raises:** no new ones.

## Test edits

These are the only edits to frozen files. Apply this diff as it is, in commit 1, with `git apply --unidiff-zero`:

```diff
diff --git a/tests/research/test_s3_report.py b/tests/research/test_s3_report.py
index 01e2b7e..4e42577 100644
--- a/tests/research/test_s3_report.py
+++ b/tests/research/test_s3_report.py
@@ -11 +10,0 @@ import math
-from types import SimpleNamespace
@@ -34 +33,2 @@ BTC, ETH = "BTC/USD", "ETH/USD"
-NAMES = ["S1", "S2", "EMA"]
+NAMES = ["S1", "S2", "S3", "EMA"]
+STRATEGIES = NAMES[:-1]
@@ -80,2 +80,2 @@ def _run(asset, name, events, seed=0, share=0.5, runner=run_cpcv, **changed):
-def _six_runs():
-    """BTC's two strategies pass every gate, ETH's two fail."""
+def _eight_runs():
+    """BTC's three strategies pass every gate, ETH's three fail."""
@@ -83 +83 @@ def _six_runs():
-    shares = {"S1": 0.8, "S2": 0.8, "EMA": 0.1}
+    shares = {"S1": 0.8, "S2": 0.8, "S3": 0.8, "EMA": 0.1}
@@ -151,0 +152 @@ def test_missing_run_raises(monkeypatch):
+    _run(BTC, "S3", events)
@@ -243,25 +243,0 @@ def test_buy_and_hold_pays_one_round_trip():
-def test_checkpoint_follows_adr_063():
-    module = _module()
-    assert module.CHECKPOINT_PSR == 0.80
-
-    def text(*trials):
-        return module.checkpoint({
-            f"trial-{i}": SimpleNamespace(psr=psr, gates=SimpleNamespace(verdict=verdict))
-            for i, (psr, verdict) in enumerate(trials, start=1)
-        })
-
-    stop = text((0.7999, "fail"), (0.1, "fail"))
-    assert stop.startswith("STOP")
-    assert "trial-" not in stop
-
-    go_on = text((0.80, "fail"), (0.1, "fail"), (0.9, "provisional_pass"))
-    assert go_on.startswith("CONTINUE")
-    assert "trial-1, trial-3" in go_on
-    assert "trial-2" not in go_on
-
-    passed = text((0.85, "fail"), (0.96, "pass"))
-    assert passed.startswith("PASS")
-    assert "trial-2" in passed.split(".")[0]
-    assert "trial-1" not in passed
-
-
@@ -273 +249 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-    events, runs = _six_runs()
+    events, runs = _eight_runs()
@@ -283 +259 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            for name in ("S1", "S2")
+            for name in STRATEGIES
@@ -310 +286 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            "trials counted": ["4", "4", "-"],
+            "trials counted": ["6", "6", "6", "-"],
@@ -317 +293 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            assert _row(section, label, 3) == cells, label
+            assert _row(section, label, 4) == cells, label
@@ -332 +308 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            assert _row(section, str(year), 6) == cells
+            assert _row(section, str(year), 8) == cells
@@ -339 +315 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-        for name in ("S1", "S2"):
+        for name in STRATEGIES:
@@ -347 +323 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-        assert expected["verdict"] == [verdict, verdict, "-"]
+        assert expected["verdict"] == [verdict, verdict, verdict, "-"]
@@ -349 +325 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-    assert len(load_ledger(engine.DEFAULT_LEDGER_PATH)) == 6
+    assert len(load_ledger(engine.DEFAULT_LEDGER_PATH)) == 8
@@ -355 +331 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-    assert decision.startswith("Checkpoint: PASS")
+    assert decision.startswith("Decision: PASS")
@@ -357 +333 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-    assert "S1 on BTC/USD" in named and "S2 on BTC/USD" in named
+    assert all(f"{name} on BTC/USD" in named for name in STRATEGIES)
@@ -362 +338 @@ def test_other_bars_than_the_runs_raise(tmp_path, monkeypatch, capsys):
-    events, runs = _six_runs()
+    events, runs = _eight_runs()
diff --git a/tests/research/test_s3_run.py b/tests/research/test_s3_run.py
index 98ca155..3cffefa 100644
--- a/tests/research/test_s3_run.py
+++ b/tests/research/test_s3_run.py
@@ -37,0 +38 @@ FLOW = ["flow_1d", "flow_5d", "vpin"]
+REGIME = ["entropy", "sadf"]
@@ -114 +115,3 @@ def test_settings_are_the_approved_ones():
-    assert module.STRATEGIES == {"S1": PRICE, "S2": PRICE + FLOW}
+    assert module.STRATEGIES == {
+        "S1": PRICE, "S2": PRICE + FLOW, "S3": PRICE + FLOW + REGIME
+    }
@@ -172,0 +176 @@ def test_events_outside_the_window_or_in_the_crash_are_left_out(monkeypatch):
+    monkeypatch.setattr(module, "build_regime_features", lambda close: features[[]])
@@ -205 +209,3 @@ def test_nothing_after_the_window_is_used(monkeypatch):
-        events.features, build_features(cut).loc[events.t1.index], check_names=False
+        events.features[PRICE + FLOW],
+        build_features(cut).loc[events.t1.index],
+        check_names=False,
@@ -291 +297 @@ def test_engine_gets_returns_before_costs(monkeypatch):
-    results = module.run_asset("ETH/USD", events, sides)
+    results = module.run_asset("ETH/USD", events, sides, ["S1", "S2", "EMA"])
@@ -353 +359 @@ def test_check_saves_nothing_and_run_saves_six_trials(tmp_path, monkeypatch, cap
-    module.main(["run", *paths])
+    module.main(["run", "--only", "S1", "S2", "EMA", *paths])
```

| Edit | Why |
|---|---|
| `test_checkpoint_follows_adr_063` is removed, with the import only it used | the function is gone; `test_decision_after_strategy_3` replaces it |
| `_six_runs` becomes `_eight_runs`; counts 4 → 6 trials and 6 → 8 records; one more column | S3 has a run on each asset |
| `Checkpoint: PASS` → `Decision: PASS` | §8 |
| two tests of the runner name S1, S2 and EMA | they keep checking the same six runs |
| `test_nothing_after_the_window…` compares the first eight columns with `build_features` | the new file checks the other two |
| `test_events_outside…` replaces `build_regime_features` by a stand-in without columns | its made-up bars are too few for SADF |

## Numeric Oracles

### Test harness

All 7 tests are module-level functions in `tests/research/test_strategy_3.py`. Import both modules inside helpers.
An autouse fixture points `backtest.engine.DEFAULT_LEDGER_PATH` at `tmp_path`, as in the other two files.

- **`_bars(n=7600, seed=0)`:** as in `test_s3_run.py`: random closes, one bar every 15 minutes from 2026-01-01
  00:15.
- **`_short_window`:** sets `_START` to 2026-01-20 and `_END` to 2026-03-20.
- **`_small_events`:** an `EventSet` with three events and all ten feature columns.
- **`_record_runs`:** replaces `run_cpcv` in `research.s3_run` by a stand-in that notes the asset, the name in the
  `strategy_id`, the model's class and the columns of X. Nothing is trained.
- **`_gated(psrs, verdicts)`:** made-up results by asset and name with a `psr` and a verdict, `fail` unless given.
  EMA has no gates.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `events_carry…` | `_bars()` with the short window | ten columns in the order price, flow, `entropy`, `sadf`. The first eight equal `build_features` and the last two `build_regime_features`, both on the bars before `_END`, at the event starts | §1 |
| `missing_regime…` | regime features of 0, then a NaN in `sadf` at the fourth event | passes; raises matching `warming up at 1 event` | §1 |
| `strategy_3_is…` | the four ids | the first 12 characters of each id's SHA-256: S1 `abec78678342`, S2 `5e6dd54abef5`, EMA `09e20d3d340b`. S3's JSON equals S2's apart from `name` and `features` | the ids in `backtest/results/ledger.h5` |
| `run_asset_runs…` | `run_asset` without `names`, then with `["S3"]` | S1, S2 and S3 on 5, 8 and 10 columns with `LongCutoffForest`, then EMA on `ema_side`; then S3 only | §2 |
| `only_limits…` | `run`; `run --only S3`; `check --only S3`; `run --only S4` | all eight runs, BTC first; S3 on BTC and ETH; none; `SystemExit` and none. `run` prints 10 lines and `run --only S3` prints 4 | §3 |
| `base_strategy…` | PSRs of S1, S2, S3, EMA: (.2, .3, .1, .9), (.1, .2, .3, .9), (.3, .3, .3, .9), (.1, .3, .3, .9), (.3, .3, .3 + 1e-12, .9) | S2, S3, S1, S2, S3 | §6 |
| `decision_after…` | no `pass`, S3 on ETH `provisional_pass`; no `pass` and all PSRs at most 0.2; S3 on ETH `pass`; S3 on BTC and S2 on ETH `pass` | `STRATEGY 4` with S1 on BTC and S3 on ETH; `STRATEGY 4` with S1 on BTC and S2 on ETH; `PASS` naming only S3 on ETH; `PASS` naming both | §7 |

## Coverage reachability

| New code | Reached by |
|---|---|
| Both branches in `run_asset` | `run_asset_runs…` |
| Both texts of `decision` | `decision_after…` |

## Definition of Done

- [ ] Commit 1: `tests/research/test_strategy_3.py` with exactly the 7 manifest functions, and the diff under Test
      edits. No other file. 13 tests are red, each on its own and none at collection: the 7 new ones, 4 in
      `test_s3_run.py` and 2 in `test_s3_report.py`. The other 1005 are green.
- [ ] Commit 2: `research/s3_run.py` and `research/s3_report.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the rows for `s3_run.py` and `s3_report.py` both show `Miss = 0`. Zero
      pragmas.
- [ ] Test count goes from 1012 to 1018: 7 added, 1 removed.
- [ ] Every other existing file is byte-identical to the integration branch, `backtest/results/ledger.h5` included.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
