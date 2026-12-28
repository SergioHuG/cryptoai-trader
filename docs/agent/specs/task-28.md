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
task_id: task-28
branch: feature/task-28-strategy-4
module: research/s3_run.py       # floor file for the Phase Gate; s3_report.py also changes, see Identity
depends_on: [task-27]            # merged to the integration branch (main) first — PROTOCOL.md §9

test_manifest:
  - file: tests/research/test_strategy_4.py
    functions:
      - test_each_asset_filters_the_base_in_adr_068
      - test_strategy_4_is_a_new_trial_and_the_old_ids_stand
      - test_run_asset_picks_the_model_by_asset
      - test_the_command_can_run_strategy_4_alone
      - test_strategy_4_takes_some_of_its_bases_trades
      - test_decision_at_the_end_of_s3
  # Edits to frozen files, exactly as listed under Test edits. Two old tests are removed there.
  - file: tests/research/test_s3_run.py
    functions: []
  - file: tests/research/test_s3_report.py
    functions: []
  - file: tests/research/test_strategy_3.py
    functions: []

dod:
  coverage_min_pct: 100
  docker_command: "scripts/test.sh"

out_of_scope:
  - "Any change to a module other than research/s3_run.py and research/s3_report.py."
  - "Any edit to an existing test file beyond the diff under Test edits."
  - "Running either module on real bars, trades or the real ledger. Only Sergio does that."
  - "Changing a setting, a feature, a base, or the strategy_id text of S1, S2, S3 or EMA."
  - "Choosing the bases in code. They are fixed in ADR-068 and copied here."
  - "The walk-forward check and the synthetic comparison (ADR-039), and anything on the held-back data."
  - "QUEUE.md, CLAUDE.md files and docs/design/: edited by Sergio, not by the agent."

escalation_triggers:
  - "research/s3_run.py, research/s3_report.py or an edited test file on main differs from 8a87f0f."
  - "The diff under Test edits does not apply cleanly."
  - "After commit 2, any existing test fails, or needs an edit beyond that diff."
  - "The implementation seems to need a new raise. This task adds none: do not add one and do not pragma it: STOP."
  - "Any file under backtest/results/ is created or changed by a test run."
  - "An oracle below cannot be satisfied without changing a locked ADR: ADR-039, ADR-054, ADR-055 or ADR-060 through
     ADR-068."
  - "A new third-party dependency would be required."
---

# Task 28: strategy 4 in the runner and the report

## Identity

- **Modules:** `research/s3_run.py` and `research/s3_report.py`. The report reads the runner's list of strategies,
  so changing one without the other breaks it. By committing this spec, Sergio approves this exception to DEC-2 and
  the edits under Test edits. The Phase Gate floor reads only `module`. `s3_report.py` has its own line under
  Definition of Done.
- **Task branch:** `feature/task-28-strategy-4`
- **Depends on:** `task-27`.
- **Why (ADR-068):** strategy 3 ran without a pass. Strategy 4 is the last one in the budget: a second model filters
  the trades of strategy 1 on BTC and of strategy 2 on ETH. After its run, the report has to say how S3 ends.

## Contract

Names and signatures must match exactly. If one turns out to be wrong, that is a spec bug: STOP.

**`research/s3_run.py`:** `__all__` stays as it is. New or changed:

```python
STRATEGIES = {..., "S4": PRICE_FEATURES + FLOW_FEATURES + REGIME_FEATURES}      # after S3
_BASES = {"BTC/USD": "S1", "ETH/USD": "S2"}                                     # ADR-068, 2026-12-28
_FILTERED = {asset: FilteredForest(STRATEGIES[base]) for asset, base in _BASES.items()}
```

**`research/s3_report.py`:** `base_strategy` is removed, also from `__all__`. The signature of `decision` stays as
it is.

Read `_MODEL` and `_FILTERED` when a function is called: the tests replace both.

## Behavior

### The runner

**1. `run_asset`** gives S4 the model `_FILTERED[asset]` and all ten features. S1, S2 and S3 keep `_MODEL`. The rest
of each call stays as it is.

**2. `strategy_id("S4")`** has the same parts as S3's, except for `name` and `model`. Its `model` names the models
of both assets, because the base differs between them:

```python
{"BTC/USD": {"FilteredForest": <its get_params()>}, "ETH/USD": {"FilteredForest": <its get_params()>}}
```

One text for both assets is fine: the ledger keeps the asset in a field of its own (ADR-058). The texts of S1, S2,
S3 and EMA must not change by a single character, or the report no longer finds the saved runs.

**3. The command** accepts `S4` after `--only`, and its default is now all five. This follows from `STRATEGIES`.

### The report

**4. `load_runs`** now needs S1, S2, S3, S4 and EMA, in that order. This follows from `STRATEGIES`, so only its
docstring changes.

**5. `decision`**

| If | The text starts with | and says |
|---|---|---|
| any verdict is exactly `pass` | `PASS` | each one that passed, like `S4 on ETH/USD`, joined by `, `, before the first full stop; that the walk-forward check, the synthetic comparison and the held-back data come next |
| else | `STOP` | that all 8 trials are used without a pass, so S3 ends, and that the stages after it stay closed until a new ADR changes something real (ADR-063). It names no asset |

A `provisional_pass` is not a pass. Any of the four strategies can pass here, because verdicts count at the end
(ADR-063, point 7).

**6. `main`** gates S1 to S4 and saves those eight verdicts. The tables get a column for S4. Both follow from
`STRATEGIES`.

**7. Docstrings.** Update every one that names three strategies, eight runs or what follows strategy 3. Also say:

- in `s3_run`: what S4 is, and its base on each asset.
- in `s3_report`: that with S4 run, this is the end of S3.

**Raises:** no new ones.

## Test edits

These are the only edits to frozen files. Apply this diff as it is, in commit 1, with `git apply --unidiff-zero`:

```diff
diff --git a/tests/research/test_s3_report.py b/tests/research/test_s3_report.py
index 4e42577..d977e1c 100644
--- a/tests/research/test_s3_report.py
+++ b/tests/research/test_s3_report.py
@@ -33 +33 @@ BTC, ETH = "BTC/USD", "ETH/USD"
-NAMES = ["S1", "S2", "S3", "EMA"]
+NAMES = ["S1", "S2", "S3", "S4", "EMA"]
@@ -80,4 +80,4 @@ def _run(asset, name, events, seed=0, share=0.5, runner=run_cpcv, **changed):
-def _eight_runs():
-    """BTC's three strategies pass every gate, ETH's three fail."""
-    events = {BTC: _events(seed=1, drift=0.05), ETH: _events(seed=2, drift=0.02)}
-    shares = {"S1": 0.8, "S2": 0.8, "S3": 0.8, "EMA": 0.1}
+def _ten_runs():
+    """BTC's four strategies pass every gate, ETH's four fail."""
+    events = {BTC: _events(seed=1, drift=0.08), ETH: _events(seed=2, drift=0.02)}
+    shares = {"S1": 0.8, "S2": 0.8, "S3": 0.8, "S4": 0.8, "EMA": 0.1}
@@ -152,0 +153 @@ def test_missing_run_raises(monkeypatch):
+    _run(BTC, "S4", events)
@@ -249 +250 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-    events, runs = _eight_runs()
+    events, runs = _ten_runs()
@@ -286 +287 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            "trials counted": ["6", "6", "6", "-"],
+            "trials counted": ["8", "8", "8", "8", "-"],
@@ -293 +294 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            assert _row(section, label, 4) == cells, label
+            assert _row(section, label, 5) == cells, label
@@ -308 +309 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-            assert _row(section, str(year), 8) == cells
+            assert _row(section, str(year), 10) == cells
@@ -323 +324 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-        assert expected["verdict"] == [verdict, verdict, verdict, "-"]
+        assert expected["verdict"] == [verdict, verdict, verdict, verdict, "-"]
@@ -325 +326 @@ def test_report_prints_and_saves_every_verdict(tmp_path, monkeypatch, capsys):
-    assert len(load_ledger(engine.DEFAULT_LEDGER_PATH)) == 8
+    assert len(load_ledger(engine.DEFAULT_LEDGER_PATH)) == 10
@@ -338 +339 @@ def test_other_bars_than_the_runs_raise(tmp_path, monkeypatch, capsys):
-    events, runs = _eight_runs()
+    events, runs = _ten_runs()
diff --git a/tests/research/test_s3_run.py b/tests/research/test_s3_run.py
index 3cffefa..38f90f1 100644
--- a/tests/research/test_s3_run.py
+++ b/tests/research/test_s3_run.py
@@ -116 +116,2 @@ def test_settings_are_the_approved_ones():
-        "S1": PRICE, "S2": PRICE + FLOW, "S3": PRICE + FLOW + REGIME
+        "S1": PRICE, "S2": PRICE + FLOW, "S3": PRICE + FLOW + REGIME,
+        "S4": PRICE + FLOW + REGIME,
diff --git a/tests/research/test_strategy_3.py b/tests/research/test_strategy_3.py
index e6534a4..50f3528 100644
--- a/tests/research/test_strategy_3.py
+++ b/tests/research/test_strategy_3.py
@@ -45,6 +44,0 @@ def _runner():
-def _report():
-    import research.s3_report
-
-    return research.s3_report
-
-
@@ -100,17 +93,0 @@ def _record_runs(monkeypatch):
-def _gated(psrs, verdicts=None):
-    """Results by asset and name; every verdict is ``fail`` unless given."""
-    verdicts = verdicts or {}
-    results = {}
-    for asset, values in psrs.items():
-        results[asset] = {
-            name: SimpleNamespace(
-                psr=psr,
-                gates=None if name == "EMA" else SimpleNamespace(
-                    verdict=verdicts.get((name, asset), "fail")
-                ),
-            )
-            for name, psr in zip(("S1", "S2", "S3", "EMA"), values, strict=True)
-        }
-    return results
-
-
@@ -175 +152 @@ def test_run_asset_runs_the_named_strategies_only(monkeypatch):
-    results = module.run_asset(ETH, events, sides)
+    results = module.run_asset(ETH, events, sides, ["S1", "S2", "S3", "EMA"])
@@ -205 +182 @@ def test_only_limits_what_the_command_registers(monkeypatch, capsys):
-    assert command("run") == (everything, 10)
+    assert command("run", "--only", *names) == (everything, 10)
@@ -209 +186 @@ def test_only_limits_what_the_command_registers(monkeypatch, capsys):
-        command("run", "--only", "S4")
+        command("run", "--only", "S5")
@@ -211,41 +187,0 @@ def test_only_limits_what_the_command_registers(monkeypatch, capsys):
-
-
-# -- The report -----------------------------------------------------------------
-
-
-def test_base_strategy_follows_adr_068():
-    cases = [
-        ((0.2, 0.3, 0.1, 0.9), "S2"),
-        ((0.1, 0.2, 0.3, 0.9), "S3"),
-        ((0.3, 0.3, 0.3, 0.9), "S1"),
-        ((0.1, 0.3, 0.3, 0.9), "S2"),
-        ((0.3, 0.3, 0.3 + 1e-12, 0.9), "S3"),
-    ]
-    for psrs, expected in cases:
-        assert _report().base_strategy(_gated({BTC: psrs})[BTC]) == expected
-
-
-def test_decision_after_strategy_3():
-    decision = _report().decision
-    psrs = {BTC: (0.9, 0.5, 0.4, 0.99), ETH: (0.1, 0.2, 0.96, 0.99)}
-
-    text = decision(_gated(psrs, {("S3", ETH): "provisional_pass"}))
-    assert text.startswith("STRATEGY 4")
-    assert "S1 on BTC/USD and S3 on ETH/USD" in text
-    assert "ADR-068" in text
-
-    low = {BTC: (0.2, 0.1, 0.1, 0.9), ETH: (0.0, 0.1, 0.05, 0.9)}
-    text = decision(_gated(low))
-    assert text.startswith("STRATEGY 4")
-    assert "S1 on BTC/USD and S2 on ETH/USD" in text
-
-    text = decision(_gated(psrs, {("S3", ETH): "pass"}))
-    assert text.startswith("PASS")
-    named = text.split(".")[0]
-    assert "S3 on ETH/USD" in named
-    assert BTC not in text
-    assert "S1" not in text and "S2" not in text
-
-    text = decision(_gated(psrs, {("S3", BTC): "pass", ("S2", ETH): "pass"}))
-    assert text.startswith("PASS")
-    assert "S3 on BTC/USD, S2 on ETH/USD" in text.split(".")[0]
```

| Edit | Why |
|---|---|
| `test_base_strategy_follows_adr_068` is removed | the bases are chosen and fixed, so the function is gone |
| `test_decision_after_strategy_3` is removed | `test_decision_at_the_end_of_s3` replaces it |
| `_report` and `_gated` leave `test_strategy_3.py` | only those two tests used them |
| `_eight_runs` becomes `_ten_runs`; counts 6 → 8 trials and 8 → 10 records; one more column | S4 has a run on each asset |
| BTC's made-up drift goes from 0.05 to 0.08 | with 8 trials the bar is higher, and all BTC runs must still pass |
| two tests of strategy 3 name S1, S2, S3 and EMA | they keep checking the same runs |
| `--only S4` → `--only S5` as the unknown name | S4 now exists |
| `STRATEGIES` gets S4 in `test_settings_are_the_approved_ones` | Contract |

## Numeric Oracles

### Test harness

All 6 tests are module-level functions in `tests/research/test_strategy_4.py`. Import both modules inside helpers.
An autouse fixture points `backtest.engine.DEFAULT_LEDGER_PATH` at `tmp_path`, as in the other files.

- **`_events(n=400, seed=0)`:** `rng = np.random.default_rng(seed)`; one event a day from 2025-01-01, each lasting 6
  hours; ten normal features; `signal = trend_1d * (entropy > 0)`; `up` is 1 where `signal + rng.normal(0, 0.7, n)`
  is above 0, else 0; returns 0.05 if up, else -0.05; weights `rng.uniform(0.2, 2, n)`. The random draws happen in
  that order. The benchmark's side is always 1. So `entropy` says when `trend_1d` works, and neither base sees
  `entropy`.
- **`_record_runs`:** replaces `run_cpcv` in `research.s3_run` by a stand-in that notes the asset, the name in the
  `strategy_id`, the model and X. Nothing is trained.
- **`_gated(verdicts)`:** made-up results by asset and name, `fail` unless given, all with a PSR of 0.97. EMA has no
  gates.

### Oracle table

| Case | Input | Expected | Source |
|---|---|---|---|
| `each_asset…` | `STRATEGIES["S4"]`, `_FILTERED` | all ten features; BTC then ETH, as in `ASSETS`; each model equals `FilteredForest(base)` with default settings, the base being the 5 price features on BTC and those plus the 3 flow features on ETH | ADR-068 |
| `strategy_4_is…` | the five ids; then ETH's model replaced by one on the price features | the first 12 characters of each id's SHA-256: S1 `abec78678342`, S2 `5e6dd54abef5`, S3 `d31769903952`, EMA `09e20d3d340b`. S4's JSON equals S3's apart from `name` and the `model` of §2, with 500 trees, leaf 25, sample 0.35, cutoffs 0.75 and 0.5, and random state 0. After the replacement, S4's id changes and S3's doesn't | the ids in `backtest/results/ledger.h5`; §2 |
| `run_asset_picks…` | `run_asset` on each asset without `names` | S1, S2, S3, S4, EMA in that order. S4 gets that asset's own model and all ten columns; S1 to S3 get `_MODEL` | §1 |
| `the_command…` | `run`; `run --only S4` | all ten runs, BTC first, and 12 lines; S4 on BTC and ETH, and 4 lines | §3 |
| `strategy_4_takes…` | the real engine on `_events()`; `_MODEL` and both filtered models with 40 trees and leaf 5; S1 and S4 on BTC, S2 and S4 on ETH | in every path, each trade of S4 is also a trade of its base. S4 keeps between 20% and 80% of them. The temporary ledger holds exactly those four runs | ADR-068, points 2 and 5 |
| `decision_at…` | S4 on ETH `provisional_pass`; S4 on ETH `pass` and S2 on ETH `provisional_pass`; S4 on BTC and S2 on ETH `pass` | `STOP`, naming ADR-063 and no asset; `PASS` naming only S4 on ETH; `PASS` naming both, BTC first | §5 |

`strategy_4_takes…` trains real forests and takes about 40 seconds.

## Coverage reachability

| New code | Reached by |
|---|---|
| Both models in `run_asset` | `run_asset_picks…` |
| Both kinds of `model` in `strategy_id` | `strategy_4_is…` |
| Both texts of `decision` | `decision_at…` |

## Definition of Done

- [ ] Commit 1: `tests/research/test_strategy_4.py` with exactly the 6 manifest functions, and the diff under Test
      edits. No other file. 9 tests are red, each on its own and none at collection: the 6 new ones, 2 in
      `test_s3_report.py` and 1 in `test_s3_run.py`. The other 1013 are green.
- [ ] Commit 2: `research/s3_run.py` and `research/s3_report.py` only. No test file touched. Docker green.
- [ ] In the full `scripts/test.sh` run, the rows for `s3_run.py` and `s3_report.py` both show `Miss = 0`. Zero
      pragmas.
- [ ] Test count goes from 1018 to 1022: 6 added, 2 removed.
- [ ] Every other existing file is byte-identical to the integration branch, `backtest/results/ledger.h5` included.
- [ ] Commit 3: `RUN-REPORT.md` emitted by the pre-push hook.

## Out of Scope and Escalation Triggers

The frontmatter lists are authoritative. Any trigger is an automatic STOP per PROTOCOL.md §5.
