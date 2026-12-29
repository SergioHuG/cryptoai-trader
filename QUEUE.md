# QUEUE.md — Task Queue

Owned by Sergio. The agent never writes to this file (PROTOCOL.md §12).

One task in flight globally at any time (PROTOCOL.md §9).

| Task | Module | Spec | Status |
|---|---|---|---|
| task-07 | `backtest/engine.py` (`_fit_predict_returns`, `run_walk_forward`) | `docs/agent/specs/task-07.md` | DONE |
| task-08 | `backtest/engine.py` (`run_cpcv`) | `docs/agent/specs/task-08.md` | DONE |
| task-09 | `backtest/engine.py` (`run_synthetic`, gate assembly, ledger) | `docs/agent/specs/task-09.md` | DONE |
| task-12 | `backtest/ledger.py` + `backtest/storage.py` (trial identity, benchmark tag) | `docs/agent/specs/task-12.md` | DONE |
| task-10 | `backtest/__init__.py` | `docs/agent/specs/task-10.md` | DONE |
| task-13 | `backtest/storage.py` + `backtest/engine.py` + `backtest/__init__.py` (run store, verdict snapshots; ADR-055) | `docs/agent/specs/task-13.md` | DONE |
| task-11 | `research/validation/purge.py` (purge handles off-event `t1`; ADR-056) | `docs/agent/specs/task-11.md` | DONE |
| task-14 | `backtest/metrics.py` + `backtest/engine.py` (PSR accounts for overlapping labels; ADR-057) | `docs/agent/specs/task-14.md` | DONE |
| task-15 | `backtest/ledger.py` + `backtest/storage.py` + `backtest/metrics.py` + `backtest/engine.py` (asset on every trial, daily PBO; ADR-058) | `docs/agent/specs/task-15.md` | DONE |
| task-16 | `backtest/ledger.py` + `backtest/engine.py` (PBO compares trials with similar date coverage; ADR-059) | `docs/agent/specs/task-16.md` | DONE |
| task-17 | `backtest/config.py` + `backtest/engine.py` (trading costs, long-only switch; ADR-061) | `docs/agent/specs/task-17.md` | DONE |
| task-18 | `data/kraken_trades.py` (Kraken trade-file reader; ADR-060) | `docs/agent/specs/task-18.md` | DONE |
| task-19 | `data/dollar_bars.py` (S3 dollar bars, 24 a day; ADR-060) | `docs/agent/specs/task-19.md` | DONE |
| task-20 | `research/features/bar_features.py` (eight S3 features; ADR-064) | `docs/agent/specs/task-20.md` | DONE |
| task-21 | `research/models/forest.py` (model wrapper with trade cutoff; ADR-065) | `docs/agent/specs/task-21.md` | DONE |
| task-22 | `research/ema_benchmark.py` (EMA benchmark on S3 events; ADR-050) | `docs/agent/specs/task-22.md` | DONE |
| task-23 | `research/s3_run.py` (S3 runner; ADR-062, ADR-063, ADR-066) | `docs/agent/specs/task-23.md` | DONE |
| task-24 | `research/s3_report.py` (S3 report; ADR-039, ADR-061, ADR-063) | `docs/agent/specs/task-24.md` | DONE |
| task-25 | `research/features/regime_features.py` (entropy and SADF; ADR-067) | `docs/agent/specs/task-25.md` | DONE |
| task-26 | `research/models/filtered.py` (strategy 4's two-model wrapper; ADR-068) | `docs/agent/specs/task-26.md` | DONE |
| task-27 | `research/s3_run.py` (strategy 3 in runner and report; ADR-067, ADR-068) | `docs/agent/specs/task-27.md` | DONE |
| task-28 | `research/s3_run.py` (strategy 4 in runner and report; ADR-068) | `docs/agent/specs/task-28.md` | DONE |
| task-29 | `agents/coordinator.py` (closed candles only; ADR-050) | `docs/agent/specs/task-29.md` | DONE |
| task-30 | `agents/risk.py` (size by loss at the stop, costs included; ADR-006) | `docs/agent/specs/task-30.md` | DONE |
| task-31 | `execution/paper.py` (simulated fills and exits; ADR-070) | `docs/agent/specs/task-31.md` | DONE |
| task-39 | `agents/risk.py` (stop and target on the right side of the entry; ADR-006, ADR-070) | `docs/agent/specs/task-39.md` | SPEC READY |

## Status values

- `QUEUED` — not started, no spec required yet
- `SPEC READY` — spec committed, agent may be dispatched
- `IN FLIGHT` — agent run active
- `BLOCKED` — open `*.BLOCKED.md` on the task branch; branch frozen
- `DONE` — merged to the integration branch
