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
| task-16 | `backtest/ledger.py` + `backtest/engine.py` (PBO compares trials with similar date coverage; ADR-059) | `docs/agent/specs/task-16.md` | SPEC READY |

## Status values

- `QUEUED` — not started, no spec required yet
- `SPEC READY` — spec committed, agent may be dispatched
- `IN FLIGHT` — agent run active
- `BLOCKED` — open `*.BLOCKED.md` on the task branch; branch frozen
- `DONE` — merged to the integration branch
