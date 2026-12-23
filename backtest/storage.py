"""backtest.storage -- HDF5 append/load for the trial ledger, saved runs
and verdict snapshots (Phase 2, Task 6; run store in task-13, ADR-055).
The only module in ``backtest/`` that opens an HDFStore; ``ledger.py``
stays pure compute, no I/O.

Local key constants live here deliberately, NOT in ``data/hdf5_keys.py``
(Step 0c): those are a symbol/threshold -> group-name convention for the
bars/labels file, a different axis entirely. Backtest is keyed by
``trial_id`` throughout, with three top-level namespaces:

    /ledger/trial_{trial_id}   -- one entry per real-data trial
    /runs/trial_{trial_id}     -- that trial's full paths matrix and scalars
    /verdicts/trial_{trial_id}/at_{evaluated_at.value}
                               -- one dated gate evaluation of that trial

Runs and verdicts are not keyed by ``config_hash``: a candidate and its
benchmark must share one, so a config-keyed store would keep only one of
them (ADR-055).

The trial ledger lives in its own file, ``backtest/results/ledger.h5``
(tracked in git, ADR-053), separate from the run store,
``backtest/results/backtest.h5`` (ignored). Every function here takes
the store path from its caller; no path constant is defined here.

Everything here is append-ONLY by design. For the ledger that is the
"you can't hide trials" ethic (Q11): :func:`append_trial` raises rather
than overwrite if a ``trial_id`` already exists, and no function here
ever drops a trial based on identity collisions -- deduping by
``(asset, strategy_id, config_hash)`` (benchmarks skipped, ADR-058) is
:mod:`backtest.ledger`'s reduction-time concern, not a storage-time one.
Benchmark records are stored and loaded like any other.
Re-running the same config on purpose is a normal, expected event that
must still show up in the physical record; only :func:`backtest.ledger.n_trials`
et al. treat it as superseded.

A stored verdict is history, not the current answer: DSR and PBO change
as the ledger grows (ADR-055). This module only stores and returns the
payload; its meaning belongs to :mod:`backtest.engine`.

The load functions fail loud on a missing store or missing key -- the
same posture ``research.labels.storage.load_labels`` uses, for the same
reason: a lookup by a specific identity (a trial_id) is almost always a
typo when absent, not a resumable checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from backtest.ledger import TrialRecord

__all__ = [
    "append_trial",
    "load_ledger",
    "append_run",
    "load_run_entry",
    "append_verdict",
    "load_verdict_entries",
]

_HDF5_COMPLEVEL: int = 5
_HDF5_COMPLIB: str = "blosc"

_LEDGER_PREFIX: str = "/ledger/trial_"
_RUNS_PREFIX: str = "/runs/trial_"
_VERDICTS_PREFIX: str = "/verdicts/trial_"


def _trial_key(trial_id: str) -> str:
    """Return the full HDFStore key for a trial. Example:
    '/ledger/trial_a1b2c3d4'."""
    return f"{_LEDGER_PREFIX}{trial_id}"


def append_trial(record: TrialRecord, store_path: Path) -> None:
    """Append one trial to the ledger. Append-only: raises rather than
    overwrites if ``record.trial_id`` already exists -- a duplicate
    trial_id is a caller bug (trial_ids must be unique per physical
    run), never a legitimate re-run (re-runs get a fresh trial_id and
    are handled by dedup at read time).

    Persists ``record.returns`` as the table body; every other field
    (including ``strategy_id``, ``is_benchmark`` and ``asset``) is written
    as a ``storer.attrs`` scalar.

    Raises
    ------
    KeyError
        If ``record.trial_id`` is already present in the store.
    """
    key = _trial_key(record.trial_id)
    mode = "a" if store_path.exists() else "w"
    with pd.HDFStore(
        store_path, mode=mode, complevel=_HDF5_COMPLEVEL, complib=_HDF5_COMPLIB
    ) as store:
        if key in store:
            raise KeyError(
                f"append_trial: trial_id={record.trial_id!r} already "
                f"exists at {key!r} -- the ledger is append-only; "
                f"trial_ids must be unique per physical run."
            )
        store.put(key, record.returns, format="table", data_columns=True)
        storer = store.get_storer(key)
        storer.attrs["trial_id"] = record.trial_id
        storer.attrs["config_hash"] = record.config_hash
        storer.attrs["created_at"] = record.created_at.isoformat()
        storer.attrs["mode"] = record.mode
        storer.attrs["sharpe"] = record.sharpe
        storer.attrs["n_bets"] = record.n_bets
        storer.attrs["strategy_id"] = record.strategy_id
        storer.attrs["is_benchmark"] = record.is_benchmark
        storer.attrs["asset"] = record.asset


def load_ledger(store_path: Path) -> list:
    """Load every trial ever appended, as a ``list[TrialRecord]`` --
    deduping (by ``(asset, strategy_id, config_hash)``, CPCV before
    walk-forward, then latest ``created_at``; benchmarks skipped; ADR-058) is
    :mod:`backtest.ledger`'s job, not this function's; this returns the
    full, undeduped physical record, benchmark records included.
    ``strategy_id``, ``asset`` and ``is_benchmark`` are normalized with
    ``str`` and ``bool`` because pytables can return numpy scalars.

    Raises
    ------
    FileNotFoundError
        If ``store_path`` does not exist.
    KeyError
        If the store exists but no trial has ever been appended to it.
    """
    if not store_path.exists():
        raise FileNotFoundError(f"No HDF5 store at {store_path}.")
    records = []
    with pd.HDFStore(store_path, mode="r") as store:
        for key in store.keys():
            if not key.startswith(_LEDGER_PREFIX):
                continue
            returns = store[key]
            attrs = store.get_storer(key).attrs
            records.append(
                TrialRecord(
                    trial_id=str(attrs["trial_id"]),
                    config_hash=str(attrs["config_hash"]),
                    created_at=str(attrs["created_at"]),
                    mode=str(attrs["mode"]),
                    sharpe=float(attrs["sharpe"]),
                    n_bets=int(attrs["n_bets"]),
                    returns=returns,
                    strategy_id=str(attrs["strategy_id"]),
                    is_benchmark=bool(attrs["is_benchmark"]),
                    asset=str(attrs["asset"]),
                )
            )
    if not records:
        raise KeyError(
            f"load_ledger: no trials have ever been appended to {store_path}."
        )
    return records


def _append_entry(
    key: str, body: pd.DataFrame | pd.Series, payload: dict, store_path: Path
) -> None:
    """Write ``body`` as a table at ``key`` with ``payload`` as JSON text in
    one ``storer.attrs`` entry. Raises ``KeyError`` if ``key`` already exists.
    The payload is serialized first, so a bad one leaves nothing behind."""
    text = json.dumps(payload)
    mode = "a" if store_path.exists() else "w"
    with pd.HDFStore(
        store_path, mode=mode, complevel=_HDF5_COMPLEVEL, complib=_HDF5_COMPLIB
    ) as store:
        if key in store:
            raise KeyError(
                f"{key!r} already exists in {store_path} -- the run store is "
                f"append-only."
            )
        store.put(key, body, format="table")
        store.get_storer(key).attrs["payload"] = text


def _open_existing(store_path: Path) -> pd.HDFStore:
    """Open ``store_path`` read-only; raise rather than create it."""
    if not store_path.exists():
        raise FileNotFoundError(f"No HDF5 store at {store_path}.")
    return pd.HDFStore(store_path, mode="r")


def _read_payload(store: pd.HDFStore, key: str) -> dict:
    """Parse the JSON payload at ``key``; pytables can return numpy.str_."""
    return json.loads(str(store.get_storer(key).attrs["payload"]))


def append_run(
    trial_id: str, paths: pd.DataFrame, payload: dict, store_path: Path
) -> None:
    """Save one run's dense ``paths`` matrix and JSON-serializable ``payload``
    under its ``trial_id`` (ADR-055).

    ``paths`` columns are integer ``path_id``s, so the table is stored WITHOUT
    ``data_columns`` (pytables rejects non-string labels there).

    Raises
    ------
    KeyError
        If a run is already saved for ``trial_id`` (append-only).
    """
    _append_entry(f"{_RUNS_PREFIX}{trial_id}", paths, payload, store_path)


def load_run_entry(trial_id: str, store_path: Path) -> tuple[pd.DataFrame, dict]:
    """Return ``(paths, payload)`` as saved by :func:`append_run`. The index
    ``freq`` is not kept by HDF5.

    Raises
    ------
    FileNotFoundError
        If ``store_path`` does not exist.
    KeyError
        If no run is saved for ``trial_id``.
    """
    key = f"{_RUNS_PREFIX}{trial_id}"
    with _open_existing(store_path) as store:
        if key not in store:
            raise KeyError(
                f"load_run_entry: no run saved for trial_id={trial_id!r} in "
                f"{store_path}."
            )
        return store[key], _read_payload(store, key)


def append_verdict(
    trial_id: str, evaluated_at: pd.Timestamp, payload: dict, store_path: Path
) -> None:
    """Save one dated gate evaluation of ``trial_id`` (ADR-055). A trial can
    hold many, one per ``evaluated_at``.

    Raises
    ------
    KeyError
        If this trial already has an entry at ``evaluated_at`` (append-only).
    """
    stamp = evaluated_at.value
    _append_entry(
        f"{_VERDICTS_PREFIX}{trial_id}/at_{stamp}", pd.Series([stamp]), payload,
        store_path,
    )


def load_verdict_entries(trial_id: str, store_path: Path) -> list[dict]:
    """Return every verdict payload saved for exactly ``trial_id``, oldest
    evaluation first, whatever order they were appended in.

    Raises
    ------
    FileNotFoundError
        If ``store_path`` does not exist.
    KeyError
        If no verdict is saved for ``trial_id``.
    """
    prefix = f"{_VERDICTS_PREFIX}{trial_id}/at_"
    with _open_existing(store_path) as store:
        keys = [key for key in store.keys() if key.startswith(prefix)]
        if not keys:
            raise KeyError(
                f"load_verdict_entries: no verdict saved for "
                f"trial_id={trial_id!r} in {store_path}."
            )
        keys.sort(key=lambda key: int(key.removeprefix(prefix)))
        return [_read_payload(store, key) for key in keys]
