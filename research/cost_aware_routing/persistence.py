"""SQLite persistence modes for the Chapter 33 routing harness.

Three stores share one append-only step schema:

* in-memory: a Python list, no SQLite
* incremental: append-only inserts with batched commits
* full replay: re-read every prior step and rebuild the digest chain
  before the next routing step, then insert and commit

Latency is measured by the caller. Nothing here converts time into energy.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any


def _canonical_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


class InMemoryStore:
    """Compute-only baseline. Prior steps stay in a list."""

    mode = "in_memory"

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def replay_before_step(self) -> None:
        return None

    def append_step(self, payload: dict[str, Any]) -> None:
        self._rows.append(dict(payload))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.flush()
        self._rows.clear()

    @property
    def step_count(self) -> int:
        return len(self._rows)


class IncrementalStore:
    """Matched-persistence baseline. Append-only inserts, batched commits."""

    mode = "incremental"

    def __init__(self, batch_size: int = 32) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._batch_size = batch_size
        self._pending = 0
        handle = tempfile.NamedTemporaryFile(prefix="car033_", suffix=".db", delete=False)
        handle.close()
        self._path = Path(handle.name)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute(
            "CREATE TABLE steps ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "payload TEXT NOT NULL, "
            "digest TEXT NOT NULL)"
        )
        self._conn.commit()
        self._count = 0

    def replay_before_step(self) -> None:
        return None

    def append_step(self, payload: dict[str, Any]) -> None:
        text = _canonical_payload(payload)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._conn.execute(
            "INSERT INTO steps(payload, digest) VALUES (?, ?)",
            (text, digest),
        )
        self._pending += 1
        self._count += 1
        if self._pending >= self._batch_size:
            self.flush()

    def flush(self) -> None:
        if self._pending:
            self._conn.commit()
            self._pending = 0

    def close(self) -> None:
        self.flush()
        self._conn.close()
        if self._path.exists():
            self._path.unlink()

    @property
    def step_count(self) -> int:
        return self._count


class FullReplayStore:
    """Chapter 33 bottleneck: re-read the whole table before every step."""

    mode = "full_replay"

    def __init__(self) -> None:
        handle = tempfile.NamedTemporaryFile(prefix="car033_replay_", suffix=".db", delete=False)
        handle.close()
        self._path = Path(handle.name)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute(
            "CREATE TABLE steps ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "payload TEXT NOT NULL, "
            "digest TEXT NOT NULL)"
        )
        self._conn.commit()
        self._count = 0
        self.last_replay_digest = hashlib.sha256(b"empty").hexdigest()

    def replay_before_step(self) -> None:
        rows = self._conn.execute("SELECT id, payload, digest FROM steps ORDER BY id").fetchall()
        hasher = hashlib.sha256()
        hasher.update(b"replay")
        for row_id, payload, digest in rows:
            hasher.update(str(row_id).encode("ascii"))
            hasher.update(b"|")
            hasher.update(str(payload).encode("utf-8"))
            hasher.update(b"|")
            hasher.update(str(digest).encode("ascii"))
            hasher.update(b"\n")
            # Force a second pass over the payload so the replay is not a
            # no-op fetch. This is still a re-read of stored step records.
            hasher.update(hashlib.sha256(str(payload).encode("utf-8")).digest())
        self.last_replay_digest = hasher.hexdigest()

    def append_step(self, payload: dict[str, Any]) -> None:
        text = _canonical_payload(payload)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._conn.execute(
            "INSERT INTO steps(payload, digest) VALUES (?, ?)",
            (text, digest),
        )
        self._conn.commit()
        self._count += 1

    def flush(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self.flush()
        self._conn.close()
        if self._path.exists():
            self._path.unlink()

    @property
    def step_count(self) -> int:
        return self._count


def open_store(mode: str) -> InMemoryStore | IncrementalStore | FullReplayStore:
    if mode == "in_memory":
        return InMemoryStore()
    if mode == "incremental":
        return IncrementalStore()
    if mode == "full_replay":
        return FullReplayStore()
    raise ValueError(f"unknown persistence mode: {mode}")
