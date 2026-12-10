"""Explicit offline knowledge evidence storage. Adrien D. Thomas / ProCityHub."""

import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def _digest(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("knowledge record numbers must be finite")
    return value


class KnowledgeLedger:
    """Preserve reports, including negative results, in first-recorded order."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _reader(self) -> sqlite3.Connection:
        uri = self.path.absolute().as_uri()
        return sqlite3.connect(f"{uri}?mode=ro", uri=True)

    def record(self, report: dict) -> str:
        if not isinstance(report, dict):
            raise TypeError("knowledge report must be a dictionary")
        # Keep the original encoding so historical digests and retries stay stable.
        payload = json.dumps(report, sort_keys=True, allow_nan=False)
        digest = _digest(payload)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS observations "
                "(digest TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            db.execute(
                "INSERT INTO observations (digest, payload) VALUES (?, ?) "
                "ON CONFLICT(digest) DO NOTHING",
                (digest, payload),
            )
            saved = db.execute(
                "SELECT payload FROM observations WHERE digest = ?", (digest,)
            ).fetchone()
            if saved != (payload,):
                raise ValueError("knowledge record integrity mismatch")
        return digest

    def recover(self) -> list[dict]:
        """Read one committed snapshot. Fail before returning partial evidence."""
        with closing(self._reader()) as db:
            result = []
            for digest, payload in db.execute(
                "SELECT digest, payload FROM observations ORDER BY rowid"
            ):
                if not isinstance(payload, str) or _digest(payload) != digest:
                    raise ValueError("knowledge record integrity mismatch")
                report = json.loads(
                    payload, parse_constant=_finite_float, parse_float=_finite_float
                )
                if not isinstance(report, dict):
                    raise ValueError("knowledge record must contain an object")
                result.append(report)
            return result

    def backup_to(self, destination: Path) -> None:
        """Publish a verified standalone SQLite snapshot to a new local path."""
        destination = Path(destination)
        with TemporaryDirectory(dir=destination.parent) as directory:
            snapshot = Path(directory) / "snapshot.sqlite"
            with closing(self._reader()) as source, closing(sqlite3.connect(snapshot)) as target:
                source.backup(target)
                target.execute("PRAGMA journal_mode=DELETE")
                if target.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("knowledge database integrity check failed")
            KnowledgeLedger(snapshot).recover()
            # Atomic publication in the same filesystem, including concurrent backups.
            os.link(snapshot, destination)
