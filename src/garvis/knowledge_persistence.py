"""Explicit offline knowledge evidence storage. Adrien D. Thomas / ProCityHub."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite knowledge value: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate knowledge object key")
        result[key] = value
    return result


class KnowledgeLedger:
    """Preserve reports, including negative results; never grant authority.

    Digests detect inconsistent payloads, not authentic authorship or truth.
    SQLite transactions serialize writes; duplicate payloads remain idempotent.
    """

    def __init__(self, path: Path):
        self.path = Path(path)

    def record(self, report: dict) -> str:
        if not isinstance(report, dict):
            raise ValueError("knowledge report must be an object")
        payload = json.dumps(report, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS observations (digest TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            db.execute('INSERT OR IGNORE INTO observations VALUES (?, ?)', (digest, payload))
            saved = db.execute('SELECT payload FROM observations WHERE digest=?', (digest,)).fetchone()
            if saved != (payload,):
                raise ValueError('knowledge record integrity mismatch')
        return digest

    def recover(self) -> list[dict]:
        # Recovery must not create an empty database when the evidence is absent.
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        uri = self.path.resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True)) as db:
            rows = db.execute('SELECT digest, payload FROM observations ORDER BY rowid').fetchall()
        result = []
        for digest, payload in rows:
            if not isinstance(payload, str) or hashlib.sha256(payload.encode()).hexdigest() != digest:
                raise ValueError('knowledge record integrity mismatch')
            report = json.loads(payload, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
            if not isinstance(report, dict):
                raise ValueError('knowledge report must be an object')
            # Reject finite-looking literals such as 1e999 that overflow on decode.
            json.dumps(report, allow_nan=False)
            result.append(report)
        return result
