"""Explicit offline knowledge evidence storage. Adrien D. Thomas / ProCityHub."""
import hashlib
import json
import sqlite3
from pathlib import Path


class KnowledgeLedger:
    """Preserve reports, including negative results; never grant authority."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def record(self, report: dict) -> str:
        payload = json.dumps(report, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS observations (digest TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            db.execute('INSERT OR IGNORE INTO observations VALUES (?, ?)', (digest, payload))
            saved = db.execute('SELECT payload FROM observations WHERE digest=?', (digest,)).fetchone()
            if saved != (payload,):
                raise ValueError('knowledge record integrity mismatch')
        return digest

    def recover(self) -> list[dict]:
        if not self.path.exists():
            return []
        with sqlite3.connect(self.path) as db:
            rows = db.execute('SELECT digest, payload FROM observations ORDER BY rowid').fetchall()
        result = []
        for digest, payload in rows:
            if hashlib.sha256(payload.encode()).hexdigest() != digest:
                raise ValueError('knowledge record integrity mismatch')
            result.append(json.loads(payload))
        return result
