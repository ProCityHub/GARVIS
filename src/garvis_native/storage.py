"""Native session storage — stdlib sqlite3 replacement.

Replaces SQLAlchemy/asyncpg/aiosqlite for session storage.
Sole ownership: Adrien D. Thomas / ProCityHub. Fresh code, stdlib only.
Encryption note: stdlib has no authenticated cipher; do NOT fake one.
Encrypted-at-rest stays an optional cryptography extra until a reviewed
native design exists — see DEPENDENCY_REMOVAL.md.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any


class SqliteSessionStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS sessions("
                "id TEXT PRIMARY KEY, data TEXT NOT NULL, "
                "updated REAL NOT NULL)"
            )
            self._db.commit()

    def put(self, session_id: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO sessions VALUES(?, ?, ?)",
                (session_id, json.dumps(data), time.time()),
            )
            self._db.commit()

    def get(self, session_id: str) -> Any:
        with self._lock:
            row = self._db.execute(
                "SELECT data FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def delete(self, session_id: str) -> bool:
        with self._lock:
            cursor = self._db.execute(
                "DELETE FROM sessions WHERE id = ?", (session_id,)
            )
            self._db.commit()
            return cursor.rowcount > 0

    def ids(self) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM sessions ORDER BY updated"
            )
            return [row[0] for row in rows]
