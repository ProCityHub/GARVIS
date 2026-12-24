"""Native SQLite conversation session for GARVIS.

ProCityHub / Adrien D. Thomas. Standard library only, zero vendor
imports. Replaces the derived kernel's SQLiteSession: full history
persists in SQLite, items are plain JSON dicts ({"role", "content"}),
and BoundedSession can wrap this exactly as it wrapped the old one.

Async surface mirrors what the old session exposed to GARVIS:
get_items(limit=None), add_items(items), pop_item(), clear_session().
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

__all__ = ["NativeSQLiteSession"]


class NativeSQLiteSession:
    """Append-only per-session history stored in a SQLite file."""

    def __init__(
        self,
        session_id: str,
        db_path: str | Path = ":memory:",
    ) -> None:
        clean = str(session_id).strip()
        if not clean:
            raise ValueError("session_id must not be empty")
        self.session_id = clean
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS garvis_session_items ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " session_id TEXT NOT NULL,"
            " item_json TEXT NOT NULL)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS garvis_session_items_session"
            " ON garvis_session_items(session_id, id)"
        )
        self._conn.commit()

    # -- sync core (also used by tests / local tools) -------------------
    def _get_items_sync(self, limit: int | None = None) -> list[Any]:
        if limit is not None and limit <= 0:
            return []
        if limit is None:
            rows = self._conn.execute(
                "SELECT item_json FROM garvis_session_items WHERE session_id = ? ORDER BY id ASC",
                (self.session_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT item_json FROM garvis_session_items"
                " WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (self.session_id, int(limit)),
            ).fetchall()
            rows.reverse()
        items: list[Any] = []
        for (raw,) in rows:
            try:
                items.append(json.loads(raw))
            except (TypeError, ValueError):
                items.append({"role": "user", "content": str(raw)})
        return items

    def _add_items_sync(self, items: list[Any]) -> None:
        self._conn.executemany(
            "INSERT INTO garvis_session_items(session_id, item_json) VALUES (?, ?)",
            [(self.session_id, json.dumps(item, default=str)) for item in items],
        )
        self._conn.commit()

    def _pop_item_sync(self) -> Any | None:
        row = self._conn.execute(
            "SELECT id, item_json FROM garvis_session_items"
            " WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (self.session_id,),
        ).fetchone()
        if row is None:
            return None
        self._conn.execute("DELETE FROM garvis_session_items WHERE id = ?", (row[0],))
        self._conn.commit()
        try:
            return json.loads(row[1])
        except (TypeError, ValueError):
            return {"role": "user", "content": str(row[1])}

    def _clear_sync(self) -> None:
        self._conn.execute(
            "DELETE FROM garvis_session_items WHERE session_id = ?",
            (self.session_id,),
        )
        self._conn.commit()

    # -- async surface ---------------------------------------------------
    async def get_items(self, limit: int | None = None) -> list[Any]:
        return await asyncio.to_thread(self._get_items_sync, limit)

    async def add_items(self, items: list[Any]) -> None:
        await asyncio.to_thread(self._add_items_sync, list(items))

    async def pop_item(self) -> Any | None:
        return await asyncio.to_thread(self._pop_item_sync)

    async def clear_session(self) -> None:
        await asyncio.to_thread(self._clear_sync)

    def close(self) -> None:
        self._conn.close()
