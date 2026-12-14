"""Local glossary for Adrien D. Thomas's OAB. Caller supplies verification.

This is a lookup and annotation API. It never substitutes a recalled measurement.
Only use a trusted, dedicated state directory. IDs are local, not mathematical weights.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .article_xix_learning import freeze_math
from .article_xix_math import Measurement

_ROLES = {"observer": "O", "actor": "A", "bridge": "B"}
_NAMES = {name: role for role, symbol in _ROLES.items() for name in (role, symbol.casefold())}


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty text required")
    return value.strip()


class MeaningMemory:
    """Only the glossary and review journal can be appended through this interface."""

    def __init__(self, state_dir: Path):
        state_dir.mkdir(parents=True, exist_ok=True)
        self._path = state_dir / "meaning-memory.sqlite3"
        if self._path.is_symlink():
            raise ValueError("dedicated database required")
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS meanings(
                    id INTEGER PRIMARY KEY, token TEXT UNIQUE NOT NULL);
                CREATE TABLE IF NOT EXISTS journal(
                    revision INTEGER PRIMARY KEY, meaning INTEGER NOT NULL,
                    outcome TEXT NOT NULL, role TEXT, record TEXT NOT NULL,
                    FOREIGN KEY(meaning) REFERENCES meanings(id));
                CREATE TRIGGER IF NOT EXISTS keep_journal BEFORE UPDATE ON journal
                    BEGIN SELECT RAISE(ABORT,'append only'); END;
                CREATE TRIGGER IF NOT EXISTS retain_journal BEFORE DELETE ON journal
                    BEGIN SELECT RAISE(ABORT,'append only'); END;
            """)

    def history(self, number: int) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self._path)) as db:
            rows = db.execute(
                "SELECT revision,record FROM journal WHERE meaning=? ORDER BY revision",
                (number,),
            )
            return [dict(json.loads(raw), revision=rev) for rev, raw in rows]

    def recall(self, word: str) -> str | None:
        """An active label, never a value. A new conflicting claim suspends an alias."""
        token = _text(word).casefold()
        if token in _NAMES:
            return _NAMES[token]
        with closing(sqlite3.connect(self._path)) as db:
            row = db.execute(
                "SELECT role,outcome FROM journal JOIN meanings ON meaning=id "
                "WHERE token=? AND outcome IN ('LINKED','CONFLICT') "
                "ORDER BY revision DESC LIMIT 1",
                (token,),
            ).fetchone()
            return str(row[0]) if row and row[1] == "LINKED" else None

    def suspended(self, word: str) -> bool:
        """A conflict stays suspended until independent resolution is available."""
        with closing(sqlite3.connect(self._path)) as db:
            row = db.execute(
                "SELECT 1 FROM journal JOIN meanings ON meaning=id "
                "WHERE token=? AND outcome='CONFLICT' LIMIT 1",
                (_text(word).casefold(),),
            ).fetchone()
            return row is not None

    def propose(self, word: str, *, witness: dict[str, Any] | None, source: str) -> dict[str, Any]:
        """Record a memory suggestion without giving it authority to verify itself."""
        return self.annotate(
            word,
            role=self.recall(word),
            witness=witness,
            verification="AMBIGUOUS",
            source=source,
        )

    def annotate(
        self,
        word: str,
        *,
        role: str | None,
        witness: dict[str, Any] | None,
        verification: str,
        source: str,
    ) -> dict[str, Any]:
        """role must come from a structured field, never from a matching value."""
        source = _text(source)
        if verification not in ("FAILED", "AMBIGUOUS", "VERIFIED"):
            raise ValueError("explicit verification status required")
        computed = None
        definitions: dict[str, str] = {}
        if witness is not None:
            try:
                raw = witness["measurements"]
                measured = {k: Measurement(**v) for k, v in raw.items()}
                replay = freeze_math(witness["previous"], measured)
                if json.dumps(replay, sort_keys=True) == json.dumps(witness, sort_keys=True):
                    definitions = {k: v.definition.strip().casefold() for k, v in measured.items()}
                    computed = replay["coherence"]
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                pass
        token = _text(word).casefold()
        matching = [key for key, label in definitions.items() if label == token]
        if role is None and verification == "AMBIGUOUS" and len(matching) == 1:
            role = matching[0]
        accepted = verification == "VERIFIED" and computed is not None and role in _ROLES
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO meanings(token) VALUES (?)", (token,))
            number = db.execute("SELECT id FROM meanings WHERE token=?", (token,)).fetchone()[0]
            prior = db.execute(
                "SELECT role,outcome FROM journal WHERE meaning=? "
                "AND outcome IN ('LINKED','CONFLICT') ORDER BY revision DESC LIMIT 1",
                (number,),
            ).fetchone()
            outcome = "UNVERIFIED"
            if accepted:
                if token in _NAMES:
                    outcome = "CANONICAL" if _NAMES[token] == role else "PROTECTED"
                elif matching != [role]:
                    outcome = "UNVERIFIED"
                elif prior and (prior[1] == "CONFLICT" or prior[0] != role):
                    outcome = "CONFLICT"
                else:
                    outcome = "LINKED"
            record = {
                "number": number,
                "word": word,
                "proposed_role": role,
                "source": source,
                "verification": verification,
                "outcome": outcome,
                "coherence": computed,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "witness": witness,
            }
            cursor = db.execute(
                "INSERT INTO journal(meaning,outcome,role,record) VALUES (?,?,?,?)",
                (number, outcome, role, json.dumps(record, allow_nan=False)),
            )
            return dict(record, revision=cursor.lastrowid)
