
# Creator: Adrien D. Thomas
# ProCityHub / GARVIS / Genesis X
# DIRECTIVE 096

import re
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from contextlib import closing

from genesis_conversation_095 import (
    ConversationBridge, digest, predict
)

NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:/[0-9]+)?)"

RULES = (
    ("period", "hz", rf"(?:what is the )?period(?: of)? {NUMBER} hz"),
    ("wavelength", "hz", rf"(?:vacuum )?wavelength(?: of)? {NUMBER} hz"),
    ("cube", "m", rf"(?:calculate a )?cube(?: with side)? {NUMBER} m"),
    ("photon", "hz", rf"photon(?: energy)?(?: at)? {NUMBER} hz"),
    ("reflection", "m", rf"reflection(?: delay)?(?: at)? {NUMBER} m"),
)

UNITS = {op: unit for op, unit, _ in RULES}

class PersistentConversation:

    def __init__(self, directory):
        self.bridge = ConversationBridge(directory)
        self.database = self.bridge.database

        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS conversation_context(
                        session TEXT PRIMARY KEY,
                        accepted_id TEXT NOT NULL
                    )
                """)

    def previous(self, session):
        with closing(sqlite3.connect(self.database)) as db:
            row = db.execute("""
                SELECT a.payload, a.sha256
                FROM conversation_context c
                JOIN accepted a ON a.id=c.accepted_id
                WHERE c.session=?
            """, (session,)).fetchone()

        if row is None:
            return None

        result = json.loads(row[0])

        if digest(result) != row[1]:
            raise RuntimeError("Context integrity failure")

        if result["status"] != "VERIFIED":
            raise RuntimeError("Unverified context")

        return result

    def ask(self, message, session="default", *,
            test_contradiction=False):

        start = time.monotonic_ns()
        text = message.strip().lower().rstrip("?")
        previous = self.previous(session)

        if text == "repeat":
            if previous is None:
                return {"status": "CLARIFY"}

            return {
                "status": "RECALLED",
                "answer": previous["answer"],
                "source_id": previous["id"],
                "new_learning": False
            }

        operation = None
        value = None

        for op, unit, pattern in RULES:
            match = re.fullmatch(pattern, text)

            if match:
                operation = op
                value = match.group(1)
                break

        if operation is None:
            match = re.fullmatch(
                rf"now {NUMBER} (hz|m)", text
            )

            if match and previous is not None:
                raw = previous["events"][0]["payload"]
                operation = raw["operation"]
                value = match.group(1)

                if UNITS[operation] != match.group(2):
                    return {
                        "status": "CLARIFY",
                        "reason": "Incompatible units"
                    }

        if operation is None:
            return {
                "status": "CLARIFY",
                "reason": "Operation or units unresolved"
            }

        try:
            predict(operation, value)
        except (ValueError, ZeroDivisionError):
            return {
                "status": "CLARIFY",
                "reason": "Invalid mathematical input"
            }

        result = self.bridge.ask(
            f"{operation} {value}",
            test_contradiction=test_contradiction
        )

        if result["status"] == "VERIFIED":
            with closing(sqlite3.connect(self.database)) as db:
                with db:
                    db.execute("""
                        INSERT INTO conversation_context
                        VALUES(?,?)
                        ON CONFLICT(session) DO UPDATE SET
                        accepted_id=excluded.accepted_id
                    """, (session, result["id"]))

        return {
            **result,
            "conversation_latency_ms":
                (time.monotonic_ns()-start)/1e6
        }

if __name__ == "__main__":

    directory = Path(tempfile.mkdtemp(
        prefix="GARVIS-context-096-"
    ))

    brain = PersistentConversation(directory)

    print("=== GARVIS CONTEXT 096 ===")

    cases = [
        ("What is the period of 440 Hz?",
         {"period_s": "1/440"}),

        ("Now 880 Hz",
         {"period_s": "1/880"}),

        ("Calculate a cube with side 2 m",
         {"volume_m3": "8", "surface_m2": "24"}),

        ("Now 3 m",
         {"volume_m3": "27", "surface_m2": "54"})
    ]

    for question, expected in cases:
        result = brain.ask(question)

        assert result["status"] == "VERIFIED"
        assert result["answer"] == expected

        print("PASS:", question, result["answer"])
        print("LATENCY_MS:",
              result["conversation_latency_ms"])

    before = brain.previous("default")

    rejected = brain.ask(
        "Now 4 m",
        test_contradiction=True
    )

    assert rejected["status"] == "FAILED"
    assert brain.previous("default") == before

    print("PASS: failed learning preserves context")

    brain = PersistentConversation(directory)

    recalled = brain.ask("repeat")

    assert recalled["status"] == "RECALLED"
    assert recalled["answer"] == before["answer"]

    print("PASS: persistent conversational recall")

    assert brain.ask("Now 440 Hz")["status"] == "CLARIFY"

    print("PASS: incompatible units rejected")

    assert brain.ask(
        "repeat", session="independent"
    )["status"] == "CLARIFY"

    print("PASS: session isolation")

    assert brain.ask(
        "cube 0 m"
    )["status"] == "CLARIFY"

    print("PASS: invalid input rejected")

    with closing(sqlite3.connect(brain.database)) as db:
        counts = {
            table: db.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            for table in (
                "predictions", "results",
                "accepted", "conversation_context"
            )
        }

        assert counts == {
            "predictions": 5,
            "results": 5,
            "accepted": 4,
            "conversation_context": 1
        }, counts

        assert db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"

    print("COUNTS:", counts)
    print("WORKSPACE:", directory)
    print("EMPIRICAL_VERIFICATION: False")
    print("=== OMEGA 096: PASS ===")
