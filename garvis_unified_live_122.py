
# Creator: Adrien D. Thomas
# ProCityHub / Genesis X / GARVIS
# DIRECTIVE 122

import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from genesis_reasoning_108 import FoundationalReasoning  # noqa: E402
from genesis_shared_runtime_120 import governance  # noqa: E402


class UnifiedGARVIS:

    def __init__(self):

        self.policy = governance()
        self.brain = FoundationalReasoning()

        self.database = (
            ROOT / "cognitive_runtime_121"
            / "cognition.sqlite3"
        )

        assert self.database.is_file()

        self.status()

    def evidence(self):

        records = []

        with closing(sqlite3.connect(
            self.database.as_uri()+"?mode=ro",
            uri=True
        )) as db:

            rows = db.execute("""
                SELECT
                    r.payload,
                    r.sha256,
                    p.payload,
                    p.sha256,
                    a.native_cycle_id
                FROM accepted a
                JOIN results r ON r.id=a.id
                JOIN predictions p ON p.id=a.id
                ORDER BY r.rowid
            """).fetchall()

            for result, rhash, plan, phash, cycle in rows:

                assert hashlib.sha256(
                    result.encode()
                ).hexdigest() == rhash

                assert hashlib.sha256(
                    plan.encode()
                ).hexdigest() == phash

                record = json.loads(result)

                assert record["status"] == "VERIFIED"

                assert record["native_receipt"][
                    "cycle_id"
                ] == cycle

                records.append(record)

        return records

    def status(self):

        with closing(sqlite3.connect(
            self.database.as_uri()+"?mode=ro",
            uri=True
        )) as db:

            integrity = db.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            assert integrity == "ok"

            counts = {}

            for table in (
                "predictions", "results", "accepted"
            ):

                counts[table] = db.execute(
                    "SELECT COUNT(*) FROM "+table
                ).fetchone()[0]

        assert len(self.evidence()) == counts["accepted"]

        return {
            "system": "GARVIS / Genesis X",
            "creator": self.policy["creator"],
            "cognitive_integrity": integrity,
            "cognitive_records": counts,
            "existing_brain": self.brain.status(),
            "governance_integrity": "PASS",
            "shared_live_learning": False,
            "empirical_verified": False
        }

    def respond(self, message):

        query = message.strip().lower()

        if query == "status":
            return self.status()

        if query in (
            "explain sovereignty",
            "sovereignty",
            "ownership"
        ):
            return {
                "status": "GOVERNANCE_RETRIEVAL",
                "specification": self.policy,
                "new_learning": False
            }

        if query in (
            "show evidence",
            "recall evidence",
            "what have you learned?"
        ):
            return {
                "status": "EVIDENCE_RETRIEVAL",
                "records": self.evidence(),
                "new_learning": False
            }

        if query == "who created you?":
            return {
                "creator": self.policy["creator"],
                "project": "ProCityHub / Genesis X"
            }

        return self.brain.respond(message)

def main():

    brain = UnifiedGARVIS()

    print("=== GARVIS GENESIS X 122 ===")
    print("CREATOR: Adrien D. Thomas")
    print("MATHEMATICS: CONNECTED")
    print("RESEARCH: CONNECTED")
    print("COGNITIVE EVIDENCE: CONNECTED")
    print("SOVEREIGNTY SPECIFICATION: CONNECTED")
    print("SHARED LIVE LEARNING: PENDING")
    print("Type status, show evidence,")
    print("explain sovereignty, research TOPIC, or exit.")

    while True:

        try:
            message = input("ADRIEN > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n=== GARVIS SESSION CLOSED ===")
            break

        if message.lower() == "exit":
            print("GARVIS > Persistent records retained.")
            print("=== GARVIS SESSION CLOSED ===")
            break

        if not message:
            continue

        started = time.monotonic_ns()

        try:

            result = brain.respond(message)

            print("GARVIS >")
            print(json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
                default=str
            ))

            print("Response latency:",
                  (time.monotonic_ns()-started)/1e6,
                  "ms")

        except Exception as error:

            print("GARVIS > Operation stopped:",
                  type(error).__name__, str(error))

            break

if __name__ == "__main__":

    if "--test" in sys.argv:

        brain = UnifiedGARVIS()

        assert brain.status()[
            "cognitive_integrity"
        ] == "ok"

        assert len(brain.evidence()) == 3

        assert brain.respond(
            "who created you?"
        )["creator"] == "Adrien D. Thomas"

        assert brain.respond(
            "explain sovereignty"
        )["status"] == "GOVERNANCE_RETRIEVAL"

        assert brain.respond(
            "show evidence"
        )["status"] == "EVIDENCE_RETRIEVAL"

        print("INTERFACE_TESTS: 5/5")
        print("=== OMEGA 122: PASS ===")

    else:
        main()
