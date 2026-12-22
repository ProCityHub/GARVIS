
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

        if not (self.database.is_file()):
            raise RuntimeError("Invariant failed: self.database.is_file()")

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

                if not (hashlib.sha256(
                    result.encode()
                ).hexdigest() == rhash):
                    raise RuntimeError(
                        'Invariant failed: '
                        'hashlib.sha256(result.encode()).hexdigest() == '
                        'rhash'
                    )

                if not (hashlib.sha256(
                    plan.encode()
                ).hexdigest() == phash):
                    raise RuntimeError(
                        'Invariant failed: '
                        'hashlib.sha256(plan.encode()).hexdigest() == phash'
                    )

                record = json.loads(result)

                if not (record["status"] == "VERIFIED"):
                    raise RuntimeError("Invariant failed: record['status'] == 'VERIFIED'")

                if not (record["native_receipt"][
                    "cycle_id"
                ] == cycle):
                    raise RuntimeError(
                        'Invariant failed: '
                        "record['native_receipt']['cycle_id'] == cycle"
                    )

                if record["events"][:2] != json.loads(plan):
                    raise RuntimeError("Frozen prediction mismatch")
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

            if not (integrity == "ok"):
                raise RuntimeError("Invariant failed: integrity == 'ok'")

            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise RuntimeError("Broken cognition reference")
            # Validate the original bootstrap even for legacy databases.
            bootstrap = db.execute("""
                SELECT r.id,r.payload,r.sha256,p.payload,p.sha256,a.native_cycle_id
                FROM results r JOIN predictions p ON p.id=r.id
                LEFT JOIN accepted a ON a.id=r.id ORDER BY r.rowid LIMIT 4
            """).fetchall()
            required = ("mathematics", "research", "governance", "contradiction_test")
            if len(bootstrap) != len(required):
                raise RuntimeError("Incomplete bootstrap")
            for organ, row in zip(required, bootstrap):
                ident, raw, digest, plan, frozen, cycle = row
                record = json.loads(raw)
                ok = organ != "contradiction_test"
                if (hashlib.sha256(raw.encode()).hexdigest() != digest
                        or hashlib.sha256(plan.encode()).hexdigest() != frozen
                        or record["id"] != ident or record["organ"] != organ
                        or record["events"][:2] != json.loads(plan)
                        or record["events"][0]["payload"]["organ"] != organ
                        or record["status"] != ("VERIFIED" if ok else "FAILED")
                        or (cycle is not None) != ok):
                    raise RuntimeError("Invalid bootstrap evidence")

            counts = {}

            for table in (
                "predictions", "results", "accepted"
            ):

                counts[table] = db.execute(
                    "SELECT COUNT(*) FROM "+table
                ).fetchone()[0]

        if not (len(self.evidence()) == counts["accepted"]):
            raise RuntimeError("Invariant failed: len(self.evidence()) == counts['accepted']")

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

        if not (brain.status()[
            "cognitive_integrity"
        ] == "ok"):
            raise RuntimeError("Invariant failed: brain.status()['cognitive_integrity'] == 'ok'")

        if not (len(brain.evidence()) == 3):
            raise RuntimeError("Invariant failed: len(brain.evidence()) == 3")

        if not (brain.respond(
            "who created you?"
        )["creator"] == "Adrien D. Thomas"):
            raise RuntimeError(
                "Invariant failed: brain.respond('who created "
                "you?')['creator'] == 'Adrien D. Thomas'"
            )

        if not (brain.respond(
            "explain sovereignty"
        )["status"] == "GOVERNANCE_RETRIEVAL"):
            raise RuntimeError(
                "Invariant failed: brain.respond('explain "
                "sovereignty')['status'] == 'GOVERNANCE_RETRIEVAL'"
            )

        if not (brain.respond(
            "show evidence"
        )["status"] == "EVIDENCE_RETRIEVAL"):
            raise RuntimeError(
                "Invariant failed: brain.respond('show "
                "evidence')['status'] == 'EVIDENCE_RETRIEVAL'"
            )

        print("INTERFACE_TESTS: 5/5")
        print("=== OMEGA 122: PASS ===")

    else:
        main()
