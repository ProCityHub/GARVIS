
# Architect: Adrien D. Thomas
# GARVIS / Genesis X / ProCityHub

import json
import re
import sqlite3
import sys
import time
from contextlib import closing
from fractions import Fraction

from genesis_cognitive_runtime_121 import sha
from genesis_context_096 import NUMBER as CONTEXT_NUMBER, RULES as CONTEXT_RULES
from genesis_conversation_095 import predict
from genesis_mathematical_runtime_136 import DATABASE, PersistentCognition

NUMBER = r"([0-9]+(?:\.[0-9]+)?)"

RULES = [
    ("period", "hz",
     rf"(?:calculate )?period(?: of)? {NUMBER} hz"),

    ("wavelength", "hz",
     rf"(?:vacuum )?wavelength(?: of)? {NUMBER} hz"),

    ("cube", "m",
     rf"(?:calculate )?(?:a )?cube(?: with side)? {NUMBER} m"),

    ("photon", "hz",
     rf"photon energy(?: at)? {NUMBER} hz"),

    ("reflection", "m",
     rf"reflection delay(?: at)? {NUMBER} m")
]

UNITS = {
    operation: unit
    for operation, unit, pattern in RULES
}

class UnifiedMathematicalGARVIS:

    def __init__(self):

        self.runtime = PersistentCognition()
        self.brain = self.runtime.brain

    def previous(self):

        self.runtime.inspect()

        with closing(sqlite3.connect(
            DATABASE.as_uri() + "?mode=ro",
            uri=True
        )) as db:

            rows = db.execute("""
                SELECT r.payload,r.sha256,
                       p.payload,p.sha256,
                       a.native_cycle_id
                FROM accepted a
                JOIN results r ON r.id=a.id
                JOIN predictions p ON p.id=a.id
                ORDER BY r.rowid DESC
            """)

            for raw, checksum, plan, phash, cycle in rows:

                if sha(raw) != checksum or sha(plan) != phash:
                    raise RuntimeError("Evidence integrity failure")

                record = json.loads(raw)
                operation = record["organ"]

                if operation not in UNITS:
                    continue

                if record["status"] != "VERIFIED":
                    raise RuntimeError("Invalid accepted result")

                events = record["events"]

                if events[:2] != json.loads(plan):
                    raise RuntimeError("Frozen prediction mismatch")

                if record["native_receipt"]["cycle_id"] != cycle:
                    raise RuntimeError("Receipt mismatch")

                value = events[0]["payload"]["input"]
                answer = events[3]["payload"]["value"]

                if operation == "period" and isinstance(answer, str):

                    answer = {"period_s": answer}

                if answer != predict(operation, value):
                    raise RuntimeError("Mathematical evidence mismatch")

                return {
                    "source_id": record["id"],
                    "operation": operation,
                    "input": value,
                    "unit": UNITS[operation],
                    "answer": answer,
                    "new_learning": False,
                    "scope": "shared_local_workspace"
                }

        return None

    def calculate(self, operation, value):

        if len(value) > 64:
            return {
                "status": "CLARIFY",
                "reason": "Input exceeds numerical limit"
            }

        try:
            valid = Fraction(value) > 0
        except (ValueError, ZeroDivisionError):
            valid = False
        if not valid:
            return {
                "status": "CLARIFY",
                "reason": "Positive input required"
            }

        record = self.runtime.beat(operation, value)

        return {
            "status": record["status"],
            "operation": operation,
            "input": value,
            "answer": record["events"][3]["payload"]["value"],
            "evidence_id": record["id"],
            "native_receipt": record["native_receipt"],
            "latency_ms": record["total_latency_ms"],
            "empirical_verified": False
        }

    def respond(self, message):

        query = " ".join(
            message.lower().strip().split()
        ).rstrip("?")

        if query == "status":

            return {
                "creator": "Adrien D. Thomas",
                "architecture": "Genesis X",
                "runtime": self.runtime.inspect(),
                "mathematical_organs": list(UNITS),
                "empirical_verified": False
            }

        if query == "help":

            return {
                "commands": [
                    "period of 440 Hz",
                    "wavelength of 299792458 Hz",
                    "cube with side 2 m",
                    "photon energy at 1 Hz",
                    "reflection delay at 299792458 m",
                    "now 3 m",
                    "repeat",
                    "verify constitution",
                    "explain governance",
                    "status",
                    "exit"
                ]
            }

        if query == "repeat":

            return {
                "status": "CONTEXT_RECALL",
                "context": self.previous()
            }

        if query == "verify constitution":

            return self.runtime.beat("constitution")

        match = re.fullmatch(
            rf"now {CONTEXT_NUMBER} (hz|m)", query
        )

        if match:

            prior = self.previous()

            if prior is None or prior["unit"] != match.group(2):

                return {
                    "status": "CLARIFY",
                    "reason": "Missing or incompatible context"
                }

            return self.calculate(
                prior["operation"], match.group(1)
            )

        for operation, _unit, pattern in (*RULES, *CONTEXT_RULES):

            match = re.fullmatch(pattern, query)

            if match:

                return self.calculate(
                    operation, match.group(1)
                )

        return self.brain.respond(message)

def main():

    brain = UnifiedMathematicalGARVIS()

    print("=== GARVIS GENESIS X 137 ===")
    print("CREATOR: Adrien D. Thomas")
    print("MATHEMATICAL ORGANS: 5")
    print("SHARED CONTEXT: ACTIVE")
    print("CONSTITUTION: ALPHA AND OMEGA")
    print("Type help for available commands.")

    while True:

        try:
            message = input("ADRIEN > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if message.lower() == "exit":
            break

        if not message:
            continue

        started = time.monotonic_ns()

        try:

            print("GARVIS >")
            print(json.dumps(
                brain.respond(message),
                indent=2,
                ensure_ascii=False,
                default=str
            ))

            print("RESPONSE_LATENCY_MS:",
                  (time.monotonic_ns()-started)/1e6)

        except Exception as error:

            print("OPERATION_STOPPED:", str(error))
            break

    print("=== SESSION CLOSED ===")

if __name__ == "__main__":

    if "--test" in sys.argv:

        brain = UnifiedMathematicalGARVIS()
        before = brain.runtime.inspect()

        result = brain.respond("cube with side 2 m")

        if not (result["status"] == "VERIFIED"):
            raise RuntimeError("Invariant failed: result['status'] == 'VERIFIED'")
        if not (result["answer"] == {
            "volume_m3": "8",
            "surface_m2": "24"
        }):
            raise RuntimeError(
                "Invariant failed: result['answer'] == "
                "{'volume_m3': '8', 'surface_m2': '24'}"
            )

        result = brain.respond("now 3 m")

        if not (result["status"] == "VERIFIED"):
            raise RuntimeError("Invariant failed: result['status'] == 'VERIFIED'")
        if not (result["answer"] == {
            "volume_m3": "27",
            "surface_m2": "54"
        }):
            raise RuntimeError(
                "Invariant failed: result['answer'] == "
                "{'volume_m3': '27', 'surface_m2': '54'}"
            )

        reopened = UnifiedMathematicalGARVIS()
        prior = reopened.previous()

        if not (prior["operation"] == "cube"):
            raise RuntimeError("Invariant failed: prior['operation'] == 'cube'")
        if not (prior["answer"]["volume_m3"] == "27"):
            raise RuntimeError("Invariant failed: prior['answer']['volume_m3'] == '27'")

        if not (reopened.respond(
            "now 440 Hz"
        )["status"] == "CLARIFY"):
            raise RuntimeError(
                "Invariant failed: reopened.respond('now 440 "
                "Hz')['status'] == 'CLARIFY'"
            )

        after = reopened.runtime.inspect()

        for table in (
            "predictions", "results", "accepted"
        ):

            if not (after["counts"][table] == (
                before["counts"][table] + 2
            )):
                raise RuntimeError(
                    "Invariant failed: after['counts'][table] == "
                    "before['counts'][table] + 2"
                )

        if not (not after["pending"]):
            raise RuntimeError("Invariant failed: not after['pending']")

        print("CUBE_REASONING: PASS")
        print("CONTEXTUAL_TRANSFORMATION: PASS")
        print("INCOMPATIBLE_UNITS_REJECTED: PASS")
        print("PERSISTENT_REOPEN: PASS")
        print("COUNTS:", json.dumps(after["counts"]))
        print("=== OMEGA 137: PASS ===")

    else:
        main()
