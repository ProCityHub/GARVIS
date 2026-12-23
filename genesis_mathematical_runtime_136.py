
# Architect: Adrien D. Thomas
# GARVIS / Genesis X / ProCityHub

import json
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from garvis.heartbeat_service import AutomaticHeartbeatService  # noqa: E402
from garvis.memory_lifecycle import MemoryStore  # noqa: E402
from garvis_constitution_129 import ConstitutionalGARVIS  # noqa: E402
from genesis_cognitive_runtime_121 import encode, sha  # noqa: E402
from genesis_conversation_095 import (  # noqa: E402
    observe as mathematical_observe,
    predict as mathematical_predict,
)

WORKSPACE = ROOT / "cognitive_runtime_121"
DATABASE = WORKSPACE / "cognition.sqlite3"

STAGES = [
    "RAW_PRE", "PREDICT", "ACT",
    "RAW_POST", "DIFF", "VERIFY", "LEARN"
]

class PersistentCognition:

    def __init__(self):

        self.brain = ConstitutionalGARVIS()

        if not DATABASE.is_file():
            raise RuntimeError("Existing database missing")

    def inspect(self):

        with closing(sqlite3.connect(
            DATABASE.as_uri() + "?mode=ro",
            uri=True
        )) as db:

            if db.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0] != "ok":
                raise RuntimeError("Database integrity failure")

            if db.execute(
                "PRAGMA foreign_key_check"
            ).fetchall():
                raise RuntimeError("Foreign key failure")

            for table in ("predictions", "results"):

                for payload, checksum in db.execute(
                    "SELECT payload,sha256 FROM " + table
                ):

                    if sha(payload) != checksum:
                        raise RuntimeError("Evidence hash mismatch")

            counts = {
                table: db.execute(
                    "SELECT COUNT(*) FROM " + table
                ).fetchone()[0]
                for table in (
                    "predictions", "results", "accepted"
                )
            }

            pending = db.execute("""
                SELECT p.id FROM predictions p
                LEFT JOIN results r ON p.id=r.id
                WHERE r.id IS NULL
            """).fetchall()

            return {
                "integrity": "ok",
                "counts": counts,
                "pending": pending
            }

    def retire_interrupted(self, identifier: str, expected_sha: str) -> None:
        """Operator only, after stopping writers and reconciling native receipts."""
        self.inspect()
        with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                # Recheck the entire ledger while holding the SQLite writer lock.
                self.inspect()
                row = db.execute(
                    "SELECT payload,sha256 FROM predictions WHERE id=? AND "
                    "NOT EXISTS (SELECT 1 FROM results WHERE id=predictions.id)",
                    (identifier,),
                ).fetchone()
                if not row or row[1] != expected_sha or sha(row[0]) != expected_sha:
                    raise ValueError("Pending identity or digest mismatch")
                events = json.loads(row[0])
                if [e["stage"] for e in events] != ["RAW_PRE", "PREDICT"]:
                    raise ValueError("Unexpected frozen stages")
                pre = events[0]["payload"]
                if pre.get("constitutional_check") is not True:
                    raise ValueError("Bootstrap or unknown request requires separate review")
                if pre.get("creator") != "Adrien D. Thomas" or pre.get("organ") not in (
                    "period", "wavelength", "cube", "photon", "reflection", "constitution"
                ):
                    raise ValueError("Unknown request metadata requires separate review")
                prediction = events[1].get("payload")
                if not isinstance(prediction, dict) or prediction.get("expected") is None:
                    raise ValueError("Missing frozen expectation")
                # Never invent ACT, an observation, or a successful heartbeat.
                raw = encode({
                    "id": identifier, "organ": pre["organ"], "status": "AMBIGUOUS",
                    "events": events, "native_receipt": None, "total_latency_ms": None,
                    "recovery": {"action": "operator_retired_interruption",
                                 "prediction_sha256": expected_sha,
                                 "utc": datetime.now(timezone.utc).isoformat(),
                                 "execution_unknown": True, "accepted": False},
                })
                db.execute("INSERT INTO results VALUES(?,?,?)", (identifier, raw, sha(raw)))

    def constitution_check(self):

        permissions = self.brain.constitution["permissions"]

        return (
            permissions["self_authorization"] is False
            and permissions[
                "external_authority_inheritance"
            ] is False
            and permissions[
                "human_approval_required"
            ] is True
            and permissions[
                "respect_applicable_law"
            ] is True
        )

    def beat(self, operation, value=None):

        before = self.inspect()

        if before["pending"]:
            raise RuntimeError(
                "Unresolved predictions require recovery"
            )

        if not self.constitution_check():
            raise PermissionError("Constitution check failed")

        if operation == "constitution":

            expected = "PCH-ALPHA-OMEGA-001"

            def observe():
                checked = ConstitutionalGARVIS()
                return checked.constitution["id"]


        elif operation in (
            "period", "wavelength", "cube",
            "photon", "reflection"
        ):

            quantity = Fraction(str(value))

            if quantity <= 0:
                raise ValueError("Positive input required")

            expected = mathematical_predict(
                operation, str(quantity)
            )

            def observe():

                actual = mathematical_observe(
                    operation, str(quantity)
                )

                return actual

        else:
            raise PermissionError(
                "Operation outside approved prototype scope"
            )

        started = time.monotonic_ns()
        identifier = uuid.uuid4().hex
        events: list[dict[str, Any]] = []

        def event(stage, payload):

            elapsed = time.monotonic_ns() - started

            previous = (
                events[-1]["elapsed_ns"]
                if events else 0
            )

            events.append({
                "stage": stage,
                "utc": datetime.now(
                    timezone.utc
                ).isoformat(),
                "elapsed_ns": elapsed,
                "stage_interval_ns": elapsed - previous,
                "payload": payload
            })

        event("RAW_PRE", {
            "organ": operation,
            "creator": "Adrien D. Thomas",
            "input": value,
            "constitutional_check": True
        })

        event("PREDICT", {"expected": expected})

        frozen = encode(events)

        with closing(sqlite3.connect(DATABASE)) as db:

            db.execute("PRAGMA foreign_keys=ON")

            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute(
                    "SELECT 1 FROM predictions p LEFT JOIN results r ON p.id=r.id "
                    "WHERE r.id IS NULL LIMIT 1"
                ).fetchone():
                    raise RuntimeError("Unresolved prediction")
                db.execute(
                    "INSERT INTO predictions VALUES(?,?,?)",
                    (identifier, frozen, sha(frozen))
                )

            event("ACT", {
                "operation": operation,
                "external_actions": False
            })

            observed = None
            receipt = None
            error = None

            try:
                observed = observe()
            except Exception as exc:
                error = type(exc).__name__ + ": " + str(exc)

            event("RAW_POST", {
                "value": observed,
                "error": error
            })

            matches = (
                error is None and observed == expected
            )

            event("DIFF", {"matches": matches})

            if matches:

                try:

                    with MemoryStore(
                        WORKSPACE / "memory.sqlite3"
                    ) as memory:

                        service = AutomaticHeartbeatService(
                            root=WORKSPACE / "native_heartbeat",
                            repository_root=ROOT,
                            episode_memory=memory,
                            speak=False
                        )

                        try:

                            rsi_before = service.rsi
                            state = service.run_once(
                                mathematical_model_only=True
                            )
                            if (state.status.value != "completed"
                                    or state.contradictions != []
                                    or state.verification.get("contradictions") != []
                                    or state.verification.get("omega_to_alpha_verified") is not True
                                    or state.verification.get("judgment", {}).get("scope")
                                    != "internal_software_cycle"
                                    or state.verification.get("judgment", {}).get("verified")
                                    is not True):
                                raise RuntimeError("Native cycle incomplete or contradicted")

                            if not (
                                state.verification[
                                    "sequence_verified"
                                ] is True
                                and state.verification[
                                    "article_xix_math_verified"
                                ] is True
                                and service.episodes.
                                latest_committed_stage(
                                    state.cycle_id
                                ) == "LEARN"
                            ):
                                raise RuntimeError(
                                    "Native verification failed"
                                )

                            if service.rsi != rsi_before:
                                raise RuntimeError(
                                    "Operational RSI changed"
                                )

                            ledger = (
                                WORKSPACE / "native_heartbeat"
                                / "heartbeat_predictions.sqlite3"
                            )

                            with closing(sqlite3.connect(
                                ledger.as_uri() + "?mode=ro",
                                uri=True
                            )) as native:

                                rows = native.execute("""
                                    SELECT p.prediction_id,
                                           p.payload_json,
                                           p.payload_sha256,
                                           r.result_id,
                                           r.payload_json
                                    FROM frozen_predictions p
                                    JOIN results r
                                    ON r.prediction_id =
                                       p.prediction_id
                                    WHERE p.cycle_id=?
                                """, (
                                    state.cycle_id,
                                )).fetchall()

                            if len(rows) != 1:
                                raise RuntimeError(
                                    "Native receipt ambiguous"
                                )

                            pid, payload, phash, rid, result = rows[0]

                            if sha(payload) != phash:
                                raise RuntimeError(
                                    "Native prediction mismatch"
                                )

                            receipt = {
                                "cycle_id": state.cycle_id,
                                "prediction_id": pid,
                                "prediction_sha256": phash,
                                "result_id": rid,
                                "result_sha256": sha(result)
                            }

                        finally:
                            service.close()

                except Exception as exc:
                    receipt = None
                    error = type(exc).__name__ + ": " + str(exc)

            verified = (
                matches and receipt is not None
                and error is None
            )

            event("VERIFY", {
                "verified": verified,
                "native_receipt": receipt,
                "empirical_verified": False,
                "error": error
            })

            event("LEARN", {"accepted": verified})

            record = {
                "id": identifier,
                "organ": operation,
                "status": "VERIFIED" if verified else "FAILED",
                "events": events,
                "native_receipt": receipt,
                "total_latency_ms": (
                    time.monotonic_ns() - started
                ) / 1e6
            }

            raw = encode(record)

            with db:

                db.execute(
                    "INSERT INTO results VALUES(?,?,?)",
                    (identifier, raw, sha(raw))
                )

                if verified:
                    if receipt is None:
                        raise RuntimeError('Missing native receipt')
                    db.execute(
                        "INSERT INTO accepted VALUES(?,?)",
                        (identifier, receipt["cycle_id"])
                    )

        return record


if __name__ == "__main__":

    runtime = PersistentCognition()
    before = runtime.inspect()

    cases = [
        ("period", "440",
         {"period_s": "1/440"}),

        ("wavelength", "299792458",
         {"wavelength_m": "1"}),

        ("cube", "2",
         {"volume_m3": "8", "surface_m2": "24"}),

        ("photon", "1",
         {"energy_j": str(Fraction("6.62607015e-34"))}),

        ("reflection", "299792458",
         {"delay_s": "2"})
    ]

    for operation, value, expected in cases:

        record = runtime.beat(operation, value)

        if not (record["status"] == "VERIFIED"):
            raise RuntimeError("Invariant failed: record['status'] == 'VERIFIED'")

        actual = record["events"][3]["payload"]["value"]

        if not (actual == expected):
            raise RuntimeError("Invariant failed: actual == expected")

        if not ([
            event["stage"]
            for event in record["events"]
        ] == STAGES):
            raise RuntimeError(
                "Invariant failed: [event['stage'] for event in "
                "record['events']] == STAGES"
            )

        print(json.dumps({
            "organ": operation,
            "input": value,
            "answer": actual,
            "status": record["status"],
            "native_receipt": record["native_receipt"],
            "latency_ms": record["total_latency_ms"]
        }, indent=2))

    reopened = PersistentCognition()
    after = reopened.inspect()

    for table in (
        "predictions", "results", "accepted"
    ):

        if not (after["counts"][table] == (
            before["counts"][table] + len(cases)
        )):
            raise RuntimeError(
                "Invariant failed: after['counts'][table] == "
                "before['counts'][table] + len(cases)"
            )

    if not (not after["pending"]):
        raise RuntimeError("Invariant failed: not after['pending']")

    print("MATHEMATICAL_ORGANS: 5/5")
    print("PERSISTENT_REOPEN: PASS")
    print("COUNTS:", json.dumps(after["counts"]))
    print("EMPIRICAL_VERIFICATION: False")
    print("=== OMEGA 136: PASS ===")
