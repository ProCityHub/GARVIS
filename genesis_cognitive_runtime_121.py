
# Creator: Adrien D. Thomas
# ProCityHub / Genesis X / GARVIS
# DIRECTIVE 121

import hashlib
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
from genesis_reasoning_108 import FoundationalReasoning  # noqa: E402
from genesis_shared_runtime_120 import governance  # noqa: E402


def encode(value):
    return json.dumps(
        value, sort_keys=True,
        ensure_ascii=False, allow_nan=False
    )

def sha(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

def main():

    start = time.monotonic_ns()

    workspace = ROOT / "cognitive_runtime_121"
    # A failed attempt remains private and intact for reconciliation.
    import tempfile
    target = workspace
    if target.exists():
        raise FileExistsError("Review existing workspace before replacing it")
    workspace = Path(tempfile.mkdtemp(prefix=".bootstrap-121-", dir=ROOT))

    database = workspace / "cognition.sqlite3"

    policy = governance()
    brain = FoundationalReasoning()

    with closing(sqlite3.connect(database)) as db:

        db.executescript("""
            CREATE TABLE predictions(
                id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                sha256 TEXT NOT NULL
            );

            CREATE TABLE results(
                id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                FOREIGN KEY(id) REFERENCES predictions(id)
            );

            CREATE TABLE accepted(
                id TEXT PRIMARY KEY,
                native_cycle_id TEXT UNIQUE NOT NULL,
                FOREIGN KEY(id) REFERENCES results(id)
            );
        """)

        db.execute("PRAGMA foreign_keys=ON")

        with MemoryStore(
            workspace / "memory.sqlite3"
        ) as memory:

            service = AutomaticHeartbeatService(
                root=workspace / "native_heartbeat",
                repository_root=ROOT,
                episode_memory=memory,
                speak=False
            )

            def beat(organ, expected, operation):

                started = time.monotonic_ns()
                identifier = uuid.uuid4().hex
                events: list[dict[str, Any]] = []

                def event(stage, payload):

                    elapsed = time.monotonic_ns()-started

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
                        "stage_interval_ns":
                            elapsed-previous,
                        "payload": payload
                    })

                event("RAW_PRE", {
                    "organ": organ,
                    "creator": policy["creator"]
                })

                event("PREDICT", {
                    "expected": expected
                })

                frozen = encode(events)

                with db:
                    db.execute(
                        "INSERT INTO predictions VALUES(?,?,?)",
                        (identifier, frozen, sha(frozen))
                    )

                event("ACT", {
                    "operation": organ,
                    "external_actions": False
                })

                observed = operation()

                event("RAW_POST", observed)

                matches = observed["value"] == expected

                event("DIFF", {
                    "matches": matches
                })

                receipt = None

                if matches:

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

                    if state.verification[
                        "sequence_verified"
                    ] is not True:
                        raise RuntimeError(
                            'Invariant failed: '
                            "state.verification['sequence_verified'] is True"
                        )

                    if state.verification[
                        "article_xix_math_verified"
                    ] is not True:
                        raise RuntimeError(
                            'Invariant failed: '
                            "state.verification['article_xix_math_verified'] is"
                            ' True'
                        )

                    if not (service.episodes.latest_committed_stage(
                        state.cycle_id
                    ) == "LEARN"):
                        raise RuntimeError(
                            'Invariant failed: service.episodes.latest_committe'
                            "d_stage(state.cycle_id) == 'LEARN'"
                        )

                    ledger = (
                        workspace / "native_heartbeat"
                        / "heartbeat_predictions.sqlite3"
                    )

                    with closing(sqlite3.connect(
                        ledger.as_uri()+"?mode=ro",
                        uri=True
                    )) as native:

                        rows = native.execute("""
                            SELECT
                                p.prediction_id,
                                p.payload_json,
                                p.payload_sha256,
                                r.result_id,
                                r.payload_json
                            FROM frozen_predictions p
                            JOIN results r
                              ON r.prediction_id =
                                 p.prediction_id
                            WHERE p.cycle_id=?
                        """, (state.cycle_id,)).fetchall()

                    if not (len(rows) == 1):
                        raise RuntimeError("Invariant failed: len(rows) == 1")

                    pid, payload, phash, rid, result = rows[0]

                    if not (sha(payload) == phash):
                        raise RuntimeError("Invariant failed: sha(payload) == phash")

                    receipt = {
                        "cycle_id": state.cycle_id,
                        "prediction_id": pid,
                        "prediction_sha256": phash,
                        "result_id": rid,
                        "result_sha256": sha(result)
                    }

                verified = matches and receipt is not None

                event("VERIFY", {
                    "verified": verified,
                    "native_receipt": receipt,
                    "empirical_verified": False
                })

                event("LEARN", {
                    "accepted": verified
                })

                record = {
                    "id": identifier,
                    "organ": organ,
                    "status": (
                        "VERIFIED" if verified else "FAILED"
                    ),
                    "events": events,
                    "native_receipt": receipt,
                    "total_latency_ms": (
                        time.monotonic_ns()-started
                    )/1e6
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
                            (
                                identifier,
                                receipt["cycle_id"]
                            )
                        )

                print(json.dumps({
                    "organ": organ,
                    "status": record["status"],
                    "observation": observed,
                    "native_receipt": receipt,
                    "latency_ms":
                        record["total_latency_ms"]
                }, indent=2))

                return verified

            def mathematics():

                frequency = Fraction(440)

                period = Fraction(1) / frequency

                if not (period * frequency == 1):
                    raise RuntimeError("Invariant failed: period * frequency == 1")

                return {
                    "value": str(period),
                    "unit": "seconds",
                    "frequency_hz": 440
                }

            def research():

                sources = brain.retrieve(
                    "consciousness mind principle"
                )

                if not sources:
                    raise RuntimeError("Missing indexed Article X research source")
                first = sources[0]

                return {
                    "value": first["heading"],
                    "sources": sources
                }

            def sovereignty():

                checked = governance()

                return {
                    "value": checked["id"],
                    "creator": checked["creator"],
                    "external_legal_status":
                        checked["external_legal_status"]
                }

            try:

                if not (beat(
                    "mathematics",
                    "1/440",
                    mathematics
                )):
                    raise RuntimeError(
                        "Invariant failed: beat('mathematics', '1/440', "
                        'mathematics)'
                    )

                if not (beat(
                    "research",
                    "ARTICLE X - Genesis X mind principle",
                    research
                )):
                    raise RuntimeError(
                        "Invariant failed: beat('research', 'ARTICLE X - "
                        "Genesis X mind principle', research)"
                    )

                if not (beat(
                    "governance",
                    "PCH-LATTICE-SOVEREIGNTY-001",
                    sovereignty
                )):
                    raise RuntimeError(
                        "Invariant failed: beat('governance', 'PCH-LATTICE-"
                        "SOVEREIGNTY-001', sovereignty)"
                    )

                if not (not beat(
                    "contradiction_test",
                    "1/880",
                    mathematics
                )):
                    raise RuntimeError(
                        "Invariant failed: not beat('contradiction_test', "
                        "'1/880', mathematics)"
                    )

            finally:
                service.close()

        for table, expected in (
            ("predictions", 4),
            ("results", 4),
            ("accepted", 3)
        ):

            count = db.execute(
                "SELECT COUNT(*) FROM "+table
            ).fetchone()[0]

            if not (count == expected):
                raise RuntimeError("Invariant failed: count == expected")

            print(table.upper()+":", count)

        for table in ("predictions", "results"):

            for payload, checksum in db.execute(
                "SELECT payload, sha256 FROM "+table
            ):

                if not (sha(payload) == checksum):
                    raise RuntimeError("Invariant failed: sha(payload) == checksum")

        if not (db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"):
            raise RuntimeError(
                "Invariant failed: db.execute('PRAGMA "
                "integrity_check').fetchone()[0] == 'ok'"
            )

        if not (not db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()):
            raise RuntimeError(
                "Invariant failed: not db.execute('PRAGMA "
                "foreign_key_check').fetchall()"
            )

    # Publish only the closed, reconciled workspace on the same filesystem.
    workspace.rename(target)
    workspace = target
    print("COGNITIVE_OPERATIONS: 3")
    print("CONTRADICTIONS_REJECTED: 1")
    print("PERSISTENT_RUNTIME:", workspace)
    print("PROTECTED_CORE_MODIFIED: False")
    print("EMPIRICAL_VERIFICATION: False")
    print("TOTAL_LATENCY_MS:",
          (time.monotonic_ns()-start)/1e6)
    print("=== OMEGA 121: PASS ===")

if __name__ == "__main__":
    main()
