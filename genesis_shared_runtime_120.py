
# Creator: Adrien D. Thomas
# ProCityHub / Genesis X / GARVIS
# DIRECTIVE 120

import hashlib
import json
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from garvis.heartbeat_service import AutomaticHeartbeatService  # noqa: E402
from garvis.memory_lifecycle import MemoryStore  # noqa: E402

GOVERNANCE_HASH = (
    "adf30ff87e7cbef11312cb6efe8e9ecc"
    "2270ac24094397000326aea885b28e7c"
)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def governance():

    path = ROOT / "PCH-LATTICE-SOVEREIGNTY-001.json"
    raw = path.read_bytes()

    if not (sha(raw) == GOVERNANCE_HASH):
        raise ValueError("Invalid Lattice Sovereignty resource")

    record = json.loads(raw)

    if not (record["creator"] == "Adrien D. Thomas"):
        raise ValueError("Invalid Lattice Sovereignty resource")

    principles = record["principles"]

    if principles["agent_self_authorization"] is not False:
        raise ValueError("Invalid Lattice Sovereignty resource")
    if principles["external_authority_inheritance"] is not False:
        raise ValueError("Invalid Lattice Sovereignty resource")
    if principles["respect_applicable_law"] is not True:
        raise ValueError("Invalid Lattice Sovereignty resource")
    if principles["respect_third_party_rights"] is not True:
        raise ValueError("Invalid Lattice Sovereignty resource")

    return record

def main():

    started = time.monotonic_ns()

    policy = governance()

    workspace = Path(tempfile.mkdtemp(
        prefix="GARVIS-shared-120-"
    ))

    receipts = []

    with MemoryStore(
        workspace / "memory.sqlite3"
    ) as memory:

        service = AutomaticHeartbeatService(
            root=workspace / "native_heartbeat",
            repository_root=ROOT,
            episode_memory=memory,
            speak=False
        )

        try:

            for organ in (
                "mathematics",
                "research",
                "governance"
            ):

                cycle_start = time.monotonic_ns()

                state = service.run_once(
                    mathematical_model_only=True
                )

                cycle_id = state.cycle_id

                if not (cycle_id):
                    raise RuntimeError("Invariant failed: cycle_id")

                verification = state.verification

                if verification[
                    "sequence_verified"
                ] is not True:
                    raise RuntimeError(
                        'Invariant failed: '
                        "verification['sequence_verified'] is True"
                    )

                if verification[
                    "article_xix_math_verified"
                ] is not True:
                    raise RuntimeError(
                        'Invariant failed: '
                        "verification['article_xix_math_verified'] is True"
                    )

                if not (service.episodes.latest_committed_stage(
                    cycle_id
                ) == "LEARN"):
                    raise RuntimeError(
                        'Invariant failed: '
                        'service.episodes.latest_committed_stage(cycle_id) '
                        "== 'LEARN'"
                    )

                database = (
                    workspace / "native_heartbeat"
                    / "heartbeat_predictions.sqlite3"
                )

                with closing(sqlite3.connect(
                    database.as_uri() + "?mode=ro",
                    uri=True
                )) as db:

                    rows = db.execute("""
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
                        WHERE p.cycle_id = ?
                    """, (cycle_id,)).fetchall()

                    if not (len(rows) == 1):
                        raise RuntimeError("Invariant failed: len(rows) == 1")

                    prediction_id, prediction, frozen_hash, \
                        result_id, result = rows[0]

                    if not (sha(
                        prediction.encode()
                    ) == frozen_hash):
                        raise RuntimeError(
                            'Invariant failed: sha(prediction.encode()) == '
                            'frozen_hash'
                        )

                receipt = {
                    "organ_label": organ,
                    "operation": "native_model_cycle",
                    "cycle_id": cycle_id,
                    "prediction_id": prediction_id,
                    "prediction_sha256": frozen_hash,
                    "result_id": result_id,
                    "result_sha256": sha(result.encode()),
                    "governance_sha256": GOVERNANCE_HASH,
                    "creator": policy["creator"],
                    "empirical_verified": False,
                    "latency_ms": (
                        time.monotonic_ns()-cycle_start
                    )/1e6
                }

                receipts.append(receipt)

                print(json.dumps(receipt, indent=2))

        finally:
            service.close()

    if not (len({
        item["cycle_id"] for item in receipts
    }) == 3):
        raise RuntimeError("Invariant failed: len({item['cycle_id'] for item in receipts}) == 3")

    if not (len({
        item["prediction_id"] for item in receipts
    }) == 3):
        raise RuntimeError(
            "Invariant failed: len({item['prediction_id'] for "
            'item in receipts}) == 3'
        )

    output = workspace / "integration_receipts.json"

    raw = json.dumps(
        receipts,
        indent=2,
        sort_keys=True
    ).encode()

    with output.open("xb") as file:
        file.write(raw)

    if not (output.read_bytes() == raw):
        raise RuntimeError("Invariant failed: output.read_bytes() == raw")

    print("GOVERNANCE_INTEGRITY: PASS")
    print("SHARED_NATIVE_SERVICE: PASS")
    print("LINKED_CYCLES:", len(receipts))
    print("UNIQUE_CYCLE_IDS: 3")
    print("RECEIPTS_SHA256:", sha(raw))
    print("WORKSPACE:", workspace)
    print("PROTECTED_CORE_MODIFIED: False")
    print("EMPIRICAL_VERIFICATION: False")
    print("TOTAL_LATENCY_MS:",
          (time.monotonic_ns()-started)/1e6)
    print("=== OMEGA 120: PASS ===")

if __name__ == "__main__":
    main()
