
# Creator: Adrien D. Thomas
# ProCityHub / GARVIS / Genesis X
# DIRECTIVE 095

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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from garvis.heartbeat_service import AutomaticHeartbeatService  # noqa: E402
from garvis.memory_lifecycle import MemoryStore  # noqa: E402

C = 299792458
H = Fraction("6.62607015e-34")

def encode(value):
    return json.dumps(
        value, sort_keys=True,
        separators=(",", ":"), allow_nan=False
    )

def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def positive(value):
    value = Fraction(str(value))
    if value <= 0:
        raise ValueError("Positive input required")
    return value

def predict(operation, value):
    x = positive(value)

    if operation == "period":
        return {"period_s": str(1/x)}

    if operation == "wavelength":
        return {"wavelength_m": str(C/x)}

    if operation == "cube":
        return {
            "volume_m3": str(x**3),
            "surface_m2": str(6*x**2)
        }

    if operation == "photon":
        return {"energy_j": str(H*x)}

    if operation == "reflection":
        return {"delay_s": str(2*x/C)}

    raise ValueError("Unsupported operation")

def observe(operation, value):
    x = positive(value)

    if operation == "period":
        return {"period_s": str(Fraction(x.denominator, x.numerator))}

    if operation == "wavelength":
        return {"wavelength_m": str(Fraction(C*x.denominator, x.numerator))}

    if operation == "cube":
        return {
            "volume_m3": str(x*x*x),
            "surface_m2": str(sum([x*x]*6))
        }

    if operation == "photon":
        return {
            "energy_j": str(
                Fraction(
                    662607015*x.numerator,
                    10**42*x.denominator
                )
            )
        }

    if operation == "reflection":
        return {"delay_s": str(x/C+x/C)}

    raise ValueError("Unsupported operation")

class ConversationBridge:

    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "conversation.sqlite3"

        with closing(sqlite3.connect(self.database)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS predictions(
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS results(
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS accepted(
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    sha256 TEXT NOT NULL
                );
            """)

    def ask(self, message, *, test_contradiction=False):
        start = time.monotonic_ns()
        identifier = uuid.uuid4().hex
        events = []

        def stage(name, payload):
            events.append({
                "stage": name,
                "timestamp": timestamp(),
                "elapsed_ns": time.monotonic_ns()-start,
                "payload": payload
            })

        parts = message.strip().lower().split()

        if len(parts) != 2:
            raise ValueError("Use: operation positive_value")

        operation, value = parts

        stage("RAW_PRE", {
            "operation": operation,
            "input": value,
            "scope": "mathematical_model_only"
        })

        expected = predict(operation, value)

        stage("PREDICT", expected)

        frozen = {
            "id": identifier,
            "events": list(events)
        }

        frozen_hash = digest(frozen)

        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.execute(
                    "INSERT INTO predictions VALUES(?,?,?)",
                    (identifier, encode(frozen), frozen_hash)
                )

        with MemoryStore(self.root / "native_memory.sqlite3") as memory:
            service = AutomaticHeartbeatService(
                root=self.root / "native_heartbeat",
                repository_root=ROOT,
                episode_memory=memory,
                speak=False
            )

            try:
                before = service.rsi

                stage("ACT", {
                    "mode": "native_mathematical_model_only"
                })

                state = service.run_once(
                    mathematical_model_only=True
                )

                actual = observe(operation, value)

                if test_contradiction:
                    actual = {"contradiction": True}

                stage("RAW_POST", {
                    "observed": actual,
                    "native_cycle": state.cycle_id
                })

                native_complete = (
                    service.episodes.latest_committed_stage(
                        state.cycle_id
                    ) == "LEARN"
                )

                passed = (
                    expected == actual
                    and native_complete
                    and service.rsi == before
                )

                stage("DIFF", {
                    "equal": expected == actual,
                    "native_complete": native_complete
                })

                stage("VERIFY", {
                    "status": "VERIFIED" if passed else "FAILED",
                    "empirical_verified": False,
                    "operational_rsi_unchanged": service.rsi == before
                })

                stage("LEARN", {
                    "accepted": passed
                })

            finally:
                service.close()

        result = {
            "id": identifier,
            "prediction_sha256": frozen_hash,
            "events": events,
            "status": "VERIFIED" if passed else "FAILED",
            "answer": actual,
            "empirical_verified": False,
            "total_precommit_ns": time.monotonic_ns()-start
        }

        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.execute(
                    "INSERT INTO results VALUES(?,?,?)",
                    (identifier, encode(result), digest(result))
                )

                if passed:
                    db.execute(
                        "INSERT INTO accepted VALUES(?,?,?)",
                        (identifier, encode(result), digest(result))
                    )

        return result

if __name__ == "__main__":
    import tempfile

    directory = Path(tempfile.mkdtemp(
        prefix="GARVIS-conversation-095-"
    ))

    bridge = ConversationBridge(directory)

    cases = [
        ("period 440", {"period_s": "1/440"}),
        ("wavelength 299792458", {"wavelength_m": "1"}),
        ("cube 2", {"volume_m3": "8", "surface_m2": "24"}),
        ("photon 1", {"energy_j": str(H)}),
        ("reflection 299792458", {"delay_s": "2"})
    ]

    print("=== GARVIS NATIVE CONVERSATION 095 ===")

    for question, expected in cases:
        result = bridge.ask(question)
        assert result["status"] == "VERIFIED", result
        assert result["answer"] == expected, result
        print("PASS:", question, result["answer"])
        print("LATENCY_MS:", result["total_precommit_ns"]/1e6)

    rejected = bridge.ask(
        "cube 2", test_contradiction=True
    )
    assert rejected["status"] == "FAILED"
    print("PASS: contradiction rejected")

    reopened = ConversationBridge(directory)

    with closing(sqlite3.connect(reopened.database)) as db:
        counts = {
            name: db.execute(
                f"SELECT COUNT(*) FROM {name}"
            ).fetchone()[0]
            for name in ("predictions", "results", "accepted")
        }

        assert counts == {
            "predictions": 6,
            "results": 6,
            "accepted": 5
        }, counts

        assert db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"

    print("PASS: persistent restart")
    print("COUNTS:", counts)
    print("WORKSPACE:", directory)
    print("EMPIRICAL_VERIFICATION: False")
    print("=== OMEGA 095: PASS ===")
