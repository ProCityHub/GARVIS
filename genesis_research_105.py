
# Creator: Adrien D. Thomas
# ProCityHub / Genesis X / GARVIS
# DIRECTIVE 105

import hashlib
import json
import re
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parent

HEARTBEAT = (
    "RAW_PRE", "PREDICT", "ACT",
    "RAW_POST", "DIFF", "VERIFY", "LEARN"
)

def encode(value):
    return json.dumps(
        value, sort_keys=True,
        ensure_ascii=False, allow_nan=False
    )

def sha256(value):
    return hashlib.sha256(value).hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

class ResearchBrain:

    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "research.sqlite3"

        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS documents(
                        sha256 TEXT PRIMARY KEY,
                        content BLOB NOT NULL,
                        attribution TEXT NOT NULL,
                        source TEXT NOT NULL,
                        received_at TEXT NOT NULL,
                        classification TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS sections(
                        document_sha256 TEXT NOT NULL,
                        ordinal INTEGER NOT NULL,
                        heading TEXT NOT NULL,
                        content TEXT NOT NULL,
                        PRIMARY KEY(document_sha256, ordinal),
                        FOREIGN KEY(document_sha256)
                        REFERENCES documents(sha256)
                    );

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
                """)

    def ingest(self, raw, attribution, source):
        if not isinstance(raw, bytes):
            raise TypeError("Original document bytes required")

        if not raw or len(raw) > 2_000_000:
            raise ValueError("Unsupported document size")

        text = raw.decode("utf-8", errors="strict")
        document_id = sha256(raw)

        pattern = re.compile(
            r"(?m)^(?:#{1,6}\s*)?"
            r"(ARTICLE\s+[IVXLCDM]+\b[^\n]*)"
        )

        matches = list(pattern.finditer(text))
        sections = []

        if matches:
            sections.append((
                "PREAMBLE", text[:matches[0].start()]
            ))

            for i, match in enumerate(matches):
                end = (
                    matches[i+1].start()
                    if i+1 < len(matches)
                    else len(text)
                )

                sections.append((
                    match.group(1),
                    text[match.end():end]
                ))
        else:
            sections.append(("DOCUMENT", text))

        with closing(sqlite3.connect(self.database)) as db:
            db.execute("PRAGMA foreign_keys=ON")

            with db:
                db.execute("""
                    INSERT OR IGNORE INTO documents
                    VALUES(?,?,?,?,?,?)
                """, (
                    document_id,
                    raw,
                    attribution,
                    source,
                    utc(),
                    "RESEARCH_CANDIDATE"
                ))

                for i, (heading, body) in enumerate(sections):
                    db.execute("""
                        INSERT OR IGNORE INTO sections
                        VALUES(?,?,?,?)
                    """, (
                        document_id, i, heading, body
                    ))

                saved = db.execute("""
                    SELECT content FROM documents
                    WHERE sha256=?
                """, (document_id,)).fetchone()[0]

                assert saved == raw
                assert sha256(saved) == document_id

        return {
            "document_sha256": document_id,
            "bytes": len(raw),
            "sections": len(sections),
            "classification": "RESEARCH_CANDIDATE",
            "protected_core_modified": False,
            "semantic_understanding_verified": False
        }

    def search(self, query):
        words = set(re.findall(
            r"\w+", query.casefold()
        ))

        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("""
                SELECT s.document_sha256, s.heading,
                       s.content, d.content
                FROM sections s
                JOIN documents d
                ON d.sha256=s.document_sha256
            """).fetchall()

        ranked = []

        for document_id, heading, body, raw in rows:
            if sha256(raw) != document_id:
                raise RuntimeError(
                    "Document integrity failure"
                )

            tokens = set(re.findall(
                r"\w+", (heading+" "+body).casefold()
            ))

            score = len(words & tokens)

            if score:
                ranked.append({
                    "document_sha256": document_id,
                    "heading": heading,
                    "excerpt": body.strip()[:1500],
                    "matched_terms": score,
                    "status": "SOURCE_EXCERPT"
                })

        return sorted(
            ranked,
            key=lambda item: item["matched_terms"],
            reverse=True
        )[:5]

    def verify_identities(self, contradiction=False):
        start = time.monotonic_ns()
        events = []

        def event(stage, payload):
            events.append({
                "stage": stage,
                "utc": utc(),
                "elapsed_ns":
                    time.monotonic_ns()-start,
                "payload": payload
            })

        event("RAW_PRE", {
            "source": "Adrien D. Thomas",
            "scope": "mathematical identities",
            "empirical": False
        })

        predicted = {
            "H36_face_samples": 36,
            "H36_total_samples": 216,
            "triangular_36": 666,
            "prime_square_sum": 666
        }

        event("PREDICT", predicted.copy())

        plan = encode(events)
        cycle_id = sha256(plan.encode())

        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.execute("""
                    INSERT INTO predictions
                    VALUES(?,?,?)
                """, (
                    cycle_id, plan,
                    sha256(plan.encode())
                ))

        event("ACT", {
            "method": "independent enumeration"
        })

        primes = [
            n for n in range(2, 18)
            if all(n % d for d in range(2, n))
        ]

        observed = {
            "H36_face_samples":
                len([(x,y) for x in range(6)
                     for y in range(6)]),

            "H36_total_samples":
                len([(f,x,y) for f in range(6)
                     for x in range(6)
                     for y in range(6)]),

            "triangular_36": sum(range(1,37)),

            "prime_square_sum":
                sum(p*p for p in primes)
        }

        if contradiction:
            observed["prime_square_sum"] += 1

        event("RAW_POST", observed.copy())

        residual = {
            key: observed[key]-predicted[key]
            for key in predicted
        }

        event("DIFF", residual)

        verified = all(
            value == 0
            for value in residual.values()
        )

        event("VERIFY", {
            "status":
                "VERIFIED" if verified else "FAILED",
            "empirical_verified": False
        })

        event("LEARN", {
            "accepted_mathematical_result": verified,
            "protected_core_modified": False,
            "operational_rsi_changed": False
        })

        assert tuple(
            e["stage"] for e in events
        ) == HEARTBEAT

        result = {
            "cycle_id": cycle_id,
            "events": events,
            "status":
                "VERIFIED" if verified else "FAILED",
            "predicted": predicted,
            "observed": observed,
            "residual": residual,
            "total_latency_ms":
                (time.monotonic_ns()-start)/1e6
        }

        payload = encode(result)

        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.execute("""
                    INSERT INTO results
                    VALUES(?,?,?)
                """, (
                    cycle_id,
                    payload,
                    sha256(payload.encode())
                ))

        return result

def main():
    directory = Path(tempfile.mkdtemp(
        prefix="GARVIS-research-105-"
    ))

    brain = ResearchBrain(directory)

    print("=== GARVIS RESEARCH BRAIN 105 ===")

    # Test fixture only. Not the complete thesis.
    fixture = (
        "PROCITYHUB GENESIS X\n"
        "Creator: Adrien D. Thomas\n"
        "ARTICLE I - Geometry\n"
        "H36 contains six independently "
        "addressed 6 x 6 faces.\n"
        "ARTICLE II - Temporal inference\n"
        "Reflection increases optical path length.\n"
        "ARTICLE III - Epistemic policy\n"
        "Mathematical consistency does not "
        "establish physical truth.\n"
    ).encode("utf-8")

    receipt = brain.ingest(
        fixture,
        "Adrien D. Thomas; assistant test fixture",
        "DIRECTIVE 105 synthetic fixture"
    )

    assert receipt["sections"] == 4

    print("PASS: original document preservation")
    print("PASS: structured article indexing")

    duplicate = brain.ingest(
        fixture,
        "Adrien D. Thomas; assistant test fixture",
        "DIRECTIVE 105 synthetic fixture"
    )

    assert duplicate == receipt

    print("PASS: duplicate ingestion")

    brain = ResearchBrain(directory)

    found = brain.search("H36 geometry")

    assert found
    assert "Geometry" in found[0]["heading"]

    print("PASS: persistent source retrieval")

    result = brain.verify_identities()

    assert result["status"] == "VERIFIED"
    assert all(
        x == 0 for x in result["residual"].values()
    )

    print("PASS: mathematical identities")
    print("OBSERVED:", result["observed"])
    print("LATENCY_MS:", result["total_latency_ms"])

    rejected = brain.verify_identities(
        contradiction=True
    )

    assert rejected["status"] == "FAILED"

    print("PASS: contradictory result rejected")

    with closing(sqlite3.connect(brain.database)) as db:
        assert db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"

        assert db.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0] == 1

        assert db.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0] == 2

        assert db.execute(
            "SELECT COUNT(*) FROM results"
        ).fetchone()[0] == 2

    print("PASS: persistent research ledger")
    print("WORKSPACE:", directory)
    print("FULL_THESIS_INGESTED: False")
    print("PROTECTED_CORE_MODIFIED: False")
    print("EMPIRICAL_VERIFICATION: False")
    print("=== OMEGA 105: PASS ===")

if __name__ == "__main__":
    main()
