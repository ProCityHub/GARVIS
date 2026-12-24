
# Creator: Adrien D. Thomas
# ProCityHub / Genesis X / GARVIS
# DIRECTIVE 106

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from genesis_context_096 import PersistentConversation
from genesis_research_105 import ResearchBrain

ROOT = Path(__file__).resolve().parent

class GenesisInterface:

    def __init__(self):
        self.math = PersistentConversation(
            ROOT / "garvis_live_runtime"
        )

        self.research = ResearchBrain(
            ROOT / "genesis_research_runtime"
        )

    def ingest_document(self, filename):
        path = Path(filename).expanduser().resolve()

        if not path.is_file():
            return {
                "status": "CLARIFY",
                "reason": "Document not found"
            }

        if path.stat().st_size > 2_000_000:
            return {
                "status": "CLARIFY",
                "reason": "Document exceeds size limit"
            }

        with path.open("rb") as file:
            raw = file.read(2_000_001)

        return self.research.ingest(
            raw,
            "User-supplied research; "
            "authorship requires source confirmation",
            str(path)
        )

    def status(self):
        report: dict[str, object] = {}

        stores = (
            ("mathematical", self.math.database),
            ("research", self.research.database)
        )

        for name, path in stores:
            with closing(sqlite3.connect(path)) as db:
                integrity = db.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0]

                tables = db.execute("""
                    SELECT name FROM sqlite_master
                    WHERE type='table'
                    ORDER BY name
                """).fetchall()

                counts = {}

                for (table,) in tables:
                    quoted = '"' + table.replace(
                        '"', '""'
                    ) + '"'

                    counts[table] = db.execute(
                        "SELECT COUNT(*) FROM " + quoted
                    ).fetchone()[0]

                report[name] = {
                    "integrity": integrity,
                    "records": counts
                }

        report["protected_core_modified"] = False
        report["empirical_verified"] = False
        report["general_comprehension_verified"] = False

        return report

    def respond(self, message):
        text = message.strip()
        lower = text.casefold()

        if lower == "status":
            return self.status()

        if lower.startswith("import "):
            return self.ingest_document(text[7:].strip())

        if lower.startswith("research "):
            return {
                "status": "SOURCE_RETRIEVAL",
                "sources": self.research.search(text[9:]),
                "semantic_understanding_verified": False
            }

        if lower == "verify identities":
            return self.research.verify_identities()

        if lower == "who created you?":
            return {
                "creator": "Adrien D. Thomas",
                "organization": "ProCityHub",
                "architecture": "Genesis X",
                "status": "PROJECT_ATTRIBUTION"
            }

        if lower == "what can you do?":
            return {
                "implemented": [
                    "Exact mathematical calculations",
                    "Contextual mathematical follow-ups",
                    "Persistent mathematical memory",
                    "UTF-8 research document ingestion",
                    "Article indexing",
                    "Keyword-based source retrieval",
                    "Selected mathematical verification"
                ],
                "not_verified": [
                    "General language comprehension",
                    "Consciousness",
                    "General intelligence",
                    "Empirical Lattice Law validation",
                    "Authenticated self-healing"
                ]
            }

        if len(text) > 256:
            return {
                "status": "CLARIFY",
                "reason":
                    "Save long research documents as "
                    "UTF-8 text and use import PATH"
            }

        result = self.math.ask(
            text, session="adrien"
        )

        if result["status"] == "CLARIFY":
            return {
                **result,
                "suggestion":
                    "Use research followed by a topic "
                    "to retrieve indexed source material."
            }

        return result

def main():
    brain = GenesisInterface()

    health = brain.status()

    for name in ("mathematical", "research"):
        if health[name]["integrity"] != "ok":
            raise RuntimeError(
                name + " database integrity failure"
            )

    print("=" * 48)
    print("GARVIS | GENESIS X | RESEARCH INTERFACE")
    print("Creator: Adrien D. Thomas")
    print("Mathematical brain: CONNECTED")
    print("Research memory: CONNECTED")
    print("Protected CORE: UNCHANGED")
    print("Type help for supported commands")
    print("=" * 48)

    while True:
        try:
            message = input("\nADRIEN > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not message:
            continue

        if message.casefold() in ("exit", "quit"):
            break

        if message.casefold() == "help":
            print("""
SUPPORTED COMMANDS

status
who created you?
what can you do?
import /path/to/document.txt
research H36 geometry
research Fibonacci
verify identities
What is the period of 440 Hz?
Now 880 Hz
repeat
exit
""")
            continue

        try:
            result = brain.respond(message)

            print("GARVIS >")
            print(json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            ))

        except Exception as error:
            print(
                "GARVIS > Operation stopped:",
                type(error).__name__,
                str(error)
            )

    print("GARVIS > Persistent memory retained.")
    print("=== GENESIS X SESSION CLOSED ===")

if __name__ == "__main__":
    main()
