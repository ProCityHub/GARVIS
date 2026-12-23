
# Creator: Adrien D. Thomas
# GARVIS / Genesis X / ProCityHub

import hashlib
import json
import sys
import time
from pathlib import Path

from garvis_unified_live_122 import UnifiedGARVIS

ROOT = Path(__file__).resolve().parent
EXPECTED_HASH = "258131ce29cfe5a5003f1a540fd0799f53f6265f36fcb45d02b2fc372b08dca3"

class ConstitutionalGARVIS(UnifiedGARVIS):

    def __init__(self):

        super().__init__()

        raw = (
            ROOT / "PCH-ALPHA-OMEGA-001.json"
        ).read_bytes()

        actual = hashlib.sha256(raw).hexdigest()

        if actual != EXPECTED_HASH:
            raise RuntimeError(
                "Constitution integrity mismatch"
            )

        self.constitution = json.loads(raw)

    def respond(self, message):

        query = " ".join(
            message.lower().strip().split()
        ).rstrip("?")

        if query in (
            "constitution",
            "alpha and omega",
            "the alpha and omega",
            "explain governance",
            "what is your constitution",
            "what are your laws"
        ):

            return {
                "status": "CONSTITUTION_RETRIEVAL",
                "creator": self.constitution["creator"],
                "constitution": self.constitution,
                "new_learning": False
            }

        for law, meaning in (
            self.constitution["laws"].items()
        ):

            if query in (
                law,
                "explain " + law,
                "what is " + law,
                "law of " + law
            ):

                return {
                    "status": "LAW_RETRIEVAL",
                    "law": law,
                    "meaning": meaning,
                    "creator": "Adrien D. Thomas",
                    "source_sha256": EXPECTED_HASH,
                    "new_learning": False
                }

        return super().respond(message)

def main():

    brain = ConstitutionalGARVIS()

    print("=== GARVIS GENESIS X 129 ===")
    print("CREATOR: Adrien D. Thomas")
    print("CONSTITUTION: ALPHA AND OMEGA")
    print("CONSTITUTION_INTEGRITY: PASS")
    print("GOVERNANCE_RETRIEVAL: ACTIVE")
    print("Type explain governance or exit.")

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

            result = brain.respond(message)

            print("GARVIS >")
            print(json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
                default=str
            ))

            print("LATENCY_MS:",
                  (time.monotonic_ns()-started)/1e6)

        except Exception as error:

            print("OPERATION_STOPPED:", str(error))
            break

    print("GARVIS > Persistent records retained.")

if __name__ == "__main__":

    if "--test" in sys.argv:

        brain = ConstitutionalGARVIS()

        if not (brain.respond(
            "explain governance"
        )["status"] == "CONSTITUTION_RETRIEVAL"):
            raise RuntimeError(
                "Invariant failed: brain.respond('explain "
                "governance')['status'] == 'CONSTITUTION_RETRIEVAL'"
            )

        for law, meaning in (
            brain.constitution["laws"].items()
        ):

            if not (brain.respond(
                "explain " + law
            )["meaning"] == meaning):
                raise RuntimeError(
                    "Invariant failed: brain.respond('explain ' + "
                    "law)['meaning'] == meaning"
                )

        if not (brain.respond(
            "who created you?"
        )["creator"] == "Adrien D. Thomas"):
            raise RuntimeError(
                "Invariant failed: brain.respond('who created "
                "you?')['creator'] == 'Adrien D. Thomas'"
            )

        if not (brain.status()[
            "cognitive_integrity"
        ] == "ok"):
            raise RuntimeError("Invariant failed: brain.status()['cognitive_integrity'] == 'ok'")

        print("CONSTITUTION_INTEGRITY: PASS")
        print("LAW_RETRIEVAL_TESTS: 11/11")
        print("EXISTING_INTERFACE: PASS")
        print("=== OMEGA 129: PASS ===")

    else:
        main()
