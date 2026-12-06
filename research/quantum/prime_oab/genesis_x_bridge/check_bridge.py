"""Reproduce the Genesis X mathematical controls using GARVIS Article XIX."""
import base64
import cmath
import json
import math
import runpy
import unittest
import zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Load the actual pure module without initializing the optional agent SDK.
math_api = runpy.run_path(str(HERE.parents[3] / "src/garvis/article_xix_math.py"))
alpha, beta = math_api["ALPHA"], math_api["BETA"]
transition = math_api["rsi_transition"]


class BridgeControls(unittest.TestCase):
    def test_diagonal(self):
        for k in (0.25, 1, 7.5):
            sample = math_api["Measurement"](k, "diagonal fixture", "unitless",
                                             "synthetic", "fixture epoch 0")
            self.assertAlmostEqual(math_api["lattice_law"](sample, sample, sample), k*k)

    def test_eight_accepted_updates(self):
        state = 1.0
        for _ in range(8):
            state = transition(state, 7.5, "VERIFIED").next_state
        self.assertAlmostEqual(state, 7.5 ** (1 - beta**8))
        self.assertAlmostEqual(state, 7.493155922234024)

    def test_gated_history(self):
        accepted = []
        state = 2.0
        for c, status in [(0.4, "VERIFIED"), (9, "FAILED"), (5, "AMBIGUOUS"),
                          (3, "VERIFIED"), (0.5, "VERIFIED")]:
            old = state
            state = transition(old, c, status).next_state
            if status != "VERIFIED":
                self.assertEqual(state, old)
                continue
            accepted.append(c)
            self.assertLessEqual(min(c, old), state)
            self.assertLessEqual(state, max(c, old))
        n = len(accepted)
        history = sum(beta ** (n-1-j) * math.log(c) for j, c in enumerate(accepted))
        self.assertAlmostEqual(math.log(state), beta**n * math.log(2) + alpha * history)

    def test_relative_phase(self):
        for theta, expected in [(0, 1), (math.pi/2, 0.5), (math.pi, 0)]:
            a, b = 1 / math.sqrt(2), cmath.exp(1j * theta) / math.sqrt(2)
            self.assertAlmostEqual(abs(b)**2, 0.5)
            self.assertAlmostEqual(abs((a+b)/math.sqrt(2))**2, expected)

    def test_exported_target_count(self):
        job = json.loads((HERE / "fez_evidence.json").read_text())
        register = job["result"]["data"][0]["results"]["c"]
        self.assertEqual(register["shape"], [1, job["shots"], 5])
        packed = zlib.decompress(base64.b64decode(register["data"]))
        bits = "".join(f"{byte:08b}" for byte in packed)
        self.assertEqual(len(bits), 5 * job["shots"])
        counts = Counter(bits[i:i+5] for i in range(0, len(bits), 5))
        self.assertEqual(counts["10101"], 17)


if __name__ == "__main__":
    unittest.main()
