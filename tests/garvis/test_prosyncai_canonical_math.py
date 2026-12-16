"""Canonical OAB and RSI invariants for the isolated ProSyncAI review.

Architect and mathematical attribution: Adrien D. Thomas / ProCityHub.
These tests check computation and isolation; they do not establish AGI.
"""

import math
import unittest

from garvis.article_xix_math import lattice_c
from garvis.prosyncai_review.core import ALPHA, BETA, PHI, coherence, learn


class CanonicalOABTests(unittest.TestCase):
    def test_golden_partition(self):
        self.assertAlmostEqual(PHI, (1 + math.sqrt(5)) / 2, places=14)
        self.assertAlmostEqual(ALPHA + BETA, 1.0, places=14)

    def test_oab_exact_operational_relationship(self):
        fixture = {"O": 2.0, "A": 3.0, "B": 5.0}
        expected = fixture["O"] * fixture["A"] ** ALPHA * fixture["B"] ** BETA
        self.assertAlmostEqual(coherence(fixture), expected, places=14)

    def test_shared_engine_handles_representable_extreme_products(self):
        # Direct left-to-right multiplication overflows before the small bridge
        # restores the scale; the canonical engine preserves the finite result.
        oab = {"O": 1e300, "A": 1e100, "B": 1e-300}
        actual = coherence(oab)
        self.assertIsNotNone(actual)
        self.assertEqual(actual, lattice_c(oab["O"], oab["A"], oab["B"]))
        self.assertTrue(math.isfinite(actual))

    def test_diagonal_and_common_scaling(self):
        self.assertAlmostEqual(coherence({"O": 3, "A": 3, "B": 3}), 9)
        base = coherence({"O": 2, "A": 3, "B": 5})
        self.assertAlmostEqual(coherence({"O": 2, "A": 6, "B": 10}), 2 * base)
        self.assertAlmostEqual(coherence({"O": 4, "A": 6, "B": 10}), 4 * base)

    def test_no_invented_inputs(self):
        for invalid in ({}, {"O": 1, "A": 1}, {"O": 1, "A": 1, "B": 0},
                        {"O": True, "A": 1, "B": 1}, {"O": 1, "A": float("nan"), "B": 1}):
            with self.subTest(invalid=invalid):
                self.assertIsNone(coherence(invalid))

    def test_rsi_change_only_on_pass(self):
        previous = 7.0
        c = coherence({"O": 1, "A": 2, "B": 3})
        expected = previous ** BETA * c ** ALPHA
        self.assertAlmostEqual(learn(previous, c, "PASS"), expected)
        for verdict in ("FAIL", "AMBIGUOUS", "NO_DATA"):
            with self.subTest(verdict=verdict):
                self.assertEqual(learn(previous, c, verdict), previous)

    def test_absent_state_stays_absent(self):
        self.assertIsNone(learn(None, 1.0, "PASS"))


if __name__ == "__main__":
    unittest.main()
