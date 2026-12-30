import json
import math
import pathlib
import unittest
from typing import Any

from garvis.d040_reference import (
    ALPHA,
    BETA,
    PHI,
    BrainEnvelope,
    BrainOutcome,
    DomainError,
    brain_socket_think,
    canonical_c_or_none,
    canonical_c_positive,
    canonical_c_zero_extension,
    rsi_update,
    stabilized_c,
    visibility_boundary,
)

VECTORS = json.loads(
    (
        pathlib.Path(__file__).parent / "fixtures" / "d040-conformance-vectors.json"
    ).read_text()
)


class ConstantsIdentities(unittest.TestCase):
    def test_phi_alpha_beta(self) -> None:
        self.assertAlmostEqual(PHI, 1.618033988749895, places=15)
        self.assertAlmostEqual(ALPHA + BETA, 1.0, places=15)
        self.assertAlmostEqual(ALPHA, BETA * PHI, places=15)
        self.assertAlmostEqual(PHI * PHI, PHI + 1.0, places=14)
        self.assertAlmostEqual(ALPHA, 0.6180339887498949, places=15)
        self.assertAlmostEqual(BETA, 0.3819660112501051, places=15)

    def test_vectors(self) -> None:
        for v in VECTORS["canonical_c_positive"]:
            self.assertAlmostEqual(
                canonical_c_positive(*v["input"]), v["expected"], places=12, msg=str(v)
            )


class DomainInvalid(unittest.TestCase):
    def test_positive_domain(self) -> None:
        bad_cases: list[tuple[Any, Any, Any]] = [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (-1, 1, 1),
            (float("nan"), 1, 1),
            (1, float("inf"), 1),
            ("1", 1, 1),
            (True, 1, 1),
            (None, 1, 1),
        ]
        for bad in bad_cases:
            with self.assertRaises(DomainError, msg=str(bad)):
                canonical_c_positive(*bad)

    def test_named_layer_semantics_differ(self) -> None:
        self.assertEqual(canonical_c_zero_extension(0, 1, 1), 0.0)
        self.assertIsNone(canonical_c_or_none(0, 1, 1))
        with self.assertRaises(DomainError):
            canonical_c_zero_extension(-1, 1, 1)
        with self.assertRaises(DomainError):
            canonical_c_positive(0, 1, 1)

    def test_overflow_named_not_inf(self) -> None:
        with self.assertRaises(OverflowError):
            canonical_c_positive(1e308, 1e308, 1e308)


class DegreeRatio(unittest.TestCase):
    def test_degree_two_ratio_49(self) -> None:
        ratio = canonical_c_positive(7, 14, 21) / canonical_c_positive(1, 2, 3)
        self.assertAlmostEqual(ratio, 49.0, places=10)

    def test_ab_joint_degree_one(self) -> None:
        ratio = canonical_c_positive(3, 10, 20) / canonical_c_positive(3, 2, 4)
        self.assertAlmostEqual(ratio, 5.0, places=10)

    def test_monotonic(self) -> None:
        base = canonical_c_positive(1, 1, 1)
        self.assertGreater(canonical_c_positive(2, 1, 1), base)
        self.assertGreater(canonical_c_positive(1, 2, 1), base)
        self.assertGreater(canonical_c_positive(1, 1, 2), base)


class StabilizedVisibility(unittest.TestCase):
    def test_threshold_discontinuity_named(self) -> None:
        self.assertEqual(stabilized_c(0.299999, 0.299999, 0.299999), 0.0)
        self.assertAlmostEqual(stabilized_c(0.3, 0.3, 0.3), 0.09, places=12)

    def test_clamp_huge_ints(self) -> None:
        self.assertEqual(stabilized_c(10**400, 1, 1), 1.0)
        self.assertEqual(stabilized_c(-(10**400), 1, 1), 0.0)

    def test_clamp_not_canonical(self) -> None:
        self.assertAlmostEqual(stabilized_c(5, 5, 5), 1.0, places=12)
        self.assertNotAlmostEqual(canonical_c_positive(5, 5, 5), 1.0)

    def test_visibility_boundary_convention(self) -> None:
        self.assertEqual(visibility_boundary(1, 0, 1), 0.0)
        self.assertEqual(visibility_boundary(1, 0, 0), 0.0)  # 0/0 convention
        with self.assertRaises(DomainError):
            visibility_boundary(2, 1, 1)


class RsiStable(unittest.TestCase):
    def test_verified_formula(self) -> None:
        self.assertAlmostEqual(
            rsi_update(1.0, 4.0, verified=True), 2.3555565666607183, places=12
        )

    def test_unverified_freezes_exactly(self) -> None:
        self.assertEqual(rsi_update(3.25, 999.0, verified=False), 3.25)
        self.assertEqual(rsi_update(2**53 + 1, 1, verified=False), 2**53 + 1)

    def test_log_domain_extremes(self) -> None:
        big = rsi_update(1e300, 1e300, verified=True)
        self.assertTrue(math.isfinite(big))
        small = rsi_update(1e-300, 1e-300, verified=True)
        self.assertGreater(small, 0.0)

    def test_invalid(self) -> None:
        with self.assertRaises(DomainError):
            rsi_update(0, 1, verified=True)
        with self.assertRaises(DomainError):
            rsi_update(1, -1, verified=True)


class BrainSocket(unittest.TestCase):
    def env(self, cap: str) -> BrainEnvelope:
        return BrainEnvelope(cap, "0" * 64, "test-destination")

    def test_absent_not_implemented(self) -> None:
        r = brain_socket_think(self.env("garvis_governed_reasoning"))
        self.assertEqual(r.outcome, BrainOutcome.NOT_IMPLEMENTED)
        self.assertEqual(r.brain, "ABSENT")
        self.assertIsNone(r.output)

    def test_unknown_refused_no_canned_cognition(self) -> None:
        r = brain_socket_think(self.env("telepathy"))
        self.assertEqual(r.outcome, BrainOutcome.REFUSED)
        self.assertIsNone(r.output)


if __name__ == "__main__":
    unittest.main()
