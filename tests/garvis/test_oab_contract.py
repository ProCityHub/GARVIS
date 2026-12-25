"""OAB contract: canonical C, path identity, B never chosen silently."""

from __future__ import annotations

import unittest
from typing import Any

from garvis.oab_contract import OABRecord, attach_oab


def record(**overrides: Any) -> OABRecord:
    kwargs: dict[str, Any] = {
        "observer": 2.0,
        "actor": 2.0,
        "bridge_value": 2.0,
        "source": "test",
        "observed_at": "2026-12-25T00:00:00Z",
    }
    kwargs.update(overrides)
    return OABRecord(**kwargs)


class TestOABContract(unittest.TestCase):
    def test_diagonal_coherence_is_k_squared(self):
        self.assertAlmostEqual(record().coherence, 4.0)

    def test_b_label_defaults_unresolved(self):
        self.assertEqual(record().b_label, "unresolved")
        self.assertEqual(record(b_label="Bridge").b_label, "Bridge")
        with self.assertRaises(ValueError):
            record(b_label="Banana")

    def test_path_identity_kept_separate_from_convergence(self):
        forward = record(path=("O", "A", "B"))
        rotated = record(path=("A", "B", "O"))
        self.assertAlmostEqual(forward.coherence, rotated.coherence)
        self.assertNotEqual(forward.path, rotated.path)
        with self.assertRaises(ValueError):
            record(path=("O", "O", "B"))

    def test_positive_domain_and_provenance_required(self):
        for bad in ({"observer": 0.0}, {"actor": -1.0}, {"source": " "}):
            with self.assertRaises(ValueError):
                record(**bad)

    def test_attach_oab_copies_metadata(self):
        base: dict[str, object] = {"beat": 7}
        merged: dict[str, Any] = attach_oab(base, record())
        self.assertEqual(base, {"beat": 7})
        self.assertEqual(merged["beat"], 7)
        self.assertEqual(merged["oab"]["path"], ["O", "A", "B"])


if __name__ == "__main__":
    unittest.main()
