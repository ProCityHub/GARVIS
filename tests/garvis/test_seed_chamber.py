"""Seedling addressing arithmetic: 36 chambers, weight 666."""

from __future__ import annotations

import unittest

from garvis.seed_chamber import (
    AGGREGATE_WEIGHT,
    OUTER_CHAMBERS,
    SEED_ADDRESS,
    Chamber,
    Direction,
    all_chambers,
    chamber_by_weight,
)


class TestSeedChamber(unittest.TestCase):
    def test_counts_and_aggregate_weight(self):
        chambers = all_chambers()
        self.assertEqual(len(chambers), 36)
        self.assertEqual(OUTER_CHAMBERS, 36)
        self.assertEqual(sum(c.weight for c in chambers), 666)
        self.assertEqual(AGGREGATE_WEIGHT, 666)
        self.assertEqual(SEED_ADDRESS, 0.0)

    def test_weights_unique_1_to_36(self):
        self.assertEqual(
            sorted(c.weight for c in all_chambers()), list(range(1, 37))
        )

    def test_weight_roundtrip(self):
        for chamber in all_chambers():
            self.assertEqual(chamber_by_weight(chamber.weight), chamber)

    def test_invalid_addresses_rejected(self):
        with self.assertRaises(ValueError):
            Chamber(Direction.D1, 0)
        with self.assertRaises(ValueError):
            Chamber(Direction.D1, 7)
        with self.assertRaises(ValueError):
            chamber_by_weight(0)
        with self.assertRaises(ValueError):
            chamber_by_weight(37)


if __name__ == "__main__":
    unittest.main()
