"""Filtration / ambiguous-recovery tests (native GARVIS, one engine)."""

from __future__ import annotations

import unittest

from garvis.filtration import (
    Colour,
    Interaction,
    choose_question,
    classify_filtration,
    interaction_partition,
    passes_wall,
    recover,
)


class TestColourFiltration(unittest.TestCase):
    def test_partition_is_6_18_6_6(self):
        self.assertEqual(
            interaction_partition(),
            {
                Interaction.MATCH: 6,
                Interaction.OVERLAP: 18,
                Interaction.REBOUND: 6,
                Interaction.UNDEFINED: 6,
            },
        )

    def test_match_and_undefined_primaries(self):
        for colour in Colour:
            self.assertIs(classify_filtration(colour, colour), Interaction.MATCH)
        primaries = [Colour.RED, Colour.BLUE, Colour.YELLOW]
        for signal in primaries:
            for wall in primaries:
                if signal is not wall:
                    self.assertIs(
                        classify_filtration(signal, wall), Interaction.UNDEFINED
                    )
                    self.assertIsNone(passes_wall(signal, wall))

    def test_overlap_and_rebound(self):
        self.assertIs(
            classify_filtration(Colour.RED, Colour.ORANGE), Interaction.OVERLAP
        )
        self.assertTrue(passes_wall(Colour.RED, Colour.ORANGE))
        # Complements rebound: Red/Green, Blue/Orange, Yellow/Purple.
        for signal, wall in [
            (Colour.RED, Colour.GREEN),
            (Colour.BLUE, Colour.ORANGE),
            (Colour.YELLOW, Colour.PURPLE),
        ]:
            self.assertIs(classify_filtration(signal, wall), Interaction.REBOUND)
            self.assertFalse(passes_wall(signal, wall))
            self.assertIs(classify_filtration(wall, signal), Interaction.REBOUND)


class TestAmbiguousRecovery(unittest.TestCase):
    def test_recovery_keeps_set_not_guess(self):
        result = recover(range(10), lambda n: n % 3 == 0)
        self.assertEqual(result.candidates, (0, 3, 6, 9))
        self.assertTrue(result.ambiguous)
        self.assertFalse(result.exact)

    def test_exact_and_empty(self):
        self.assertTrue(recover([7], lambda n: True).exact)
        empty = recover([7], lambda n: False)
        self.assertTrue(empty.empty)
        self.assertFalse(empty.ambiguous)

    def test_choose_question_maximises_smaller_side(self):
        questions = {
            "even": lambda n: n % 2 == 0,
            "small": lambda n: n < 2,
            "never": lambda n: False,
        }
        self.assertEqual(choose_question(range(8), questions), "even")

    def test_choose_question_none_when_no_split(self):
        self.assertIsNone(choose_question([1], {"q": lambda n: True}))
        self.assertIsNone(choose_question(range(4), {"q": lambda n: True}))


if __name__ == "__main__":
    unittest.main()
