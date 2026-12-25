"""Memory precedence: unverified writes never advance echo/RSI."""

from __future__ import annotations

import unittest

from garvis.memory_precedence import Verdict, decide_memory_write


class TestMemoryPrecedence(unittest.TestCase):
    def test_verified_writes_echo_and_advances_rsi(self):
        decision = decide_memory_write(Verdict.VERIFIED, r_before=1.0, coherence=4.0)
        self.assertTrue(decision.write_evidence_ledger)
        self.assertTrue(decision.write_echo_memory)
        self.assertTrue(decision.advance_rsi)
        self.assertNotEqual(decision.r_after, decision.r_before)

    def test_failed_preserves_r_and_keeps_candidate_in_ledger(self):
        decision = decide_memory_write("FAILED", r_before=2.0, coherence=4.0)
        self.assertTrue(decision.write_evidence_ledger)
        self.assertFalse(decision.write_echo_memory)
        self.assertFalse(decision.advance_rsi)
        self.assertEqual(decision.r_after, 2.0)
        self.assertIsNotNone(decision.candidate)

    def test_ambiguous_preserves_r(self):
        decision = decide_memory_write("AMBIGUOUS", r_before=2.0, coherence=4.0)
        self.assertFalse(decision.write_echo_memory)
        self.assertEqual(decision.r_after, 2.0)

    def test_verified_without_coherence_does_not_advance(self):
        decision = decide_memory_write("VERIFIED", r_before=2.0, coherence=None)
        self.assertTrue(decision.write_evidence_ledger)
        self.assertFalse(decision.write_echo_memory)
        self.assertFalse(decision.advance_rsi)
        self.assertEqual(decision.r_after, 2.0)

    def test_unknown_verdict_rejected(self):
        with self.assertRaises(ValueError):
            decide_memory_write("MAYBE", r_before=1.0, coherence=1.0)


if __name__ == "__main__":
    unittest.main()
