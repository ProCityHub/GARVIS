"""Synthetic native heartbeat integration tests; no empirical verification."""
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from garvis.directive666_runtime import simulate
from garvis.directive666_ledger import Ledger, STAGES

class RuntimeTests(unittest.TestCase):
    def test_persistent_cycle(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'ledger.db'
            ledger = Ledger(path)
            result = simulate(2, 2, 2, 1, ledger=ledger, cycle='a')
            ledger.close()
            ledger = Ledger(path)
            try:
                rows = ledger.records('a')
                self.assertEqual(tuple(r[1] for r in rows), STAGES)
                for row in rows:
                    self.assertEqual(sha256(row[2].encode()).hexdigest(), row[3])
                    self.assertEqual(json.loads(row[2])['scope'], 'SYNTHETIC')
                self.assertEqual(json.loads(rows[-1][2])['next_state'], 1)
                self.assertEqual(json.loads(rows[-1][2])['status'], 'AMBIGUOUS')
                self.assertAlmostEqual(json.loads(rows[1][2])['coherence'], 4)
                self.assertEqual(json.loads(rows[0][2])['previous'], 1)
                with self.assertRaises(ValueError):
                    simulate(2, 2, 2, 1, ledger=ledger, cycle='a')
                self.assertEqual(ledger.records('a'), rows)
                self.assertLessEqual(sum(r['stage_ns'] for r in result['records']), result['total_ns'])
            finally:
                ledger.close()

    def test_partial_cycle_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = Ledger(Path(root) / 'ledger.db')
            try:
                ledger.append('a', 'RAW_PRE', {'original': True})
                before = ledger.records('a')
                with self.assertRaises(ValueError):
                    simulate(2, 2, 2, 1, ledger=ledger, cycle='a')
                self.assertEqual(ledger.records('a'), before)
            finally:
                ledger.close()

    def test_no_invented_state(self):
        result = simulate(0, 2, 2)
        self.assertIsNone(result['records'][1]['payload']['coherence'])
        self.assertIsNone(result['records'][-1]['payload']['next_state'])

    def test_missing_cycle(self):
        with self.assertRaises(ValueError):
            simulate(2, 2, 2, cycle='a')
