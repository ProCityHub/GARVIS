import unittest
import json
import tempfile
from pathlib import Path
from garvis.directive666_runtime import simulate
from garvis.directive666_ledger import Ledger, STAGES
from garvis.prime_oab_reciprocal import PHASE_NAMES

class IntegrationTests(unittest.TestCase):
    def test_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'ledger.db'
            ledger = Ledger(path)
            result = simulate(2, 2, 2, 1, ledger=ledger, cycle='a')
            ledger.close()
            ledger = Ledger(path)
            try:
                rows = ledger.records('a')
                self.assertEqual(tuple(r[1] for r in rows), STAGES)
                payloads = [json.loads(r[2]) for r in rows]
                self.assertEqual(tuple(p['phase'] for row in payloads for p in row.get('cognitive', [])), PHASE_NAMES)
                self.assertEqual(payloads[-1]['next_state'], 1)
                self.assertFalse(payloads[-1]['empirical_verified'])
                self.assertTrue(all(not p['routing']['execution_authorized'] for p in payloads))
                with self.assertRaises(ValueError):
                    simulate(2, 2, 2, 1, ledger=ledger, cycle='a')
                self.assertEqual(ledger.records('a'), rows)
                self.assertEqual(tuple(p['phase'] for p in result['cognitive_phases']), PHASE_NAMES)
            finally:
                ledger.close()
    def test_invalid_input(self):
        result = simulate(0, 2, 2)
        self.assertEqual(result['cognitive_phases'][5]['payload']['goal'], 'REQUEST_VALID_INPUT')
        self.assertIsNone(result['records'][-1]['payload']['next_state'])
    def test_prediction(self):
        result = simulate(2, 2, 2, 3)
        self.assertAlmostEqual(result['records'][1]['payload']['coherence'], 4)
        self.assertEqual(result['records'][-1]['payload']['next_state'], 3)
    def test_missing_cycle(self):
        with self.assertRaises(ValueError):
            simulate(2, 2, 2, cycle='a')
