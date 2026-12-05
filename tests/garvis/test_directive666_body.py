import tempfile
import unittest
from pathlib import Path
from garvis.directive666_body import think
from garvis.directive666_ledger import Ledger, STAGES

class BodyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Ledger(Path(self.tmp.name) / 'body.db')
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.ledger.close)
        self.envelope = {'request_id': 'body-1', 'requested_capability': 'SYNTHETIC_OAB', 'inputs': {'observer': 2, 'actor': 2, 'bridge': 2}}
    def test_native(self):
        result = think(self.envelope, ledger=self.ledger)
        self.assertEqual(result['status'], 'OK')
        self.assertFalse(result['execution_authorized'])
        self.assertEqual(tuple(r[1] for r in self.ledger.records('body-1')), STAGES)
        self.assertIsNone(result['output']['records'][-1]['payload']['next_state'])
    def test_unsupported(self):
        self.envelope['requested_capability'] = 'HAND'
        self.assertEqual(think(self.envelope, ledger=self.ledger)['status'], 'NOT_IMPLEMENTED')
        self.assertEqual(self.ledger.records('body-1'), [])
    def test_extra_authority(self):
        self.envelope['execution_authorized'] = True
        self.assertEqual(think(self.envelope, ledger=self.ledger)['status'], 'REFUSED')
    def test_invalid(self):
        self.envelope['inputs']['actor'] = float('nan')
        self.assertEqual(think(self.envelope, ledger=self.ledger)['status'], 'REFUSED')
    def test_duplicate(self):
        think(self.envelope, ledger=self.ledger)
        before = self.ledger.records('body-1')
        with self.assertRaises(ValueError):
            think(self.envelope, ledger=self.ledger)
        self.assertEqual(self.ledger.records('body-1'), before)
    def test_missing_ledger(self):
        self.assertEqual(think(self.envelope, ledger=None)['status'], 'REFUSED')
