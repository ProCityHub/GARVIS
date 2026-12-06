import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import garvis
from garvis.directive666_ledger import Ledger, STAGES


class NativeTransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'ledger.db'
        self.envelope = {'request_id': 'native-1', 'requested_capability': 'SYNTHETIC_OAB',
                         'inputs': {'observer': 2, 'actor': 2, 'bridge': 2}}

    def invoke(self, raw):
        run = subprocess.run([sys.executable, '-E', '-S', '-m', 'garvis.directive666_cli',
                              '--ledger', str(self.path)], input=raw, capture_output=True,
                             timeout=10, cwd=Path(garvis.__file__).resolve().parent.parent)
        self.assertTrue(run.stdout, run.stderr.decode(errors="replace"))
        return run.returncode, json.loads(run.stdout)

    def test_native(self):
        code, reply = self.invoke(json.dumps(self.envelope).encode())
        self.assertEqual(code, 0)
        self.assertFalse(reply['execution_authorized'])
        ledger = Ledger(self.path)
        try:
            self.assertEqual(tuple(r[1] for r in ledger.records('native-1')), STAGES)
        finally:
            ledger.close()

    def test_duplicate(self):
        raw = json.dumps(self.envelope).encode()
        self.assertEqual(self.invoke(raw)[0], 0)
        self.assertEqual(self.invoke(raw)[0], 1)

    def test_malformed(self):
        self.assertEqual(self.invoke(b'{')[0], 1)

    def test_oversize(self):
        self.assertEqual(self.invoke(b' ' * 65537)[0], 1)

    def test_authority(self):
        self.envelope['execution_authorized'] = True
        code, reply = self.invoke(json.dumps(self.envelope).encode())
        self.assertEqual(code, 1)
        self.assertFalse(reply['execution_authorized'])
