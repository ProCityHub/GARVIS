"""Synthetic model-store regressions; no empirical evidence."""
import tempfile
import unittest
from pathlib import Path
from garvis.directive666_store import ModelStore
from garvis.directive666_math import ALPHA

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/'state.db'
        self.store = ModelStore(self.path, 1)
    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()
    def test_update(self):
        self.assertAlmostEqual(self.store.apply('a',1,(2,2,2),'VERIFIED')['next_state'],4**ALPHA)
    def test_hold(self):
        for i,status in enumerate(('FAILED','AMBIGUOUS')):
            self.assertEqual(self.store.apply(str(i),1,(2,2,2),status)['next_state'],1)
    def test_invalid(self):
        self.assertEqual(self.store.apply('a',1,(0,2,2),'VERIFIED')['next_state'],1)
    def test_restart_duplicate(self):
        value = self.store.apply('a',1,(2,2,2),'VERIFIED')['next_state']
        self.store.close()
        self.store = ModelStore(self.path)
        self.assertEqual(self.store.state(),value)
        with self.assertRaises(ValueError): self.store.apply('a',value,(2,2,2),'VERIFIED')
    def test_stale(self):
        with self.assertRaises(ValueError): self.store.apply('a',2,(2,2,2),'VERIFIED')
        self.assertEqual(self.store.state(),1)
    def test_rollback(self):
        self.store.db.execute("CREATE TRIGGER fail_update BEFORE UPDATE ON model_state BEGIN SELECT RAISE(ABORT,'test'); END")
        self.store.db.commit()
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError): self.store.apply('a',1,(2,2,2),'VERIFIED')
        self.assertEqual(self.store.state(),1)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM model_cycles').fetchone()[0],0)
