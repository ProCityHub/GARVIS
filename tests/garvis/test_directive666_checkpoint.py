"""Synthetic tests of checkpoint persistence, not empirical Lattice Law evidence."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from garvis.directive666_checkpoint import CheckpointStore


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.legacy = self.root / 'heartbeat_state.json'
        self.path = self.root / 'heartbeat_checkpoint.sqlite3'

    def tearDown(self):
        self.tmp.cleanup()

    def open(self, initial=None):
        return CheckpointStore(self.path, self.legacy, initial)

    def test_migration_preserves_original(self):
        raw = b'{"article_xix_rsi":2,"brain_result_rowid":4}\n'
        self.legacy.write_bytes(raw)
        store = self.open()
        self.assertEqual(store.read(), json.loads(raw))
        store.save({'article_xix_rsi': 3, 'brain_result_rowid': 5})
        self.assertEqual(self.legacy.read_bytes(), raw)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute('SELECT raw FROM legacy_checkpoint').fetchone()[0], raw)
        self.assertEqual(self.open().read()['article_xix_rsi'], 3)

    def test_initial_seed(self):
        self.assertEqual(self.open(2).read()['article_xix_rsi'], 2)
        with self.assertRaises(ValueError): self.open(3)

    def test_no_invented_initial(self):
        self.assertIsNone(self.open().read().get('article_xix_rsi'))

    def test_bad_legacy_fails_closed(self):
        self.legacy.write_text('{bad json')
        with self.assertRaises(ValueError): self.open()
        self.assertEqual(self.legacy.read_text(), '{bad json')

    def test_stale_writer(self):
        first = self.open(2)
        second = self.open()
        first.save({'article_xix_rsi': 3, 'brain_result_rowid': 1})
        with self.assertRaises(ValueError): second.save({'article_xix_rsi': 4, 'brain_result_rowid': 2})
        self.assertEqual(self.open().read()['article_xix_rsi'], 3)

    def test_same_cursor_and_regression(self):
        store = self.open(2)
        store.save({'article_xix_rsi': 3, 'brain_result_rowid': 2})
        for cursor in (1, 2):
            with self.assertRaises(ValueError): store.save({'article_xix_rsi': 4, 'brain_result_rowid': cursor})
        self.assertEqual(store.read()['article_xix_rsi'], 3)

    def test_rollback(self):
        store = self.open(2)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TRIGGER fail_save BEFORE INSERT ON checkpoints BEGIN SELECT RAISE(ABORT,'fixture'); END")
        with self.assertRaises(sqlite3.IntegrityError): store.save({'article_xix_rsi': 3, 'brain_result_rowid': 1})
        self.assertEqual(self.open().read()['article_xix_rsi'], 2)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM checkpoints').fetchone()[0], 1)

    def test_integrity(self):
        self.open(2)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE checkpoints SET digest='incorrect'")
        with self.assertRaises(ValueError): self.open()

    def test_legacy_never_overrides_sqlite(self):
        self.legacy.write_text('{"article_xix_rsi":2}')
        self.open()
        self.legacy.write_text('{"article_xix_rsi":99}')
        self.assertEqual(self.open().read()['article_xix_rsi'], 2)


if __name__ == '__main__':
    unittest.main()
