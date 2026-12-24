"""Synthetic interruptions for Adrien D. Thomas's Genesis X runtime."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
import genesis_mathematical_runtime_136 as m


class Guards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        m.DATABASE = Path(tmp.name) / "synthetic.db"
        self.runtime = object.__new__(m.PersistentCognition)
        self.db = sqlite3.connect(m.DATABASE)
        self.addCleanup(self.db.close)
        self.db.executescript("""
        CREATE TABLE predictions(id TEXT PRIMARY KEY,payload TEXT,sha256 TEXT);
        CREATE TABLE results(id TEXT PRIMARY KEY,payload TEXT,sha256 TEXT);
        CREATE TABLE accepted(id TEXT PRIMARY KEY,native_cycle_id TEXT);
        """)

    def pending(self, organ="period", creator="Adrien D. Thomas", prediction=None):
        raw = m.encode(
            [
                {
                    "stage": "RAW_PRE",
                    "payload": {"organ": organ, "creator": creator, "constitutional_check": True},
                },
                {
                    "stage": "PREDICT",
                    "payload": {"expected": "1/440"} if prediction is None else prediction,
                },
            ]
        )
        self.db.execute("INSERT INTO predictions VALUES(?,?,?)", ("p", raw, m.sha(raw)))
        self.db.commit()
        return m.sha(raw)

    def reject(self, digest):
        with self.assertRaises((ValueError, RuntimeError)):
            self.runtime.retire_interrupted("p", digest)
        self.assertEqual(self.db.execute("SELECT count(*) FROM results").fetchone()[0], 0)

    def test_unknown_operation(self):
        self.reject(self.pending("external"))

    def test_unknown_creator(self):
        self.reject(self.pending(creator="other"))

    def test_empty_prediction(self):
        self.reject(self.pending(prediction={}))

    def test_stale_snapshot(self):
        digest = self.pending()
        inspect = self.runtime.inspect

        def intervening_write():
            snapshot = inspect()
            self.db.execute("INSERT INTO predictions VALUES('q','[]','wrong')")
            self.db.commit()
            return snapshot

        self.runtime.inspect = intervening_write
        self.reject(digest)

    def test_writer_busy(self):
        digest = self.pending()
        self.db.execute("BEGIN IMMEDIATE")
        with self.assertRaises(sqlite3.OperationalError):
            self.runtime.retire_interrupted("p", digest)
        self.db.rollback()
        self.assertEqual(self.runtime.inspect()["pending"], [("p",)])
        self.runtime.retire_interrupted("p", digest)
        row = json.loads(self.db.execute("SELECT payload FROM results").fetchone()[0])
        self.assertEqual(row["status"], "AMBIGUOUS")
        self.assertIsNone(row["native_receipt"])
        self.assertEqual(self.runtime.inspect()["counts"]["accepted"], 0)


unittest.main(verbosity=2)
