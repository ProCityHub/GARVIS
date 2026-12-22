import ast
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from importlib import import_module
from pathlib import Path

ROOT = Path(sys.argv.pop(1)).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
EpisodeFiler = import_module("garvis.episodes.filer").EpisodeFiler
MemoryStore = import_module("garvis.memory_lifecycle").MemoryStore
runtime_module = import_module("genesis_mathematical_runtime_136")
PersistentCognition = runtime_module.PersistentCognition
encode, sha = runtime_module.encode, runtime_module.sha
policy = import_module("genesis_shared_runtime_120")


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def test_replay(self):
        f = EpisodeFiler(self.d / "episodes")
        store = MemoryStore(self.d / "m.db")
        self.addCleanup(store.connection.close)
        kw = {"source": "test", "source_time": None, "units": "1", "producing_component": "fixture"}
        for name in ["raw_pre", "predict", "act", "raw_post", "diff"]:
            last = getattr(f, "append_" + name)("c1", body={"v": 1}, **kw)
        f.append_verify("c1", outcome="AMBIGUOUS", body={}, **kw)
        with self.assertRaises(ValueError):
            store.remember_episode(f, "c1")
        f.append_learn("c1", previous=None, coherence=None, claim=None, memory_ref="fixture", **kw)
        store.remember_episode(f, "c1")
        originals = f.committed_records("c1")
        f.append_correction("c1", "DIFF", corrects=last["record_id"], body={"v": 2}, **kw)
        f = EpisodeFiler(self.d / "episodes")
        self.assertEqual(f.latest_committed_stage("c1"), "LEARN")
        one = store.remember_episode(f, "c1")
        two = store.remember_episode(f, " c1 ")
        self.assertEqual(one.content, two.content)
        old = json.loads(one.content)
        old["outcome"] = old.pop("assessment_outcome")
        raw = json.dumps(old, sort_keys=True, separators=(",", ":"))
        from garvis.memory_lifecycle import _digest

        with store.connection as db:
            db.execute(
                "update memories set content=?,content_hash=? where id=?",
                (raw, _digest(raw), one.id),
            )
        new = store.remember_episode(f, "c1")
        self.assertEqual((new.id, new.content), (one.id, one.content))
        self.assertEqual(
            db.execute(
                "select previous_content from episode_receipt_history where memory_id=?", (one.id,)
            ).fetchone()[0],
            raw,
        )
        self.assertIn(
            "idx_native_receipt_lookup", [r[1] for r in db.execute("pragma index_list(memories)")]
        )
        self.assertEqual(originals, f.committed_records("c1")[:7])

    def test_pending(self):
        runtime_module.DATABASE = self.d / "db"
        runtime = object.__new__(PersistentCognition)
        code = ast.parse((ROOT / "genesis_cognitive_runtime_121.py").read_text())
        schema = next(
            x.value
            for x in ast.walk(code)
            if isinstance(x, ast.Constant)
            and isinstance(x.value, str)
            and "CREATE TABLE predictions" in x.value
        )
        with closing(sqlite3.connect(runtime_module.DATABASE)) as db:
            db.executescript(schema)
            raw = encode(
                [
                    {
                        "stage": "RAW_PRE",
                        "payload": {
                            "organ": "cube",
                            "creator": "Adrien D. Thomas",
                            "constitutional_check": True,
                        },
                    },
                    {"stage": "PREDICT", "payload": {"expected": 8}},
                ]
            )
            db.execute("insert into predictions values(?,?,?)", ("abc", raw, sha(raw)))
            db.commit()
            with self.assertRaisesRegex(RuntimeError, "Unresolved"):
                runtime.beat("constitution")
            with self.assertRaises(ValueError):
                runtime.retire_interrupted("abc", "wrong")
            self.assertEqual(runtime.inspect()["pending"], [("abc",)])
            runtime.retire_interrupted("abc", sha(raw))
            self.assertEqual(runtime.inspect()["pending"], [])
            self.assertEqual(db.execute("select payload from predictions").fetchone()[0], raw)
            self.assertEqual(runtime.inspect()["counts"]["accepted"], 0)
            with self.assertRaises(ValueError):
                runtime.retire_interrupted("abc", sha(raw))
            runtime.constitution_check = lambda: False
            with self.assertRaises(PermissionError):
                runtime.beat("constitution")

    def test_policy(self):
        path = "PCH-LATTICE-SOVEREIGNTY-001.json"
        policy.ROOT = self.d
        source = (ROOT / path).read_bytes()
        (self.d / path).write_bytes(source)
        policy.governance()
        (self.d / path).write_bytes(source + b" ")
        with self.assertRaises((AssertionError, ValueError)):
            policy.governance()


unittest.main()
