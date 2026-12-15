"""Regression checks for GARVIS evidence integrity replacement.

The tests use only isolated temporary ledgers; no network or runtime memory.
"""

import json
import sys
import unittest
from importlib import util
from pathlib import Path
from tempfile import TemporaryDirectory

ADAPTER = Path(__file__).resolve().parents[2] / "ci-fix-bot" / "garvis_brain_adapter.py"
spec = util.spec_from_file_location("garvis_brain_adapter_tested", ADAPTER)
assert spec is not None and spec.loader is not None
module = util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
BrainAdapter = module.BrainAdapter


class EvidenceIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @property
    def ledger(self):
        return self.root / ".garvis" / "brain-ledger.json"

    def read_record(self):
        return json.loads(self.ledger.read_text())

    def save_record(self, record):
        self.ledger.write_text(json.dumps(record))

    def committed_cycle(self):
        brain = BrainAdapter("test", self.root)
        brain.predict("case", 1.0, 0.9)
        result = brain.observe("case", 0.0, phase=0.0)
        self.assertEqual(result.verdict, "FALSIFIED")
        return self.read_record()

    def test_invalid_phase_does_not_consume_prediction(self):
        brain = BrainAdapter("test", self.root)
        brain.predict("case", 0.5, 0.8)
        before = self.ledger.read_bytes()
        for invalid in (float("nan"), float("inf"), -float("inf"), True, "0"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "phase"):
                    brain.observe("case", 0.4, phase=invalid)
                self.assertEqual(self.ledger.read_bytes(), before)

    def test_missing_prediction_rejected(self):
        with self.assertRaisesRegex(ValueError, "NO_RESONANT_ESTIMATE"):
            BrainAdapter("test", self.root).observe("case", 0.0)

    def test_duplicate_prediction_rejected(self):
        brain = BrainAdapter("test", self.root)
        brain.predict("case", 0.5, 0.8)
        with self.assertRaisesRegex(ValueError, "already exists"):
            brain.predict("case", 0.2, 0.8)

    def test_completed_prediction_cannot_be_rewritten(self):
        self.committed_cycle()
        with self.assertRaisesRegex(ValueError, "already completed"):
            BrainAdapter("test", self.root).predict("case", 1.0, 0.9)

    def test_tampered_historical_evidence_fails_closed(self):
        def remove_prediction(r):
            r["agents"]["test"]["observations"][0]["frozen_prediction"].pop("predicted")

        def remove_observed(r):
            r["agents"]["test"]["observations"][0]["raw_observation"].pop("observed")

        def change_error(r):
            r["agents"]["test"]["observations"][0]["prediction_error"] = 0.0

        def change_verdict(r):
            r["agents"]["test"]["observations"][0]["verdict"] = "CONFIRMED"

        def invalid_phase(r):
            r["agents"]["test"]["observations"][0]["raw_observation"]["phase"] = "bad"

        def invalid_time(r):
            r["agents"]["test"]["observations"][0]["raw_observation"]["timestamp"] = 0

        def wrong_count(r):
            r["agents"]["test"]["falsified"] = 0

        for tamper in (
            remove_prediction, remove_observed, change_error, change_verdict,
            invalid_phase, invalid_time, wrong_count,
        ):
            with self.subTest(tamper=tamper.__name__):
                record = self.committed_cycle() if not self.ledger.exists() else self.read_record()
                tamper(record)
                self.save_record(record)
                original = self.ledger.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "original preserved"):
                    BrainAdapter("test", self.root)
                self.assertEqual(self.ledger.read_bytes(), original)
                self.ledger.unlink()

    def test_distinct_frozen_prediction_and_raw_observation(self):
        record = self.committed_cycle()
        entry = record["agents"]["test"]["observations"][0]
        self.assertEqual(entry["frozen_prediction"]["predicted"], 1.0)
        self.assertEqual(entry["raw_observation"]["observed"], 0.0)
        self.assertEqual(entry["prediction_error"], -1.0)
        self.assertEqual(record["total_falsified"], 1)

    def test_unresolved_intent_blocks_further_changes(self):
        brain = BrainAdapter("test", self.root)
        brain.predict("case", 0.5, 0.8)
        self.ledger.with_suffix(".pending").write_text('{"state":"UNRESOLVED"}')
        with self.assertRaisesRegex(RuntimeError, "reconciliation required"):
            brain.observe("case", 0.3)


if __name__ == "__main__":
    unittest.main()
