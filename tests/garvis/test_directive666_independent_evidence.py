"""Local synthetic fixtures only; no hardware or empirical-law claim."""
import base64
import hashlib
import hmac
import json
import math
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from garvis.directive666_independent_evidence import EvidencePath
from garvis.directive666_evidence_organs import DOMAIN, skeletal
from garvis.directive666_math import coherence, next_rsi
from garvis.directive666_organs import STAGES
from garvis.directive666_ledger import Ledger
from garvis.directive666_runtime import simulate

# Deliberately public fixture keys, not credentials and not suitable for deployment.
OBSERVER = b"test-observer-not-a-real-secret-0001"
REVIEWER = b"test-reviewer-not-a-real-secret-0002"


def sign(key, purpose, packet):
    return hmac.new(key, DOMAIN + purpose.encode("ascii") + b"\x00" + skeletal(packet), hashlib.sha256).hexdigest()


class IndependentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "evidence.db"
        self.ep = self.open_path()
        self.addCleanup(lambda: self.ep.close())
        self.ep.initialize("stream", 1.0, source="explicit test fixture seed")
        self.contract = {"target": "coherence", "unit": "fixture-unit", "method": "read fixture",
                         "conditions": {"kind": "software-fixture"}, "absolute_tolerance": 0.01,
                         "source": "observer", "reviewer": "reviewer"}

    def open_path(self, policy="test-policy", scope="TEST_FIXTURE"):
        return EvidencePath(self.path, observer_keys={"observer": OBSERVER},
                            reviewer_keys={"reviewer": REVIEWER}, trust_policy_id=policy, scope=scope)

    def start(self, cycle="c"):
        self.ep.start(cycle, stream="stream", observer=2, actor=2, bridge=2, contract=self.contract)
        self.ep.request_observation(cycle)

    def raw(self, value=4.0, **overrides):
        return skeletal({"target": "coherence", "unit": "fixture-unit", "method": "read fixture",
                         "conditions": {"kind": "software-fixture"}, "value": value, **overrides})

    def observe(self, cycle="c", raw=None, captured=None, key=OBSERVER):
        if raw is None:
            raw = self.raw()
        if captured is None:
            captured = time.time_ns()
        packet = self.ep.observation_packet(cycle, raw, captured)
        return self.ep.observe(cycle, raw, captured, sign(key, "OBSERVATION", packet))

    def finish(self, cycle="c", decision="ACCEPT", key=REVIEWER, reviewed=None):
        if reviewed is None:
            reviewed = time.time_ns()
        reason = "explicit test-fixture review"
        packet = self.ep.review_packet(cycle, decision, reason, reviewed)
        return self.ep.verify_and_learn(cycle, decision, reason, reviewed, sign(key, "REVIEW", packet))

    def assert_held(self, result, status):
        self.assertEqual(result["status"], status)
        self.assertEqual(result["before"], result["after"])
        self.assertFalse(result["lattice_law_validated"])
        self.assertFalse(result["execution_authorized"])

    def test_verified_fixture_full_cycle_and_actual_file_read(self):
        self.start()
        raw_path = Path(self.tmp.name) / "observation.json"
        raw_path.write_bytes(self.raw())  # Independent fixture, not a scientific experiment.
        observed = raw_path.read_bytes()
        self.observe(raw=observed)
        result = self.finish()
        self.assertEqual(result["status"], "VERIFIED")
        self.assertEqual(result["after"]["version"], 1)
        self.assertAlmostEqual(result["after"]["value"], next_rsi(1.0, coherence(2,2,2), verification="VERIFIED"))
        self.assertFalse(result["lattice_law_validated"])
        self.assertEqual(result["scope"], "TEST_FIXTURE")
        self.assertEqual(result["after"]["scope"], "TEST_FIXTURE")
        records = self.ep.records("c")
        self.assertEqual(tuple(r["stage"] for r in records), STAGES)
        self.assertEqual(base64.b64decode(records[3]["payload"]["raw_base64"]), observed)
        self.assertEqual(records[3]["payload"]["attestation"]["raw_sha256"], hashlib.sha256(observed).hexdigest())
        self.assertEqual(records[3]["payload"]["attestation"]["prediction_digest"], records[1]["digest"])
        self.assertEqual(records[5]["payload"]["review"]["difference_digest"], records[4]["digest"])
        self.assertTrue(all(not r["payload"]["execution_authorized"] for r in records))
        self.assertTrue(all(r["payload"]["stage_ns"] >= 0 for r in records))
        self.assertEqual(sum(r["payload"]["stage_ns"] for r in records), records[-1]["payload"]["elapsed_ns"])
        self.assertEqual(self.ep.manifest("c")["record_count"], 7)
        self.assertFalse(self.ep.manifest("c")["release_authorized"])

    def test_failed_threshold_holds(self):
        self.start()
        self.observe(raw=self.raw(6.0))
        self.assert_held(self.finish(), "FAILED")
        self.assertEqual((self.ep.state("stream")["value"], self.ep.state("stream")["version"]), (1.0, 0))

    def test_reviewer_rejection_holds(self):
        self.start()
        self.observe()
        self.assert_held(self.finish(decision="REJECT"), "FAILED")

    def test_ambiguous_review_holds(self):
        self.start()
        self.observe()
        self.assert_held(self.finish(decision="AMBIGUOUS"), "AMBIGUOUS")

    def test_conditions_mismatch_preserved(self):
        self.start()
        diff = self.observe(raw=self.raw(unit="different-unit"))
        self.assertFalse(diff["comparable"])
        self.assert_held(self.finish(), "AMBIGUOUS")

    def test_frozen_contract_not_changed_by_caller(self):
        self.start()
        self.contract["absolute_tolerance"] = 100
        self.contract["conditions"]["kind"] = "changed"
        self.observe(raw=self.raw(6.0))
        self.assert_held(self.finish(), "FAILED")
        self.assertEqual(self.ep.records("c")[0]["payload"]["contract"]["absolute_tolerance"], .01)

    def test_invalid_observation_attestation_rejected_and_audited(self):
        self.start()
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.observe(key=REVIEWER)
        self.assertEqual(len(self.ep.records("c")), 3)
        self.assertEqual(self.ep.db.execute("SELECT reason FROM evidence_rejections").fetchone()[0], "OBSERVER_AUTHENTICATION_FAILED")
        self.observe()
        self.assertEqual(self.finish()["status"], "VERIFIED")

    def test_invalid_review_attestation_rejected_and_audited(self):
        self.start()
        self.observe()
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.finish(key=OBSERVER)
        self.assertEqual(len(self.ep.records("c")), 5)
        self.assertEqual(self.ep.state("stream")["version"], 0)
        self.assertEqual(self.ep.db.execute("SELECT reason FROM evidence_rejections").fetchone()[0], "REVIEWER_AUTHENTICATION_FAILED")
        self.assertEqual(self.finish()["status"], "VERIFIED")

    def test_replay_observation_different_cycle_rejected(self):
        self.start("a")
        self.start("b")
        raw, captured = self.raw(), time.time_ns()
        packet = self.ep.observation_packet("a", raw, captured)
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.ep.observe("b", raw, captured, sign(OBSERVER, "OBSERVATION", packet))
        self.assertEqual(len(self.ep.records("b")), 3)

    def test_observation_before_action_is_not_verified(self):
        before = time.time_ns()
        self.start()
        diff = self.observe(captured=before)
        self.assertFalse(diff["comparable"])
        self.assert_held(self.finish(), "AMBIGUOUS")

    def test_review_before_diff_is_not_verified(self):
        self.start()
        before = time.time_ns()
        self.observe()
        self.assert_held(self.finish(reviewed=before), "AMBIGUOUS")

    def test_signed_malformed_measurement_is_preserved(self):
        self.start()
        raw = b'{"value":4,"value":5}'
        diff = self.observe(raw=raw)
        self.assertFalse(diff["comparable"])
        self.assert_held(self.finish(), "AMBIGUOUS")
        self.assertEqual(base64.b64decode(self.ep.records("c")[3]["payload"]["raw_base64"]), raw)

    def test_signed_nonfinite_measurement_is_preserved(self):
        self.start()
        raw = self.raw().replace(b'4.0', b'1e999')
        diff = self.observe(raw=raw)
        self.assertFalse(diff["comparable"])
        self.assert_held(self.finish(), "AMBIGUOUS")

    def test_oversize_rejected_without_advancement(self):
        self.start()
        with self.assertRaisesRegex(ValueError, "invalid raw"):
            self.observe(raw=b"x" * 65537)
        self.assertEqual(len(self.ep.records("c")), 3)
        self.assertEqual(self.ep.state("stream")["version"], 0)

    def test_stale_revision_holds_current_state(self):
        self.start("a")
        self.start("b")
        self.observe("a")
        self.observe("b")
        self.assertEqual(self.finish("a")["status"], "VERIFIED")
        result = self.finish("b")
        self.assert_held(result, "AMBIGUOUS")
        self.assertEqual(result["before"]["version"], 1)
        self.assertEqual(self.ep.records("b")[5]["payload"]["reason"], "STALE_STATE_REVISION")

    def test_restart_keeps_prediction_and_state(self):
        self.start()
        frozen = self.ep.records("c")[1]["digest"]
        self.ep.close()
        self.ep = self.open_path()
        self.observe()
        self.assertEqual(self.finish()["status"], "VERIFIED")
        records = self.ep.records("c")
        self.assertEqual(records[1]["digest"], frozen)
        self.assertIsNone(records[3]["payload"]["stage_ns"])
        self.assertIsNone(records[-1]["payload"]["elapsed_ns"])
        expected = self.ep.state("stream")
        self.ep.close()
        self.ep = self.open_path()
        self.assertEqual(self.ep.state("stream"), expected)
        self.assertEqual(len(self.ep.records("c")), 7)

    def test_policy_drift_blocks_resume(self):
        self.start()
        with self.assertRaisesRegex(ValueError, "trust policy drift"):
            self.open_path("different-policy")
        self.assertEqual(len(self.ep.records("c")), 3)

    def test_out_of_order_and_duplicate_blocked(self):
        with self.assertRaises(ValueError):
            self.ep.request_observation("missing")
        self.start()
        with self.assertRaises(ValueError):
            self.start()
        self.observe()
        self.finish()
        with self.assertRaises(ValueError):
            self.finish()
        self.assertEqual(self.ep.state("stream")["version"], 1)

    def test_hash_chain_detects_interior_tampering(self):
        self.start()
        with self.ep.db:
            self.ep.db.execute("UPDATE evidence_signals SET payload='{}' WHERE cycle='c' AND ordinal=1")
        with self.assertRaisesRegex(ValueError, "integrity mismatch"):
            self.ep.records("c")
        self.assertEqual(self.ep.state("stream")["version"], 0)

    def test_no_implicit_or_replacement_seed(self):
        with self.assertRaises(ValueError):
            self.ep.start("no-seed", stream="missing", observer=2, actor=2, bridge=2, contract=self.contract)
        with self.assertRaises(sqlite3.IntegrityError):
            self.ep.initialize("stream", 9, source="replacement attempt")
        self.assertEqual((self.ep.state("stream")["value"], self.ep.state("stream")["version"]), (1.0, 0))

    def test_distinct_trust_roles_and_keys_required(self):
        with self.assertRaises(ValueError):
            EvidencePath(self.path, observer_keys={"same": OBSERVER}, reviewer_keys={"same": REVIEWER}, trust_policy_id="p", scope="TEST_FIXTURE")
        with self.assertRaises(ValueError):
            EvidencePath(self.path, observer_keys={"a": OBSERVER}, reviewer_keys={"b": OBSERVER}, trust_policy_id="p", scope="TEST_FIXTURE")

    def test_missing_tolerance_and_invalid_inputs_rejected(self):
        del self.contract["absolute_tolerance"]
        with self.assertRaises(ValueError):
            self.start()
        self.contract["absolute_tolerance"] = .01
        with self.assertRaises(ValueError):
            self.ep.start("bad", stream="stream", observer=True, actor=2, bridge=2, contract=self.contract)
        self.assertEqual(self.ep.records("c"), [])

    def test_undefined_prediction_cannot_promote(self):
        self.ep.start("c", stream="stream", observer=1e308, actor=1e308, bridge=1e308, contract=self.contract)
        self.ep.request_observation("c")
        self.assertIsNone(self.ep.records("c")[1]["payload"]["coherence"])
        self.observe()
        self.assert_held(self.finish(), "AMBIGUOUS")

    def test_synthetic_path_remains_separate_and_cannot_promote(self):
        ledger = Ledger(self.path)
        try:
            simulate(2,2,2,previous=1,ledger=ledger,cycle="synthetic")
            self.assertEqual(self.ep.records("synthetic"), [])
            self.assertEqual(self.ep.state("stream")["version"], 0)
            self.assertEqual(json.loads(ledger.records("synthetic")[-1][2])["status"], "AMBIGUOUS")
        finally:
            ledger.close()

    def test_fixture_database_cannot_be_reopened_as_live(self):
        with self.assertRaisesRegex(ValueError, "scope or trust policy drift"):
            self.open_path(scope="INDEPENDENT_OBSERVATION")
        self.assertEqual(self.ep.state("stream")["scope"], "TEST_FIXTURE")

    def test_same_policy_label_different_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "scope or trust policy drift"):
            EvidencePath(self.path, observer_keys={"observer": b"other-public-fixture-key-00000000"},
                         reviewer_keys={"reviewer": REVIEWER}, trust_policy_id="test-policy", scope="TEST_FIXTURE")

    def test_tail_removal_detected_against_head(self):
        self.start()
        with self.ep.db:
            self.ep.db.execute("DELETE FROM evidence_signals WHERE cycle='c' AND ordinal=2")
        with self.assertRaisesRegex(ValueError, "head integrity mismatch"):
            self.ep.records("c")

    def test_state_change_without_learn_anchor_detected(self):
        self.start()
        self.observe()
        self.finish()
        with self.ep.db:
            self.ep.db.execute("UPDATE evidence_states SET value=100 WHERE stream='stream'")
        with self.assertRaisesRegex(ValueError, "RSI evidence anchor mismatch"):
            self.ep.state("stream")

    def test_public_configuration_cannot_be_mutated(self):
        with self.assertRaises(AttributeError):
            self.ep.scope = "INDEPENDENT_OBSERVATION"
        with self.assertRaises(AttributeError):
            self.ep.policy = "changed"
        with self.assertRaises(TypeError):
            self.ep.observers["observer"] = REVIEWER
        self.assertEqual(self.ep.state("stream")["scope"], "TEST_FIXTURE")
