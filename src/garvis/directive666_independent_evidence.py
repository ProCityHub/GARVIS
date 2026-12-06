"""Independent evidence pathway for Genesis X / MASTER DIRECTIVE 666.
Architect: Adrien D. Thomas / ProCityHub.

Separate from the synthetic ledger. Trusted local callers configure distinct
observer/reviewer keys; authentication does not prove physical independence.
No network, protected action, secret provisioning, or empirical-law claim.
"""
import base64
import json
import hashlib
import hmac
import sqlite3
import uuid
from contextlib import contextmanager
from types import MappingProxyType

from .directive666_math import coherence, next_rsi, positive
from . import directive666_evidence_organs as organs

SCOPES = frozenset(("INDEPENDENT_OBSERVATION", "TEST_FIXTURE"))
SCHEMA_VERSION = 1


class EvidencePath:
    def __init__(self, path, *, observer_keys, reviewer_keys, trust_policy_id, scope):
        if scope not in SCOPES:
            raise ValueError("explicit evidence scope required")
        self._scope = scope
        if not isinstance(trust_policy_id, str) or not trust_policy_id.strip():
            raise ValueError("explicit trust policy identifier required")
        self._observers = MappingProxyType(dict(observer_keys))
        self._reviewers = MappingProxyType(dict(reviewer_keys))
        keys = list(self.observers.values()) + list(self.reviewers.values())
        if (not self.observers or not self.reviewers or
                set(self.observers) & set(self.reviewers) or
                any(not isinstance(name, str) or not name.strip()
                    for name in (*self.observers, *self.reviewers)) or
                any(type(key) is not bytes or len(key) < 32 for key in keys) or
                len(set(keys)) != len(keys)):
            raise ValueError("distinct local role identities and keys required")
        self._policy = trust_policy_id
        self.clock_id = uuid.uuid4().hex
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS evidence_config (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), contract TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence_states (
                stream TEXT PRIMARY KEY, value REAL NOT NULL, version INTEGER NOT NULL,
                seed REAL NOT NULL, seed_source TEXT NOT NULL, seed_captured_ns INTEGER NOT NULL,
                last_cycle TEXT, last_digest TEXT);
            CREATE TABLE IF NOT EXISTS evidence_heads (
                cycle TEXT PRIMARY KEY, count INTEGER NOT NULL, digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence_signals (
                cycle TEXT NOT NULL, ordinal INTEGER NOT NULL, stage TEXT NOT NULL,
                payload TEXT NOT NULL, previous_digest TEXT, digest TEXT NOT NULL,
                captured_ns INTEGER NOT NULL, monotonic_ns INTEGER NOT NULL,
                clock_id TEXT NOT NULL, PRIMARY KEY(cycle, ordinal));
            CREATE TABLE IF NOT EXISTS evidence_rejections (
                cycle TEXT NOT NULL, stage TEXT NOT NULL, reason TEXT NOT NULL,
                candidate_digest TEXT NOT NULL, captured_ns INTEGER NOT NULL);
        """)
        # Bind this database to its exact local trust configuration without storing keys.
        # Keys must be high-entropy and managed outside this prototype.
        policy_payload = {"scope": scope, "trust_policy_id": self.policy, "schema": SCHEMA_VERSION}
        bindings = {}
        for role, configured in (("observer", self.observers), ("reviewer", self.reviewers)):
            bindings[role] = {identity: hmac.new(key, organs.DOMAIN + b"POLICY\x00" +
                             organs.skeletal({**policy_payload, "role": role, "identity": identity}),
                             hashlib.sha256).hexdigest() for identity, key in configured.items()}
        encoded = organs.skeletal({**policy_payload, "bindings": bindings}).decode("ascii")
        try:
            with self.transaction():
                prior = self.db.execute("SELECT contract FROM evidence_config WHERE singleton=1").fetchone()
                if prior is None:
                    # Refuse to adopt an unbound legacy database containing evidence.
                    if any(self.db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                           for table in ("evidence_states", "evidence_signals", "evidence_heads", "evidence_rejections")):
                        raise ValueError("unbound evidence database; migration not authorized")
                    self.db.execute("INSERT INTO evidence_config VALUES (1,?)", (encoded,))
                elif not hmac.compare_digest(prior[0], encoded):
                    raise ValueError("evidence scope or trust policy drift")
        except Exception:
            self.db.close()
            raise

    @property
    def scope(self):
        return self._scope

    @property
    def policy(self):
        return self._policy

    @property
    def observers(self):
        return self._observers

    @property
    def reviewers(self):
        return self._reviewers

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield

    @staticmethod
    def _name(value):
        if not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError("invalid identifier")
        return value

    def initialize(self, stream, seed, *, source):
        """Explicit trusted-local initialization; no automatic or replacement seed."""
        self._name(stream)
        self._name(source)
        if not positive(seed):
            raise ValueError("positive explicit RSI seed required")
        with self.transaction():
            self.db.execute("INSERT INTO evidence_states VALUES (?,?,0,?,?,?,NULL,NULL)",
                            (stream, float(seed), float(seed), source, organs.respiratory()[0]))

    def state(self, stream):
        row = self.db.execute("SELECT value,version,seed,seed_source,seed_captured_ns,last_cycle,last_digest FROM evidence_states WHERE stream=?", (stream,)).fetchone()
        if row is None:
            raise ValueError("uninitialized RSI stream")
        value, version, seed, source, seed_time, last_cycle, last_digest = row
        if not positive(value) or not positive(seed) or type(version) is not int or version < 0:
            raise ValueError("invalid persisted RSI state")
        result = {"value": value, "version": version, "scope": self.scope,
                  "seed_source": source, "seed_captured_ns": seed_time}
        if version == 0:
            if value != seed or last_cycle is not None or last_digest is not None:
                raise ValueError("initial RSI integrity mismatch")
        else:
            records = self.records(last_cycle)
            if (not records or records[-1]["stage"] != "LEARN" or records[-1]["digest"] != last_digest or
                    records[0]["payload"]["stream"] != stream or
                    records[-1]["payload"]["status"] != "VERIFIED" or
                    records[-1]["payload"]["after"] != result):
                raise ValueError("RSI evidence anchor mismatch")
        return result

    def records(self, cycle):
        """Recompute the ordered integrity chain on every read."""
        self._name(cycle)
        rows = self.db.execute("SELECT cycle,ordinal,stage,payload,previous_digest,digest,captured_ns,monotonic_ns,clock_id FROM evidence_signals WHERE cycle=? ORDER BY ordinal", (cycle,)).fetchall()
        result = []
        previous = None
        for row in rows:
            c, ordinal, stage, encoded, prior, fingerprint, wall, mono, clock = row
            organs.nervous(tuple(r["stage"] for r in result), stage)
            if ordinal != len(result) or prior != previous:
                raise ValueError("evidence chain order mismatch")
            record = {"cycle": c, "ordinal": ordinal, "stage": stage, "payload": json.loads(encoded),
                      "previous_digest": prior, "captured_ns": wall, "monotonic_ns": mono, "clock_id": clock}
            if organs.digest(organs.skeletal(record)) != fingerprint:
                raise ValueError("evidence integrity mismatch")
            result.append({**record, "digest": fingerprint})
            previous = fingerprint
        head = self.db.execute("SELECT count,digest FROM evidence_heads WHERE cycle=?", (cycle,)).fetchone()
        if (head is None and result) or (head is not None and (len(result), previous) != head):
            raise ValueError("evidence head integrity mismatch")
        return result

    def _append(self, cycle, stage, payload, records, *, started_ns=None):
        organs.nervous(tuple(r["stage"] for r in records), stage)
        wall, mono = organs.respiratory()
        last = records[-1] if records else None
        first = records[0] if records else None
        stage_ns = (mono-last["monotonic_ns"] if last and last["clock_id"] == self.clock_id
                    else mono-started_ns if not last and started_ns is not None else None)
        elapsed_ns = (mono-first["monotonic_ns"] + first["payload"]["elapsed_ns"]
                      if first and first["clock_id"] == self.clock_id else stage_ns if not first else None)
        payload = {**payload, "scope": self.scope, "execution_authorized": False,
                   "stage_ns": stage_ns, "elapsed_ns": elapsed_ns}
        record = {"cycle": cycle, "ordinal": len(records), "stage": stage, "payload": payload,
                  "previous_digest": last["digest"] if last else None,
                  "captured_ns": wall, "monotonic_ns": mono, "clock_id": self.clock_id}
        fingerprint = organs.digest(organs.skeletal(record))
        organs.cardiovascular(self.db, (cycle, len(records), stage, organs.skeletal(payload).decode("ascii"),
                                       record["previous_digest"], fingerprint, wall, mono, self.clock_id))
        if last:
            changed = self.db.execute("UPDATE evidence_heads SET count=?,digest=? WHERE cycle=? AND count=? AND digest=?",
                                      (len(records)+1, fingerprint, cycle, len(records), last["digest"]))
            if changed.rowcount != 1:
                raise ValueError("evidence head changed")
        else:
            self.db.execute("INSERT INTO evidence_heads VALUES (?,?,?)", (cycle, 1, fingerprint))
        records.append({**record, "digest": fingerprint})
        return fingerprint

    def _require(self, cycle, stage):
        records = self.records(cycle)
        organs.nervous(tuple(r["stage"] for r in records), stage)
        if records and records[0]["payload"]["trust_policy_id"] != self.policy:
            raise ValueError("trust policy drift")
        return records

    def start(self, cycle, *, stream, observer, actor, bridge, contract):
        started_ns = organs.respiratory()[1]
        self._name(cycle)
        self._name(stream)
        frozen = organs.endocrine(contract, self.observers, self.reviewers)
        if not all(positive(v) for v in (observer, actor, bridge)):
            raise ValueError("positive finite OAB inputs required")
        with self.transaction():
            records = self._require(cycle, "RAW_PRE")
            previous = self.state(stream)
            self._append(cycle, "RAW_PRE", {"stream": stream, "previous": previous,
                         "inputs": {"observer": observer, "actor": actor, "bridge": bridge},
                         "contract": frozen, "trust_policy_id": self.policy}, records, started_ns=started_ns)
            scalar = coherence(observer, actor, bridge)
            # Preserve undefined predictions; they can never promote RSI.
            return self._append(cycle, "PREDICT", {"coherence": scalar, "frozen": True}, records)

    def request_observation(self, cycle):
        """Commit a request receipt only. Actual observation is external to this class."""
        with self.transaction():
            records = self._require(cycle, "ACT")
            return self._append(cycle, "ACT", organs.muscular(), records)

    def observation_packet(self, cycle, raw, observed_ns):
        records = self._require(cycle, "RAW_POST")
        if not isinstance(raw, bytes) or len(raw) > organs.MAX_RAW_BYTES:
            raise ValueError("invalid raw observation bytes")
        if type(observed_ns) is not int or not 0 < observed_ns < 2**63:
            raise ValueError("invalid observation timestamp")
        contract = records[0]["payload"]["contract"]
        return {"cycle": cycle, "prediction_digest": records[1]["digest"], "action_digest": records[2]["digest"],
                "source": contract["source"], "observed_ns": observed_ns, "raw_sha256": organs.digest(raw),
                "trust_policy_id": self.policy, "scope": self.scope}

    def _reject(self, cycle, stage, reason, packet):
        self.db.execute("INSERT INTO evidence_rejections VALUES (?,?,?,?,?)",
                        (cycle, stage, reason, organs.digest(organs.skeletal(packet)), organs.respiratory()[0]))

    def observe(self, cycle, raw, observed_ns, signature):
        accepted = False
        with self.transaction():
            records = self._require(cycle, "RAW_POST")
            packet = self.observation_packet(cycle, raw, observed_ns)
            key = self.observers.get(packet["source"])
            if key is None or not organs.integumentary(key, "OBSERVATION", packet, signature):
                self._reject(cycle, "RAW_POST", "OBSERVER_AUTHENTICATION_FAILED", packet)
            else:
                accepted = True
                valid_time = records[2]["captured_ns"] <= observed_ns <= organs.respiratory()[0]
                try:
                    measurement = organs.digestive(raw)
                    parse_reason = "PARSED"
                except (ValueError, UnicodeError, TypeError, RecursionError, OverflowError):
                    measurement = None
                    parse_reason = "INVALID_MEASUREMENT"
                payload = {"attestation": packet, "signature": signature, "raw_base64": base64.b64encode(raw).decode("ascii"),
                           "measurement": measurement, "same_clock_time_valid": valid_time, "parse_reason": parse_reason}
                self._append(cycle, "RAW_POST", payload, records)
                pred = records[1]["payload"]["coherence"]
                comparison = organs.immune_lymphatic(pred, records[0]["payload"]["contract"], measurement) if pred is not None and valid_time else {
                    "comparable": False, "error": None, "within_tolerance": None,
                    "reason": "UNDEFINED_PREDICTION" if pred is None else "UNVERIFIED_OBSERVATION_TIME"}
                self._append(cycle, "DIFF", comparison, records)
        if not accepted:
            raise ValueError("observer authentication failed; rejection preserved")
        return comparison

    def review_packet(self, cycle, decision, reason, reviewed_ns):
        records = self._require(cycle, "VERIFY")
        if decision not in ("ACCEPT", "REJECT", "AMBIGUOUS"):
            raise ValueError("invalid review decision")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 4096:
            raise ValueError("review reason required")
        if type(reviewed_ns) is not int or not 0 < reviewed_ns < 2**63:
            raise ValueError("invalid review timestamp")
        return {"cycle": cycle, "prediction_digest": records[1]["digest"], "observation_digest": records[3]["digest"],
                "difference_digest": records[4]["digest"], "reviewer": records[0]["payload"]["contract"]["reviewer"],
                "decision": decision, "reason": reason, "reviewed_ns": reviewed_ns, "trust_policy_id": self.policy,
                "scope": self.scope}

    def verify_and_learn(self, cycle, decision, reason, reviewed_ns, signature):
        accepted = False
        with self.transaction():
            records = self._require(cycle, "VERIFY")
            packet = self.review_packet(cycle, decision, reason, reviewed_ns)
            key = self.reviewers.get(packet["reviewer"])
            if key is None or not organs.integumentary(key, "REVIEW", packet, signature):
                self._reject(cycle, "VERIFY", "REVIEWER_AUTHENTICATION_FAILED", packet)
            else:
                accepted = True
                pre = records[0]["payload"]
                current = self.state(pre["stream"])
                diff = records[4]["payload"]
                valid_time = records[4]["captured_ns"] <= reviewed_ns <= organs.respiratory()[0]
                if current != pre["previous"]:
                    status, why = "AMBIGUOUS", "STALE_STATE_REVISION"
                elif not valid_time or not diff["comparable"] or decision == "AMBIGUOUS":
                    status, why = "AMBIGUOUS", "UNRESOLVED_EVIDENCE"
                elif decision == "REJECT" or not diff["within_tolerance"]:
                    status, why = "FAILED", "REJECTED_OR_OUTSIDE_TOLERANCE"
                else:
                    status, why = "VERIFIED", "AUTHENTICATED_MATCH_WITHIN_FROZEN_TOLERANCE"
                self._append(cycle, "VERIFY", {"status": status, "reason": why, "review": packet,
                             "signature": signature, "review_time_valid": valid_time,
                             "scope_of_verification": "MEASUREMENT_CONTRACT_ONLY", "lattice_law_validated": False}, records)
                candidate = next_rsi(current["value"], records[1]["payload"]["coherence"], verification=status)
                after = ({**current, "value": candidate, "version": current["version"]+1}
                         if status == "VERIFIED" else current)
                result = {"status": status, "before": current, "after": after,
                          "verification_digest": records[-1]["digest"], "lattice_law_validated": False,
                          "scope": self.scope, "execution_authorized": False}
                learned = self._append(cycle, "LEARN", result, records)
                if status == "VERIFIED":
                    organs.urinary(self.db, pre["stream"], current["version"], candidate, cycle, learned)
                    if self.state(pre["stream"]) != after:
                        raise ValueError("RSI anchor readback mismatch")
        if not accepted:
            raise ValueError("reviewer authentication failed; rejection preserved")
        return result

    def manifest(self, cycle):
        return organs.reproductive(self.records(cycle))
