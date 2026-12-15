"""Offline authority evidence prototype — Adrien D. Thomas / ProCityHub.
Not an execution authority. Protected actions always require separate review.
"""
import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from .creator_authority import CreatorAuthority, CreatorAction
from .self_authority import GarvisSelfAuthority, InternalAction
from .stage_gate import ProtectedAction


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


class AuthorityAudit:
    def __init__(self, path: Path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS decisions (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL, hash TEXT NOT NULL)')

    @staticmethod
    def _read(db):
        records = []
        previous = '0'*64
        for seq, key, payload, h in db.execute('SELECT seq,id,payload,hash FROM decisions ORDER BY seq'):
            row = json.loads(payload)
            if seq != len(records)+1 or row['sequence'] != seq or row['decision_id'] != key or row['prior_hash'] != previous or digest(row) != h:
                raise ValueError('authority evidence inconsistent')
            records.append({**row, 'hash': h})
            previous = h
        return records

    def recover(self, expected_head=None):
        with closing(sqlite3.connect(self.path)) as db:
            rows = self._read(db)
        if expected_head is not None and (rows[-1]['hash'] if rows else '0'*64) != expected_head:
            raise ValueError('authority checkpoint mismatch')
        return rows

    def decide(self, decision_id, action, scope, creator, self_authority, *, evidence_ref=None):
        start = time.perf_counter_ns()
        if type(creator) is not CreatorAuthority or type(self_authority) is not GarvisSelfAuthority:
            raise ValueError('exact authority types required')
        # Only fixed identifiers and known actions are retained; no arbitrary request text.
        if not all(type(v) is str and re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', v) for v in (decision_id, scope)):
            raise ValueError('opaque identifiers required')
        if scope != 'offline_source_research':
            raise ValueError('unsupported prototype scope')
        protected = {a.value for a in ProtectedAction}
        known = protected | {a.value for a in CreatorAction} | {a.value for a in InternalAction}
        normalized = action if type(action) is str and action in known | {"source_read"} else 'UNKNOWN'
        if normalized in protected:
            decision, reason = 'REVIEW_REQUIRED', 'PROTECTED_ACTION'
        elif normalized == 'source_read':
            allowed = creator.permits(CreatorAction.INSPECT) and self_authority.permits(InternalAction.OBSERVE)
            decision, reason = ('ALLOW', 'INSPECT_AND_OBSERVE') if allowed else ('DENY', 'POLICY_DENIAL')
        elif normalized not in ('reason', 'plan', 'verify', 'learn', 'test'):
            decision, reason = 'DENY', 'OUTSIDE_PROTOTYPE_SCOPE'
        elif creator.permits(normalized) and self_authority.permits(normalized):
            decision, reason = 'ALLOW', 'BOTH_POLICIES_PERMIT'
        else:
            decision, reason = 'DENY', 'POLICY_DENIAL'
        request = {'action': normalized, 'scope': scope, 'creator_hash': creator.sha256,
                   'self_hash': self_authority.sha256, 'policy_version': 1,
                   'decision': decision, 'reason': reason, 'approval_reference': None}
        if evidence_ref is not None:
            if type(evidence_ref) is not str or not re.fullmatch(r'[0-9a-f]{64}', evidence_ref):
                raise ValueError('invalid evidence reference')
            request['evidence_ref'] = evidence_ref
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            rows = self._read(db)
            if any(r['decision_id'] == decision_id for r in rows):
                raise ValueError('decision ID already used; re-evaluation requires new ID')
            row = {**request, 'decision_id': decision_id, 'sequence': len(rows)+1,
                   'prior_hash': rows[-1]['hash'] if rows else '0'*64,
                   'utc': datetime.now(timezone.utc).isoformat(), 'evaluation_ns': time.perf_counter_ns()-start}
            h = digest(row)
            db.execute('INSERT INTO decisions VALUES (?,?,?,?)', (row['sequence'], decision_id, canonical(row), h))
        return {**row, 'hash': h}
