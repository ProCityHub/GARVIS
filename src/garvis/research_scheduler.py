"""Offline bounded research adapter — Adrien D. Thomas / ProCityHub."""
import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from types import MappingProxyType

from .authority_audit import AuthorityAudit, digest
from .brain_research import run_research, _read
from .heartbeat_kernel import HeartbeatKernel, PredictionWitnessLedger, SideEffectQueue


class ResearchScheduler:
    def __init__(self, root, seed, pins, state, *, max_steps=1, max_bytes=262144,
                 storage_budget=16777216, deadline_seconds=5):
        self.root = Path(root).resolve(strict=True)
        self.state = Path(state).resolve()
        if self.state == self.root or self.root in self.state.parents:
            raise ValueError('separate evidence directory required')
        if seed not in pins or any(not k.isidentifier() or len(v)!=40 or any(c not in '0123456789abcdef' for c in v) for k,v in pins.items()):
            raise ValueError('invalid pinned scope')
        if type(max_steps) is not int or not 1 <= max_steps <= 64:
            raise ValueError('invalid step budget')
        if min(max_bytes, storage_budget, deadline_seconds) <= 0:
            raise ValueError('invalid resource budget')
        self.seed, self.pins = seed, MappingProxyType(dict(pins))
        self.max_steps, self.max_bytes = max_steps, max_bytes
        self.storage_budget, self.deadline_seconds = storage_budget, deadline_seconds
        self.state.mkdir(parents=True, exist_ok=True)
        self.lease = open(self.state/'writer.lock', 'a')
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:
            self.lease.close(); raise
        self.closed = False
        self.stopped = False

    def close(self):
        if not self.closed:
            self.closed = True
            self.lease.close()

    def stop(self):
        self.stopped = True

    def tick(self, brain, creator, self_authority):
        if self.closed or self.stopped:
            raise RuntimeError('research stopped')
        deadline = time.monotonic() + self.deadline_seconds
        audit = AuthorityAudit(self.state/'authority.sqlite')
        def guard(action, evidence):
            if self.stopped or time.monotonic() > deadline:
                raise RuntimeError('research deadline or stop')
            if sum(p.stat().st_size for p in self.state.iterdir() if p.is_file()) >= self.storage_budget:
                raise RuntimeError('storage budget reached')
            ref = digest(evidence)
            row = audit.decide(uuid.uuid4().hex, action, 'offline_source_research', creator, self_authority, evidence_ref=ref)
            if row['decision'] != 'ALLOW':
                raise PermissionError(action)
            return row['hash']
        def reader(root, module):
            if root != self.root or module not in self.pins:
                raise PermissionError('outside pinned root')
            path = root/(module+'.py')
            ref = guard('source_read', {'module':module,'pin':self.pins[module],'root':str(root)})
            if path.is_symlink() or (path.exists() and path.stat().st_size > self.max_bytes):
                raise ValueError('source size or symlink')
            observation = _read(root,module)
            observation['authority_hash'] = ref
            return observation
        def validate_authority(prediction, post, outcome):
            # Historical source permissions are evidence, not new grants.
            rows = {row['hash']: row for row in audit.recover()}
            observations = [(prediction['origin'], prediction['raw_pre'])]
            if prediction['target'] is not None and post is not None:
                observations.append((prediction['target'], post))
            used = set()
            for module, observation in observations:
                ref = observation.get('authority_hash')
                row = rows.get(ref)
                expected = digest({'module': module, 'pin': self.pins[module], 'root': str(self.root)})
                if (row is None or ref in used or row.get('action') != 'source_read'
                        or row.get('decision') != 'ALLOW' or row.get('scope') != 'offline_source_research'
                        or row.get('reason') != 'INSPECT_AND_OBSERVE' or row.get('policy_version') != 1
                        or row.get('evidence_ref') != expected):
                    raise ValueError('original source authority evidence missing or inconsistent')
                used.add(ref)
            # Recovery cannot substitute a fresh permission for a historical read.
            if outcome == 'VERIFIED_SOURCE' and len(used) != 2:
                raise ValueError('verified source requires two original authority records')
        pred = PredictionWitnessLedger(self.state/'research_predictions.sqlite')
        queue = SideEffectQueue(self.state/'research_queue.sqlite')
        try:
            # Audit the recovery pass before it can write knowledge records.
            guard('verify', {'operation':'recover','seed':self.seed})
            result = run_research(brain, HeartbeatKernel(pred,queue), self.root,self.seed,dict(self.pins),self.state/'knowledge.sqlite',max_steps=self.max_steps,guard=guard,reader=reader,validate_authority=validate_authority)
            if queue.pending_count():
                raise RuntimeError('unexpected protected proposal')
            return result
        except Exception as exc:
            self.stopped = True
            with open(self.state/'failures.jsonl','a') as f:
                f.write(json.dumps({'error':type(exc).__name__,'utc_ns':time.time_ns()})+'\n'); f.flush(); os.fsync(f.fileno())
            raise
        finally:
            pred.close(); queue.close()
