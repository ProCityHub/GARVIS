"""Isolated seven-stage witness recorder; Adrien D. Thomas / ProCityHub.

Local deterministic operations only. No authorization or independent attestation
is supplied by this recorder. Callers must provide sourced observations and
verification. This prototype does not replace the supervisory planning loop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from time import perf_counter_ns
from typing import Callable, Any

from .article_xix_math import positive
from .article_xix_learning import replay_math

STAGES = ('RAW_PRE', 'PREDICT', 'ACT', 'RAW_POST', 'DIFF', 'VERIFY', 'LEARN')


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class StageRecord:
    stage: str
    started_at: str
    finished_at: str
    start_ns: int
    end_ns: int
    latency_ns: int
    payload_json: str
    payload_sha256: str
    outcome: str


class HeartbeatRecorder:
    """One ordered heartbeat; outputs are immutable JSON snapshots.

    The measured interval includes callback execution, validation and snapshot
    hashing. Reported total includes inter-stage gaps, not report serialization.
    Exceptions stop the heartbeat and preserve a failure record. The verifier
    supplies a status, not authority; a positive comparison is also required
    for a verified transition. RSI is returned, never written to durable state.
    """
    def __init__(self, previous: float | None):
        self._previous = positive(previous) if previous is not None else None
        self._records: list[StageRecord] = []
        self._start = None
        self._failed = False
        self._running = False

    @property
    def records(self):
        return tuple(self._records)

    def snapshot(self, stage):
        for record in self._records:
            if record.stage == stage and record.outcome == 'OK':
                return json.loads(record.payload_json)
        raise ValueError('stage snapshot unavailable')

    def _validate(self, stage, data):
        if not isinstance(data, dict):
            raise ValueError('stage payload must be a JSON object')
        if stage in ('RAW_PRE','RAW_POST','PREDICT','ACT','DIFF','VERIFY'):
            if not isinstance(data.get('source'), str) or not data['source'].strip():
                raise ValueError('stage provenance required')
        key = {'RAW_PRE':'observation','PREDICT':'prediction','ACT':'result','RAW_POST':'observation'}.get(stage)
        if key and key not in data:
            raise ValueError('stage value required')
        if stage == 'PREDICT' and not isinstance(data.get('math_witness'), dict):
            raise ValueError('explicit frozen math witness required')
        if stage == 'DIFF' and ( 'matches' not in data or (data['matches'] is not None and type(data['matches']) is not bool)):
            raise ValueError('comparison must be true, false or unknown')
        if stage == 'VERIFY':
            status = data.get('status')
            if status not in ('VERIFIED','FAILED','AMBIGUOUS'):
                raise ValueError('invalid verification status')
            if status == 'VERIFIED' and self.snapshot('DIFF')['matches'] is not True:
                raise ValueError('verification conflicts with comparison')

    def _record(self, stage: str, operation: Callable[[], dict[str, Any]]):
        if self._running or self._failed or len(self._records) == len(STAGES) or STAGES[len(self._records)] != stage:
            raise ValueError('heartbeat stage out of order, running, or closed')
        start = perf_counter_ns()
        if self._start is None:
            self._start = start
        started_at = _now()
        self._running = True
        outcome = 'OK'
        error = None
        try:
            data = operation()
            # Validate the serialized snapshot, not a later mutable object.
            payload = _encode(data)
            self._validate(stage, json.loads(payload))
        except Exception as exc:
            outcome = 'ERROR'
            error = exc
            self._failed = True
            payload = _encode({'error_type':type(exc).__name__})
        digest = sha256(payload.encode()).hexdigest()
        finished_at = _now()
        end = perf_counter_ns()
        self._records.append(StageRecord(stage, started_at, finished_at, start, end, end-start, payload, digest, outcome))
        self._running = False
        if error is not None:
            raise error
        return json.loads(payload)

    def run_stage(self, stage, operation):
        if stage == 'LEARN':
            raise ValueError('use learn() for canonical transition')
        return self._record(stage, operation)

    def learn(self):
        def transition():
            status = self.snapshot('VERIFY')['status']
            witness = self.snapshot('PREDICT')['math_witness']
            result = replay_math(self._previous, witness, status == 'VERIFIED')
            return {'heartbeat_verification':status, 'rsi':result}
        return self._record('LEARN', transition)

    def report(self):
        total = self._records[-1].end_ns - self._start if self._records else None
        summed = sum(r.latency_ns for r in self._records)
        return {'status':'ERROR' if self._failed else 'COMPLETE' if len(self._records)==len(STAGES) else 'INCOMPLETE',
                'stage_latency_sum_ns':summed, 'total_latency_ns':total,
                'interstage_overhead_ns':total-summed if total is not None else None,
                'records':[asdict(r) for r in self._records]}
