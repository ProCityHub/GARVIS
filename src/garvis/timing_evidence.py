"""Read-only recovery of actually persisted timing evidence; Adrien D. Thomas."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from .heartbeat_kernel import _hash


def _latencies(payload):
    values = payload['latency_ns']
    if not isinstance(values, dict) or any(type(v) is not int or v < 0 for v in values.values()):
        raise ValueError('invalid measured latency')
    return values


def inspect_timing(path):
    """Never reconstruct elapsed time from wall-clock timestamps or write original DB."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True)) as db, db:
        db.execute('BEGIN')
        predictions = db.execute('SELECT prediction_id,cycle_id,payload_json,payload_sha256 FROM frozen_predictions ORDER BY rowid').fetchall()
        results = db.execute('SELECT prediction_id,payload_json FROM results').fetchall()
        timings = db.execute('SELECT prediction_id,payload_json FROM cycle_timings').fetchall()
    ids = {p[0] for p in predictions}
    for rows in (results, timings):
        if len({r[0] for r in rows}) != len(rows) or any(r[0] not in ids for r in rows):
            raise ValueError('duplicate or orphan evidence')
    results, timings = dict(results), dict(timings)
    out = []
    for pid, cid, raw, digest in predictions:
        if _hash(json.loads(raw)) != digest:
            raise ValueError('prediction digest mismatch')
        result = json.loads(results[pid]) if pid in results else None
        full = json.loads(timings[pid]) if pid in timings else None
        if full is not None and result is None:
            raise ValueError('timing without result')
        partial = _latencies(result) if result is not None else {}
        if 'TOTAL' in partial or 'LEARN_CALLBACK' in partial or 'RESULT_PERSIST' in partial:
            raise ValueError('unexpected result stage')
        if full is not None:
            measured = _latencies(full)
            if any(measured.get(k) != v for k,v in partial.items()) or not all(k in measured for k in ('TOTAL','RESULT_PERSIST','LEARN_CALLBACK')):
                raise ValueError('inconsistent timing evidence')
            if measured['TOTAL'] < sum(v for k,v in measured.items() if k != 'TOTAL'):
                raise ValueError('inconsistent total')
            status = 'RECORDED_TOTAL'
        else:
            measured = partial
            status = 'PARTIAL_RESULT' if result is not None else 'PREDICTION_ONLY'
        out.append(dict(prediction_id=pid,cycle_id=cid,prediction_sha256=digest,status=status,measured_ns=measured,total_ns=measured.get('TOTAL'),callback_status=full.get('callback_status') if full else None,missing_final_stages=[k for k in ('RESULT_PERSIST','LEARN_CALLBACK','TOTAL') if k not in measured]))
    return out
