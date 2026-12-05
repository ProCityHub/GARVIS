"""Directive 666 candidate evidence ledger. Architect: Adrien D. Thomas.
No execution or verification authority. Local single-host clock only.
"""
import json
import sqlite3
import time
from hashlib import sha256

STAGES = ('RAW_PRE','PREDICT','ACT','RAW_POST','DIFF','VERIFY','LEARN')

class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS signals (cycle TEXT, ordinal INTEGER, stage TEXT, payload TEXT, digest TEXT, captured_ns INTEGER, monotonic_ns INTEGER, PRIMARY KEY(cycle, ordinal))')
        self.db.commit()

    def append(self, cycle, stage, payload):
        if not isinstance(cycle, str) or not cycle.strip():
            raise ValueError('cycle required')
        if stage in ('VERIFY','LEARN') and (not isinstance(payload, dict) or payload.get('status') not in ('FAILED','AMBIGUOUS')):
            raise ValueError('candidate ledger cannot promote verified state')
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
        digest = sha256(encoded.encode()).hexdigest()
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            rows = self.db.execute('SELECT stage FROM signals WHERE cycle=? ORDER BY ordinal', (cycle,)).fetchall()
            history = tuple(row[0] for row in rows)
            n = len(history)
            if history != STAGES[:n] or n >= len(STAGES) or stage != STAGES[n]:
                raise ValueError('invalid stage order')
            if stage == 'LEARN':
                prior, prior_digest = self.db.execute('SELECT payload,digest FROM signals WHERE cycle=? AND stage=?', (cycle,'VERIFY')).fetchone()
                if sha256(prior.encode()).hexdigest() != prior_digest:
                    raise ValueError('verification integrity mismatch')
                if json.loads(prior)['status'] != payload['status']:
                    raise ValueError('learning must preserve verification status')
            self.db.execute('INSERT INTO signals VALUES (?,?,?,?,?,?,?)', (cycle,n,stage,encoded,digest,time.time_ns(),time.monotonic_ns()))
        return digest

    def records(self, cycle):
        return self.db.execute('SELECT ordinal,stage,payload,digest,captured_ns,monotonic_ns FROM signals WHERE cycle=? ORDER BY ordinal', (cycle,)).fetchall()

    def close(self):
        self.db.close()
