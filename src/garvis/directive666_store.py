"""Directive 666: isolated mathematical-model learning store.
Architect: Adrien D. Thomas / ProCityHub. No empirical verification authority.
"""
import json
import sqlite3
from .directive666_math import positive, coherence, next_rsi

class ModelStore:
    def __init__(self, path, initial=None):
        if initial is not None and not positive(initial):
            raise ValueError('invalid initial RSI')
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS model_state (id INTEGER PRIMARY KEY CHECK(id=1), rsi REAL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS model_cycles (cycle TEXT PRIMARY KEY, record TEXT NOT NULL)')
            self.db.execute('INSERT OR IGNORE INTO model_state VALUES (1,?)', (initial,))

    def state(self):
        return self.db.execute('SELECT rsi FROM model_state WHERE id=1').fetchone()[0]

    def apply(self, cycle, previous, inputs, status):
        """Only synthetic/model arithmetic; never promotes empirical memory."""
        if not isinstance(cycle, str) or not cycle.strip():
            raise ValueError('cycle required')
        if status not in ('VERIFIED','FAILED','AMBIGUOUS'):
            raise ValueError('invalid model status')
        inputs = tuple(inputs)
        if len(inputs) != 3:
            raise ValueError('three inputs required')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.db.execute('SELECT 1 FROM model_cycles WHERE cycle=?',(cycle,)).fetchone():
                raise ValueError('duplicate cycle')
            current = self.state()
            if current != previous:
                raise ValueError('stale state')
            scalar = coherence(*inputs)
            after = next_rsi(current, scalar, verification=status)
            record = {'scope':'MATHEMATICAL_MODEL','cycle':cycle,'previous':current,
                      'inputs':inputs,'coherence':scalar,'status':status,'next_state':after}
            encoded = json.dumps(record, allow_nan=False, sort_keys=True)
            self.db.execute('INSERT INTO model_cycles VALUES (?,?)',(cycle,encoded))
            self.db.execute('UPDATE model_state SET rsi=? WHERE id=1',(after,))
        return record

    def close(self):
        self.db.close()
