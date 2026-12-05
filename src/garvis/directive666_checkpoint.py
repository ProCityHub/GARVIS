"""Native transactional heartbeat checkpoint. Architect: Adrien D. Thomas.

One service per state directory. The original JSON is retained; SQLite is the
sole checkpoint authority after migration. Digests establish integrity only.
This store confers no empirical verification or execution authority.
"""
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(payload):
    if not isinstance(payload, dict):
        raise ValueError('checkpoint must be an object')
    cursor = payload.get('brain_result_rowid', 0)
    if type(cursor) is not int or cursor < 0:
        raise ValueError('invalid recovery cursor')
    rsi = payload.get('article_xix_rsi')
    if rsi is not None and (type(rsi) not in (float, int) or not math.isfinite(rsi) or rsi <= 0):
        raise ValueError('invalid RSI')
    return json.dumps(payload, sort_keys=True, allow_nan=False).encode('utf-8')


class CheckpointStore:
    def __init__(self, path, legacy_path, initial=None):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS checkpoints (revision INTEGER PRIMARY KEY, payload BLOB NOT NULL, digest TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS legacy_checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL, digest TEXT NOT NULL)')
            row = self._latest(db)
            if row is None:
                legacy = Path(legacy_path)
                try:
                    raw = legacy.read_bytes()
                except FileNotFoundError:
                    raw = None
                payload = {} if raw is None else json.loads(raw)
                _encode(payload)
                if initial is not None:
                    if payload.get('article_xix_rsi') not in (None, initial):
                        raise ValueError('initial RSI conflicts with legacy state')
                    payload['article_xix_rsi'] = initial
                encoded = _encode(payload)
                if raw is not None:
                    db.execute('INSERT INTO legacy_checkpoint VALUES (1,?,?)', (raw, _digest(raw)))
                db.execute('INSERT INTO checkpoints VALUES (0,?,?)', (encoded, _digest(encoded)))
                self.revision = 0
            else:
                self.revision, payload = self._decode(row)
                if initial is not None and payload.get('article_xix_rsi') != initial:
                    raise ValueError('initial RSI conflicts with authoritative state')

    @staticmethod
    def _latest(db):
        return db.execute('SELECT revision,payload,digest FROM checkpoints ORDER BY revision DESC LIMIT 1').fetchone()

    @staticmethod
    def _decode(row):
        if row is None:
            raise ValueError('authoritative checkpoint missing')
        revision, raw, digest = row
        if _digest(raw) != digest:
            raise ValueError('checkpoint integrity mismatch')
        payload = json.loads(raw)
        _encode(payload)
        return revision, payload

    def read(self):
        with closing(sqlite3.connect(self.path)) as db:
            revision, payload = self._decode(self._latest(db))
        if revision != self.revision:
            raise ValueError('checkpoint revision changed; reopen service')
        return payload

    def save(self, payload):
        encoded = _encode(payload)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            revision, previous = self._decode(self._latest(db))
            if revision != self.revision:
                raise ValueError('stale checkpoint revision')
            old_cursor = previous.get('brain_result_rowid', 0)
            new_cursor = payload.get('brain_result_rowid', 0)
            old_rsi = previous.get('article_xix_rsi')
            new_rsi = payload.get('article_xix_rsi')
            if new_cursor < old_cursor:
                raise ValueError('recovery cursor regression')
            if old_rsi is not None and new_rsi is None:
                raise ValueError('RSI cannot be discarded')
            if new_cursor == old_cursor and new_rsi != old_rsi:
                raise ValueError('RSI change requires a new consumed result')
            db.execute('INSERT INTO checkpoints VALUES (?,?,?)', (revision + 1, encoded, _digest(encoded)))
        self.revision = revision + 1
