"""Local persistence checks; hashes are not authenticity assertions."""

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from garvis.knowledge_persistence import KnowledgeLedger


def test_missing_recovery_does_not_create_evidence(tmp_path):
    path = tmp_path / 'absent.sqlite'
    with pytest.raises(FileNotFoundError):
        KnowledgeLedger(path).recover()
    assert not path.exists()


def test_concurrent_duplicate_writes_are_idempotent(tmp_path):
    ledger = KnowledgeLedger(tmp_path / 'knowledge.sqlite')
    records = [{'event': n % 8, 'outcome': 'AMBIGUOUS'} for n in range(64)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        digests = list(executor.map(ledger.record, records))
    assert len(set(digests)) == 8
    assert sorted(ledger.recover(), key=lambda row: row['event']) == records[:8]


@pytest.mark.parametrize('payload', ['[]', '{"x":NaN}', '{"x":1e999}', '{"x":1,"x":2}'])
def test_matching_digest_does_not_make_malformed_evidence_valid(tmp_path, payload):
    path = tmp_path / 'knowledge.sqlite'
    ledger = KnowledgeLedger(path)
    ledger.record({'outcome': 'FAILED'})
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('INSERT INTO observations VALUES (?, ?)',
                   (hashlib.sha256(payload.encode()).hexdigest(), payload))
    with pytest.raises(ValueError):
        ledger.recover()


def test_failed_insert_preserves_previous_reports(tmp_path):
    path = tmp_path / 'knowledge.sqlite'
    ledger = KnowledgeLedger(path)
    report = {'outcome': 'FAILED', 'original': True}
    ledger.record(report)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TRIGGER interrupt_insert BEFORE INSERT ON observations "
                   "BEGIN SELECT RAISE(ABORT, 'simulated interrupted write'); END")
    with pytest.raises(sqlite3.IntegrityError):
        ledger.record({'outcome': 'AMBIGUOUS'})
    assert KnowledgeLedger(path).recover() == [report]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('DROP TRIGGER interrupt_insert')
    ledger.record({'outcome': 'AMBIGUOUS'})
    assert len(ledger.recover()) == 2


def test_modified_payload_is_rejected(tmp_path):
    path = tmp_path / 'knowledge.sqlite'
    ledger = KnowledgeLedger(path)
    ledger.record({'outcome': 'FAILED'})
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('UPDATE observations SET payload=?', ('{"outcome":"VERIFIED"}',))
    with pytest.raises(ValueError, match='integrity'):
        ledger.recover()
