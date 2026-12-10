"""Offline regression tests for historical GARVIS evidence and snapshot recovery."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from garvis.knowledge_persistence import KnowledgeLedger


def test_legacy_negative_and_retry_keep_original_order(tmp_path):
    path = tmp_path / "knowledge.sqlite"
    failed = {"status": "FAILED", "source": "synthetic", "cycle": 1}
    payload = json.dumps(failed, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE observations (digest TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("INSERT INTO observations VALUES (?, ?)", (digest, payload))
    ledger = KnowledgeLedger(path)
    observed = {**failed, "status": "AMBIGUOUS", "cycle": 2}
    ledger.record(observed)
    assert ledger.record(failed) == digest
    assert KnowledgeLedger(path).recover() == [failed, observed]


def test_failed_read_never_creates_missing_ledger(tmp_path):
    path = tmp_path / "missing?#.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        KnowledgeLedger(path).recover()
    assert not path.exists()


def test_concurrent_retries_preserve_each_distinct_report(tmp_path):
    ledger = KnowledgeLedger(tmp_path / "shared.sqlite")
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(ledger.record, [{"cycle": i % 6} for i in range(24)]))
    assert sorted(row["cycle"] for row in ledger.recover()) == list(range(6))


def test_process_exit_discards_only_uncommitted_observation(tmp_path):
    ledger = KnowledgeLedger(tmp_path / "interruption.sqlite")
    ledger.record({"status": "FAILED"})
    code = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("DELETE FROM observations")
os._exit(17)
"""
    result = subprocess.run([sys.executable, "-c", code, str(ledger.path)], check=False)
    assert result.returncode == 17
    assert ledger.recover() == [{"status": "FAILED"}]


def test_snapshot_includes_committed_wal_and_recovers_independently(tmp_path):
    ledger = KnowledgeLedger(tmp_path / "live?#.sqlite")
    backup = KnowledgeLedger(tmp_path / "recovered.sqlite")
    with closing(sqlite3.connect(ledger.path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        ledger.record({"status": "FAILED"})
        writer.execute("DELETE FROM observations")
        ledger.backup_to(backup.path)
        writer.rollback()
    ledger.record({"status": "VERIFIED"})
    with pytest.raises(FileExistsError):
        ledger.backup_to(backup.path)
    ledger.path.unlink()
    assert backup.recover() == [{"status": "FAILED"}]


def test_corruption_blocks_read_retry_and_backup(tmp_path):
    ledger = KnowledgeLedger(tmp_path / "live.sqlite")
    ledger.record({"cycle": 1})
    digest = ledger.record({"cycle": 2})
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute("UPDATE observations SET payload = '{}' WHERE digest = ?", (digest,))
    backup = tmp_path / "backup.sqlite"
    with pytest.raises(ValueError, match="integrity mismatch"):
        ledger.recover()
    with pytest.raises(ValueError, match="integrity mismatch"):
        ledger.record({"cycle": 2})
    with pytest.raises(ValueError, match="integrity mismatch"):
        ledger.backup_to(backup)
    assert not backup.exists()
