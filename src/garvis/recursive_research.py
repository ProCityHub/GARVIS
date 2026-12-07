"""Bounded offline research and transactional model replay — Adrien D. Thomas / ProCityHub."""
from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
from pathlib import Path
from time import perf_counter_ns, time_ns

from .article_xix_learning import replay_math
from .article_xix_math import positive
from .knowledge_map import investigate, blob_id
from .knowledge_persistence import KnowledgeLedger


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


class ModelReplayJournal:
    """Separate model-only RSI state; atomic event deduplication and transition."""

    def __init__(self, path: Path, initial: float):
        self.path = Path(path)
        initial = positive(initial)
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS model_state (id INTEGER PRIMARY KEY CHECK(id=1), value REAL NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS model_events (event_id TEXT PRIMARY KEY, request TEXT NOT NULL, report TEXT NOT NULL)')
            db.execute('INSERT OR IGNORE INTO model_state VALUES (1, ?)', (initial,))

    def apply(self, event_id: str, witness: dict, outcome: str, *, model_verified: bool) -> dict:
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError('event identity required')
        if outcome not in ('VERIFIED', 'FAILED', 'AMBIGUOUS'):
            raise ValueError('unknown outcome')
        if type(model_verified) is not bool:
            raise ValueError('explicit boolean required')
        request = canonical({'witness': witness, 'outcome': outcome, 'model_verified': model_verified})
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT request, report FROM model_events WHERE event_id=?', (event_id,)).fetchone()
            if existing:
                if existing[0] != request:
                    raise ValueError('event identity reused with different evidence')
                return json.loads(existing[1])
            previous = db.execute('SELECT value FROM model_state WHERE id=1').fetchone()[0]
            report = replay_math(previous, witness, model_verified, outcome=outcome)
            report['scope'] = 'MATHEMATICAL_MODEL_ONLY'
            report['original_outcome'] = outcome
            db.execute('UPDATE model_state SET value=? WHERE id=1', (report['next_state'],))
            db.execute('INSERT INTO model_events VALUES (?,?,?)', (event_id, request, canonical(report)))
            return report

    def current(self) -> float:
        with sqlite3.connect(self.path) as db:
            return db.execute('SELECT value FROM model_state WHERE id=1').fetchone()[0]


def propagate(root: Path, seed: str, pins: dict[str, str], ledger_path: Path, *, max_steps: int = 8) -> dict:
    """Follow verified local import edges, bounded by caller-pinned source files."""
    if type(max_steps) is not int or not 1 <= max_steps <= 64:
        raise ValueError('bounded step count required')
    if seed not in pins or any(not k.isidentifier() for k in pins):
        raise ValueError('explicit local module pins required')
    root = Path(root).resolve()
    ledger = KnowledgeLedger(ledger_path)
    pending = [seed]
    visited = set()
    reports = []
    while pending and len(reports) < max_steps:
        origin = pending.pop(0)
        path = root / (origin + '.py')
        if path.is_symlink() or not path.is_file():
            ledger.record({'status': 'AMBIGUOUS', 'module': origin, 'reason': 'missing or symlink source', 'observed_at_ns': time_ns()})
            continue
        data = path.read_bytes()
        if blob_id(data) != pins[origin]:
            ledger.record({'status': 'AMBIGUOUS', 'module': origin, 'reason': 'source pin mismatch', 'observed_at_ns': time_ns()})
            continue
        targets = sorted({node.module for node in ast.parse(data).body if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module in pins and node.module != origin})
        for target in targets:
            edge = (origin, target)
            if edge in visited:
                continue
            if len(reports) >= max_steps:
                break
            visited.add(edge)
            report = investigate(root, origin, target, pins)
            ledger.record(report)
            reports.append(report)
            if report['status'] == 'VERIFIED_SOURCE':
                pending.append(target)
    return {'reports': reports, 'next_question': next((r['next_question'] for r in reversed(reports) if r['status'] == 'VERIFIED_SOURCE'), 'Which pinned observation is missing?'), 'scope': 'SOURCE_ONLY', 'rsi_updated': False}
