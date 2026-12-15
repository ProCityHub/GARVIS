"""Offline durable exhaustion policy — Adrien D. Thomas / ProCityHub.
Single scheduler owner; checkpoint is an idle hint, never authority or knowledge.
"""
import hashlib
import json
import sqlite3
from pathlib import Path
from .authority_audit import digest

FILES = ('authority.sqlite', 'knowledge.sqlite', 'research_predictions.sqlite', 'research_queue.sqlite')

class DurableFrontier:
    def __init__(self, scheduler, creator, self_authority):
        self.scheduler = scheduler
        self.path = scheduler.state / 'frontier-state.sqlite'
        self.scope = digest({'root': str(scheduler.root), 'seed': scheduler.seed,
                             'pins': dict(scheduler.pins), 'creator': creator.sha256,
                             'self': self_authority.sha256})
        self.exhausted = False
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), scope TEXT NOT NULL, evidence TEXT NOT NULL)')
            row = db.execute('SELECT scope,evidence FROM checkpoint WHERE id=1').fetchone()
        if row:
            if row[0] != self.scope or json.loads(row[1]) != self._evidence():
                raise ValueError('idle checkpoint scope or evidence changed; review required')
            self.exhausted = True

    def _evidence(self):
        result = {}
        for name in FILES:
            p = self.scheduler.state / name
            if p.is_symlink() or not p.is_file():
                raise ValueError('idle evidence missing or symlink')
            if any(Path(str(p)+suffix).exists() for suffix in ('-wal','-journal')):
                raise ValueError('unsettled evidence database')
            result[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return result

    def tick(self, brain, creator, self_authority):
        current = digest({'root': str(self.scheduler.root), 'seed': self.scheduler.seed,
                          'pins': dict(self.scheduler.pins), 'creator': creator.sha256,
                          'self': self_authority.sha256})
        if current != self.scope:
            raise ValueError('scope or policy changed; review required')
        if self.scheduler.closed or self.scheduler.stopped:
            raise RuntimeError('scheduler stopped')
        if self.exhausted:
            return None
        result = self.scheduler.tick(brain, creator, self_authority)
        if not result['new_reports']:
            evidence = json.dumps(self._evidence(), sort_keys=True)
            with sqlite3.connect(self.path) as db:
                db.execute('INSERT INTO checkpoint VALUES (1,?,?)', (self.scope,evidence))
            self.exhausted = True
        return result

    def resume(self):
        """Explicit local recheck of same pinned scope; no new permission."""
        if self.scheduler.closed or self.scheduler.stopped:
            raise RuntimeError('scheduler stopped')
        with sqlite3.connect(self.path) as db:
            # Keep old evidence in the archive prior to explicit resume.
            db.execute('CREATE TABLE IF NOT EXISTS history (scope TEXT,evidence TEXT)')
            db.execute('INSERT INTO history SELECT scope,evidence FROM checkpoint')
            db.execute('DELETE FROM checkpoint')
        self.exhausted = False
