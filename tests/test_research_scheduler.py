from pathlib import Path

import pytest

from garvis.authority_audit import AuthorityAudit
from garvis.brain_binding import HeartbeatBrainBinding
from garvis.creator_authority import CreatorAuthority
from garvis.knowledge_map import blob_id
from garvis.research_scheduler import ResearchScheduler
from garvis.self_authority import GarvisSelfAuthority

ROOT = Path(__file__).resolve().parents[1] / 'src' / 'garvis'
PINS = {
    n: blob_id((ROOT / (n + '.py')).read_bytes())
    for n in ('article_xix_learning', 'article_xix_math')
}


def make(tmp, **kw):
    return ResearchScheduler(ROOT, 'article_xix_learning', PINS, tmp, **kw)


def tick(s):
    return s.tick(HeartbeatBrainBinding(), CreatorAuthority(), GarvisSelfAuthority())


def test_restart(tmp_path):
    s = make(tmp_path)
    a = tick(s)
    s.close()
    s = make(tmp_path)
    b = tick(s)
    s.close()
    assert len(a['new_reports']) == 1 and not b['new_reports'] and b['history_count'] == 1
    rows = AuthorityAudit(tmp_path / 'authority.sqlite').recover()
    hashes = {r['hash'] for r in rows if r['action'] == 'source_read' and r['decision'] == 'ALLOW'}
    assert a['new_reports'][0]['raw_pre']['authority_hash'] in hashes
    assert a['new_reports'][0]['raw_post']['authority_hash'] in hashes
    assert not b['rsi_updated']


@pytest.mark.parametrize('who', ['creator', 'self'])
def test_read_denied(tmp_path, who):
    s = make(tmp_path)
    c = CreatorAuthority()
    a = GarvisSelfAuthority()
    if who == 'creator':
        c = c.restrict(tuple(x for x in c.allowed_actions if x != 'inspect'))
    else:
        a = a.restrict(tuple(x for x in a.allowed_actions if x != 'observe'))
    with pytest.raises(PermissionError):
        s.tick(HeartbeatBrainBinding(), c, a)
    assert any(
        r['action'] == 'source_read' and r['decision'] == 'DENY'
        for r in AuthorityAudit(tmp_path / 'authority.sqlite').recover()
    )
    s.close()


def test_lease(tmp_path):
    s = make(tmp_path)
    with pytest.raises(BlockingIOError):
        make(tmp_path)
    s.close()
    make(tmp_path).close()


def test_stop(tmp_path):
    s = make(tmp_path)
    s.stop()
    with pytest.raises(RuntimeError):
        tick(s)
    s.close()


def test_size(tmp_path):
    s = make(tmp_path, max_bytes=1)
    with pytest.raises(ValueError):
        tick(s)
    s.close()


def test_storage(tmp_path):
    s = make(tmp_path, storage_budget=1)
    with pytest.raises(RuntimeError):
        tick(s)
    s.close()


def test_audit_failure(tmp_path, monkeypatch):
    s = make(tmp_path)

    def fail(*a, **k):
        raise OSError('injected')

    monkeypatch.setattr(AuthorityAudit, 'decide', fail)
    with pytest.raises(OSError):
        tick(s)
    assert not (tmp_path / 'knowledge.sqlite').exists()
    s.close()


def test_interrupted_audited_recovery(tmp_path, monkeypatch):
    import sqlite3

    from garvis.heartbeat_kernel import _hash
    from garvis.knowledge_persistence import KnowledgeLedger

    s = make(tmp_path)
    with monkeypatch.context() as m:
        def interrupt(*a, **kw):
            raise RuntimeError('injected knowledge interruption')

        m.setattr(KnowledgeLedger, 'record', interrupt)
        with pytest.raises(RuntimeError, match='injected knowledge interruption'):
            tick(s)
    s.close()
    with sqlite3.connect(tmp_path / 'research_predictions.sqlite') as db:
        assert db.execute('select count(*) from results').fetchone()[0] == 1
    s = make(tmp_path)
    b = tick(s)
    s.close()
    assert not b['new_reports'] and b['history_count'] == 1
    report = KnowledgeLedger(tmp_path / 'knowledge.sqlite').recover()[0]
    assert _hash(report['prediction']) == report['prediction_sha256']
    rows = AuthorityAudit(tmp_path / 'authority.sqlite').recover()
    assert report['raw_post']['authority_hash'] in {
        r['hash'] for r in rows if r['action'] == 'source_read' and r['decision'] == 'ALLOW'
    }
    assert b['brain_prediction'] == ('verified_import_relationship', 1.0)
    s = make(tmp_path)
    brain = HeartbeatBrainBinding()
    a = GarvisSelfAuthority()
    a = a.restrict(tuple(x for x in a.allowed_actions if x != 'learn'))
    with pytest.raises(PermissionError, match='learn'):
        s.tick(brain, CreatorAuthority(), a)
    assert not brain.engine.effects
    s.close()
