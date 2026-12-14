import pytest

from garvis.brain_binding import HeartbeatBrainBinding
from garvis.creator_authority import CreatorAuthority
from garvis.durable_frontier import DurableFrontier
from garvis.self_authority import GarvisSelfAuthority
from tests.test_research_scheduler import make


def drain(s):
    c, a = CreatorAuthority(), GarvisSelfAuthority()
    f = DurableFrontier(s, c, a)
    b = HeartbeatBrainBinding()
    for _ in range(10):
        f.tick(b, c, a)
        if f.exhausted:
            break
    assert f.exhausted
    return f, c, a, b


def test_restart_idle_and_explicit_resume(tmp_path):
    s = make(tmp_path)
    f, c, a, b = drain(s)
    s.close()
    s = make(tmp_path)
    f = DurableFrontier(s, c, a)
    assert f.exhausted
    assert f.tick(b, c, a) is None
    f.resume()
    r = f.tick(HeartbeatBrainBinding(), c, a)
    assert not r['new_reports'] and r['history_count'] == 1 and f.exhausted
    s.close()


def test_missing_evidence(tmp_path):
    s = make(tmp_path)
    f, c, a, b = drain(s)
    s.close()
    (tmp_path / 'knowledge.sqlite').unlink()
    s = make(tmp_path)
    with pytest.raises(ValueError):
        DurableFrontier(s, c, a)
    s.close()


def test_changed_policy(tmp_path):
    s = make(tmp_path)
    f, c, a, b = drain(s)
    with pytest.raises(ValueError):
        f.tick(b, CreatorAuthority(enabled=False), a)
    s.close()


def test_stopped(tmp_path):
    s = make(tmp_path)
    f, c, a, b = drain(s)
    s.stop()
    with pytest.raises(RuntimeError):
        f.tick(b, c, a)
    s.close()


def test_modified_ledger(tmp_path):
    s = make(tmp_path)
    f, c, a, b = drain(s)
    s.close()
    with (tmp_path / 'authority.sqlite').open('ab') as p:
        p.write(b'changed')
    s = make(tmp_path)
    with pytest.raises(ValueError):
        DurableFrontier(s, c, a)
    s.close()
