import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from garvis.authority_audit import AuthorityAudit
from garvis.creator_authority import CreatorAuthority
from garvis.self_authority import GarvisSelfAuthority
from garvis.stage_gate import ProtectedAction


def decide(a, action='reason', key='one', c=None, s=None):
    return a.decide(
        key, action, 'offline_source_research',
        c or CreatorAuthority(), s or GarvisSelfAuthority(),
    )


def test_allow_restart(tmp_path):
    p = tmp_path / 'a.db'
    r = decide(AuthorityAudit(p))
    assert r['decision'] == 'ALLOW'
    assert AuthorityAudit(p).recover(r['hash']) == [r]


@pytest.mark.parametrize('action', list(ProtectedAction))
def test_protected(tmp_path, action):
    r = decide(AuthorityAudit(tmp_path / 'a.db'), action.value)
    assert r['decision'] == 'REVIEW_REQUIRED' and r['approval_reference'] is None


def test_denial(tmp_path):
    assert decide(
        AuthorityAudit(tmp_path / 'a.db'), c=CreatorAuthority(enabled=False)
    )['decision'] == 'DENY'


def test_unknown_not_retained(tmp_path):
    a = AuthorityAudit(tmp_path / 'a.db')
    assert decide(a, 'secret-example')['action'] == 'UNKNOWN'
    assert 'secret-example' not in str(a.recover())


def test_duplicate(tmp_path):
    a = AuthorityAudit(tmp_path / 'a.db')
    decide(a)
    with pytest.raises(ValueError):
        decide(a)
    assert len(a.recover()) == 1


def test_tamper(tmp_path):
    p = tmp_path / 'a.db'
    a = AuthorityAudit(p)
    decide(a)
    with sqlite3.connect(p) as db:
        db.execute("UPDATE decisions SET hash='bad'")
    with pytest.raises(ValueError):
        a.recover()


def test_tail_loss(tmp_path):
    p = tmp_path / 'a.db'
    a = AuthorityAudit(p)
    decide(a)
    r = decide(a, key='two')
    with sqlite3.connect(p) as db:
        db.execute('DELETE FROM decisions WHERE seq=2')
    with pytest.raises(ValueError):
        a.recover(r['hash'])


def test_concurrent(tmp_path):
    a = AuthorityAudit(tmp_path / 'a.db')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: decide(a, key=str(i)), range(8)))
    assert len(a.recover()) == 8


def test_write_failure(tmp_path):
    p = tmp_path / 'a.db'
    a = AuthorityAudit(p)
    with sqlite3.connect(p) as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON decisions "
            "BEGIN SELECT RAISE(ABORT,'injected'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        decide(a)
    assert not a.recover()
