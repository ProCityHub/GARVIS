"""Historical stage evidence and time ordering, offline only."""
import json
import sqlite3

import pytest

from garvis.authority_audit import AuthorityAudit
from tests.test_research_scheduler import make, tick


def test_original_stage_evidence(tmp_path):
    s = make(tmp_path)
    a = tick(s)
    s.close()
    r = a['new_reports'][0]
    rows = {x['hash']: x for x in AuthorityAudit(tmp_path / 'authority.sqlite').recover()}
    assert rows[r['raw_post']['planning_authority_hash']]['action'] == 'plan'
    assert rows[r['verification']['verification_authority_hash']]['action'] == 'verify'
    s = make(tmp_path)
    b = tick(s)
    s.close()
    assert b['history_count'] == 1 and not b['new_reports']


@pytest.mark.parametrize('kind', [
    'missing_plan', 'missing_verify', 'wrong_plan', 'wrong_verify', 'early_post', 'late_pre',
])
def test_bad_stage_history(tmp_path, kind):
    s = make(tmp_path)
    tick(s)
    s.close()
    from garvis.authority_audit import canonical, digest
    from garvis.heartbeat_kernel import _hash

    with sqlite3.connect(tmp_path / 'research_predictions.sqlite') as db:
        p = json.loads(db.execute('select payload_json from frozen_predictions').fetchone()[0])
        r = json.loads(db.execute('select payload_json from results').fetchone()[0])
        v = r['verification']
        post = v['research_raw_post']
        if kind == 'missing_plan':
            post.pop('planning_authority_hash')
        elif kind == 'missing_verify':
            v.pop('verification_authority_hash')
        elif kind == 'wrong_plan':
            post['planning_authority_hash'] = post['authority_hash']
        elif kind == 'wrong_verify':
            v['verification_authority_hash'] = post['authority_hash']
        else:
            # Re-chain fixture authority records with deliberately false times.
            ap = tmp_path / 'authority.sqlite'
            rows = AuthorityAudit(ap).recover()
            mapping = {}
            prev = '0' * 64
            target = (
                post['authority_hash'] if kind == 'early_post' else p['raw_pre']['authority_hash']
            )
            with sqlite3.connect(ap) as ad:
                for row in rows:
                    old = row.pop('hash')
                    row['prior_hash'] = prev
                    if old == target:
                        row['utc'] = '2099-01-01T00:00:00+00:00'
                    h = digest(row)
                    mapping[old] = h
                    prev = h
                    ad.execute(
                        'update decisions set payload=?,hash=? where seq=?',
                        (canonical(row), h, row['sequence']),
                    )
            p['raw_pre']['authority_hash'] = mapping[p['raw_pre']['authority_hash']]
            post['authority_hash'] = mapping[post['authority_hash']]
            post['planning_authority_hash'] = mapping[post['planning_authority_hash']]
            v['verification_authority_hash'] = mapping[v['verification_authority_hash']]
            db.execute(
                'update frozen_predictions set payload_json=?,payload_sha256=?',
                (json.dumps(p), _hash(p)),
            )
        db.execute('update results set payload_json=?', (json.dumps(r),))
    (tmp_path / 'knowledge.sqlite').unlink()
    s = make(tmp_path)
    try:
        with pytest.raises(ValueError):
            tick(s)
        assert not (tmp_path / 'knowledge.sqlite').exists()
    finally:
        s.close()
