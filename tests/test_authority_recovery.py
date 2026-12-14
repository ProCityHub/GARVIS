"""Historical source permission recovery regression — Adrien D. Thomas / ProCityHub."""
import json
import sqlite3

import pytest

from garvis.authority_audit import AuthorityAudit, canonical, digest
from garvis.heartbeat_kernel import _hash
from tests.test_research_scheduler import make, tick


@pytest.mark.parametrize('mode', [
    'missing_ledger', 'wrong_reference', 'wrong_action', 'denied',
    'wrong_scope', 'wrong_binding', 'duplicate_reference',
])
def test_invalid_history(tmp_path, mode):
    s = make(tmp_path)
    tick(s)
    s.close()
    ap = tmp_path / 'authority.sqlite'
    pp = tmp_path / 'research_predictions.sqlite'
    if mode == 'missing_ledger':
        ap.unlink()
    elif mode in ('wrong_reference', 'duplicate_reference'):
        with sqlite3.connect(pp) as db:
            p = json.loads(db.execute('select payload_json from frozen_predictions').fetchone()[0])
            r = json.loads(db.execute('select payload_json from results').fetchone()[0])
            r['verification']['research_raw_post']['authority_hash'] = (
                '0' * 64 if mode == 'wrong_reference' else p['raw_pre']['authority_hash']
            )
            db.execute('update results set payload_json=?', (json.dumps(r),))
    else:
        # Rebuild a locally consistent chain with an inconsistent historical decision.
        rows = AuthorityAudit(ap).recover()
        with sqlite3.connect(pp) as db:
            p = json.loads(db.execute('select payload_json from frozen_predictions').fetchone()[0])
            old = p['raw_pre']['authority_hash']
            r = json.loads(db.execute('select payload_json from results').fetchone()[0])
            postold = r['verification']['research_raw_post']['authority_hash']
            mapping = {}
            prev = '0' * 64
            with sqlite3.connect(ap) as ad:
                for row in rows:
                    oldhash = row.pop('hash')
                    row['prior_hash'] = prev
                    if oldhash == old:
                        k, v = {
                            'wrong_action': ('action', 'reason'), 'denied': ('decision', 'DENY'),
                            'wrong_scope': ('scope', 'other'),
                            'wrong_binding': ('evidence_ref', '0' * 64),
                        }[mode]
                        row[k] = v
                    h = digest(row)
                    mapping[oldhash] = h
                    prev = h
                    ad.execute(
                        'update decisions set payload=?,hash=? where seq=?',
                        (canonical(row), h, row['sequence']),
                    )
            p['raw_pre']['authority_hash'] = mapping[old]
            r['verification']['research_raw_post']['authority_hash'] = mapping[postold]
            db.execute(
                'update frozen_predictions set payload_json=?,payload_sha256=?',
                (json.dumps(p), _hash(p)),
            )
            db.execute('update results set payload_json=?', (json.dumps(r),))
    # Force reconstruction from original heartbeat rather than existing knowledge.
    (tmp_path / 'knowledge.sqlite').unlink()
    s = make(tmp_path)
    try:
        with pytest.raises(ValueError, match='original source authority evidence'):
            tick(s)
        assert not (tmp_path / 'knowledge.sqlite').exists()
    finally:
        s.close()
