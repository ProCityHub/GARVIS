import pytest

from garvis.research_reasoning import rank_questions, realized_coverage


def p(origin, target, symbols):
    return {
        'origin': origin, 'target': target, 'symbols': symbols,
        'status': 'PROPOSED_UNVERIFIED', 'requires_scope_approval': True,
    }


def r(origin, target, symbols, outcome='VERIFIED_SOURCE'):
    return {
        'origin': origin, 'target': target,
        'knowledge': [{'symbol': s} for s in symbols], 'outcome': outcome,
    }


def test_rank_unique_and_grouped():
    a = p('a', 'z', ['x', 'x'])
    b = p('b', 'z', ['x'])
    c = p('a', 'b', ['x'])
    q = rank_questions([a, b, c, a], [])
    assert [x['target'] for x in q] == ['z', 'b'] and q[0]['potential_coverage'] == 2
    assert q[0]['requires_scope_approval'] is True


def test_verified_excluded_failed_not_excluded():
    ps = [p('a', 'z', ['x', 'y'])]
    rs = [r('a', 'z', ['x']), r('a', 'z', ['y'], 'FAILED')]
    q = rank_questions(ps, rs)[0]
    assert q['potential_coverage'] == 1
    assert realized_coverage(q, rs) == 0
    assert realized_coverage(q, rs + [r('a', 'z', ['y'])]) == 1


def test_empty_and_bad_provenance():
    assert rank_questions([], []) == []
    with pytest.raises(ValueError):
        rank_questions([dict(p('a', 'b', ['x']), requires_scope_approval=False)], [])
