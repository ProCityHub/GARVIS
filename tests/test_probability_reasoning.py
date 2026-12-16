import pytest

from garvis.probability_reasoning import rank_expected
from garvis.research_reasoning import rank_questions


def questions():
    return rank_questions([
        {
            'origin': 'seed', 'target': t, 'symbols': [str(i) for i in range(n)],
            'status': 'PROPOSED_UNVERIFIED', 'requires_scope_approval': True,
        }
        for t, n in [('a', 2), ('b', 4)]
    ], [])


def test_cold_start_is_coverage_order():
    ranked = rank_expected(questions(), [])
    assert [q['target'] for q in ranked] == ['b', 'a']
    assert ranked[0]['estimated_probability'] == 0.5
    assert ranked[0]['requires_scope_approval'] is True


def test_prior_data_changes_order():
    obs = [
        {'trial_id': f'{t}{i}', 'target': t, 'outcome': o}
        for t, o in [('a', 'VERIFIED_SOURCE'), ('b', 'FAILED')] for i in range(10)
    ]
    ranked = rank_expected(questions(), obs)
    assert ranked[0]['target'] == 'a'
    assert ranked[0]['estimated_probability'] == 11 / 12
    assert ranked[1]['estimated_probability'] == 1 / 12


def test_ambiguous_not_negative():
    ranked = rank_expected(questions(), [{'trial_id': 'x', 'target': 'a', 'outcome': 'AMBIGUOUS'}])
    a = next(q for q in ranked if q['target'] == 'a')
    assert a['trials'] == 0 and a['estimated_probability'] == .5


def test_duplicate_observation_rejected():
    row = {'trial_id': 'x', 'target': 'a', 'outcome': 'FAILED'}
    with pytest.raises(ValueError):
        rank_expected(questions(), [row, row])


def test_bad_provenance_rejected():
    q = questions()[0]
    q['requires_scope_approval'] = False
    with pytest.raises(ValueError):
        rank_expected([q], [])
