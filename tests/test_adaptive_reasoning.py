import pytest

from garvis.adaptive_reasoning import rank_recent
from garvis.probability_reasoning import rank_expected
from tests.test_probability_reasoning import questions


def obs(i, outcome, target='a'):
    return {'trial_id': str(i), 'target': target, 'outcome': outcome}


def test_recent_reacts_to_shift():
    history = [obs(i, 'FAILED') for i in range(20)] + [
        obs(i, 'VERIFIED_SOURCE') for i in range(20, 24)
    ]
    a = next(q for q in rank_recent(questions(), history, window=4) if q['target'] == 'a')
    assert a['estimated_probability'] == 5 / 6 and a['trials'] == 4
    assert a['estimated_probability'] > next(
        q for q in rank_expected(questions(), history) if q['target'] == 'a'
    )['estimated_probability']
    assert a['requires_scope_approval'] is True


def test_ambiguous_not_window_slot():
    history = [obs(1, 'VERIFIED_SOURCE'), obs(2, 'AMBIGUOUS'), obs(3, 'AMBIGUOUS')]
    assert next(
        q for q in rank_recent(questions(), history, window=1) if q['target'] == 'a'
    )['estimated_probability'] == 2 / 3


@pytest.mark.parametrize('window', [0, -1, True, 1.5])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        rank_recent(questions(), [], window=window)


def test_duplicate_even_outside_window():
    with pytest.raises(ValueError):
        rank_recent(
            questions(), [obs(1, 'FAILED'), obs(1, 'FAILED'), obs(2, 'VERIFIED_SOURCE')],
            window=1,
        )


def test_empty_matches_baseline():
    assert rank_recent(questions(), []) == rank_expected(questions(), [])
