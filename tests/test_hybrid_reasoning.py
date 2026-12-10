import pytest

from garvis.hybrid_reasoning import rank_hybrid, select_targets
from garvis.probability_reasoning import rank_expected
from tests.test_probability_reasoning import questions


def test_cold_start():
    a = rank_hybrid(questions(), [])
    assert [q["target"] for q in a] == ["b", "a"]
    assert all(
        q["estimated_probability"] == .5 and q["requires_scope_approval"] is True
        for q in a
    )


def test_disagreement_and_bounds():
    obs = [
        {"trial_id": str(i), "target": "a",
         "outcome": "FAILED" if i < 40 else "VERIFIED_SOURCE"}
        for i in range(56)
    ]
    a = next(q for q in rank_hybrid(questions(), obs) if q["target"] == "a")
    old = next(q for q in rank_expected(questions(), obs) if q["target"] == "a")
    assert old["estimated_probability"] < a["estimated_probability"] < 1
    assert 0 < a["recent_weight"] <= 1


def test_ambiguity_and_duplicate():
    row = {"trial_id": "x", "target": "a", "outcome": "AMBIGUOUS"}
    assert rank_hybrid(questions(), [row]) == rank_hybrid(questions(), [])
    with pytest.raises(ValueError):
        rank_hybrid(questions(), [row, row])


def test_exploration_budget_and_rotation():
    r = rank_hybrid(questions(), [])
    assert select_targets(r, budget=1, round_index=0) == ["a"]
    assert select_targets(r, budget=1, round_index=5) == ["b"]
    assert select_targets(r, budget=1, round_index=1) == ["b"]
    assert len(set(select_targets(r, budget=2, round_index=0))) == 2


def test_no_authority_expansion():
    r = rank_hybrid(questions(), [])
    r[0]["requires_scope_approval"] = False
    with pytest.raises(ValueError):
        select_targets(r, budget=1, round_index=0)


@pytest.mark.parametrize("budget", [0, 3, True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        select_targets(rank_hybrid(questions(), []), budget=budget, round_index=0)


def test_one_pass_inputs():
    q = list(questions())
    obs = [{"trial_id": "1", "target": "a", "outcome": "VERIFIED_SOURCE"}]
    assert rank_hybrid(iter(q), iter(obs)) == rank_hybrid(q, obs)
