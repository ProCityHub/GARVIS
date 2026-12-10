"""Proposal-only experimental estimator — Adrien D. Thomas / ProCityHub."""
from .probability_reasoning import rank_expected
from .adaptive_reasoning import rank_recent


def rank_hybrid(questions, observations, *, window=16):
    """Blend recent and cumulative estimates; no new read or authority grant."""
    questions = tuple(questions)
    observations = tuple(observations)
    cumulative = rank_expected(questions, observations)
    recent = {q['target']: q for q in rank_recent(questions, observations, window=window)}
    out = []
    for q in cumulative:
        r = recent[q['target']]
        # A bounded, preselected heuristic: disagreement increases recent weight.
        delta = abs(r['estimated_probability'] - q['estimated_probability'])
        weight = min(1.0, 2 * delta) * min(1.0, r['trials'] / window)
        p = (1-weight)*q['estimated_probability'] + weight*r['estimated_probability']
        out.append({**q, 'estimated_probability': p, 'recent_weight': weight,
                    'expected_coverage': q['potential_coverage'] * p})
    return sorted(out, key=lambda q: (-q['expected_coverage'], q['target']))


def select_targets(ranking, *, budget, round_index, exploration_period=5):
    """Reserve one slot every fifth round, cycling through eligible targets."""
    names = sorted(q['target'] for q in ranking)
    if (type(budget) is not int or not 1 <= budget <= len(names)
            or type(round_index) is not int or round_index < 0
            or type(exploration_period) is not int or exploration_period < 1
            or len(names) != len(set(names))):
        raise ValueError('invalid selection parameters')
    if any(q.get('requires_scope_approval') is not True or q.get('status') != 'PROPOSED_UNVERIFIED' for q in ranking):
        raise ValueError('proposal provenance required')
    ordered = [q['target'] for q in ranking]
    if round_index % exploration_period == 0:
        explore = names[(round_index // exploration_period) % len(names)]
        return [explore] + [t for t in ordered if t != explore][:budget-1]
    return ordered[:budget]
