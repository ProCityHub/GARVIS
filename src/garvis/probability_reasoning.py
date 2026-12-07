"""Experimental expected-coverage ranking — Adrien D. Thomas / ProCityHub.
Synthetic and historical outcome counts only; never an authority or RSI score.
"""
from collections import defaultdict


def rank_expected(questions, observations):
    """Use a Beta(1,1) prior and distinct completed target-level observations.

    Ambiguous observations are preserved by callers but are not Bernoulli trials.
    Caller must establish evidence provenance, independence and comparability.
    """
    counts = defaultdict(lambda: [0, 0])
    seen = set()
    for row in observations:
        ident = row['trial_id']
        if type(ident) is not str or not ident or ident in seen:
            raise ValueError('unique observation ID required')
        seen.add(ident)
        outcome = row['outcome']
        if outcome not in ('VERIFIED_SOURCE', 'FAILED', 'AMBIGUOUS'):
            raise ValueError('unknown outcome')
        if outcome != 'AMBIGUOUS':
            counts[row['target']][0] += int(outcome == 'VERIFIED_SOURCE')
            counts[row['target']][1] += 1
    ranked = []
    targets = set()
    for question in questions:
        if (question.get('status') != 'PROPOSED_UNVERIFIED'
                or question.get('requires_scope_approval') is not True):
            raise ValueError('proposal provenance required')
        target = question['target']
        k = question['potential_coverage']
        if (type(target) is not str or target in targets or type(k) is not int or k < 1
                or k != len(set(map(tuple, question['edges'])))):
            raise ValueError('invalid unique coverage')
        targets.add(target)
        successes, trials = counts[target]
        probability = (successes + 1) / (trials + 2)
        ranked.append({**question, 'successes': successes, 'trials': trials,
                       'estimated_probability': probability,
                       'expected_coverage': k * probability})
    return sorted(ranked, key=lambda q: (-q['expected_coverage'], q['target']))
