"""Offline experimental ranking; Adrien D. Thomas / ProCityHub. No authority grant."""
from collections import defaultdict, deque
from .probability_reasoning import rank_expected


def rank_recent(questions, observations, *, window=16):
    """Use last window completed observations per target, in observed order."""
    if type(window) is not int or window < 1:
        raise ValueError('positive integer window required')
    # Validate all historical IDs/outcomes, even those outside the window.
    rank_expected(questions, observations)
    tails = defaultdict(lambda: deque(maxlen=window))
    for row in observations:
        if row['outcome'] != 'AMBIGUOUS':
            tails[row['target']].append(row)
    return rank_expected(questions, [r for tail in tails.values() for r in tail])
