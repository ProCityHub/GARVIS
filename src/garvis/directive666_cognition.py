"""Bounded native cognitive interfaces. Architect: Adrien D. Thomas.
Synthetic arithmetic only; no empirical verification or action authority.
"""
from dataclasses import dataclass
from .directive666_math import coherence, positive


@dataclass(frozen=True)
class BrainPrediction:
    coherence: float | None
    previous: float | None


def brain(observer, actor, bridge, previous=None):
    if previous is not None and not positive(previous):
        raise ValueError('invalid previous RSI')
    return BrainPrediction(coherence(observer, actor, bridge), previous)


def will(prediction):
    """Propose internal simulation only; not permission to act."""
    return {'goal': 'COMPARE_CANDIDATE' if prediction.coherence is not None else 'REQUEST_VALID_INPUT',
            'execution_authorized': False}


def judgment(prediction):
    """No independent observation exists in this synthetic interface."""
    return {'status': 'AMBIGUOUS', 'next_state': prediction.previous,
            'empirical_verified': False}
