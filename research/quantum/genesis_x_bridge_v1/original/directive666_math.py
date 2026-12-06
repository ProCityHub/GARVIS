"""Directive 666 native mathematical contract.
Framework architect: Adrien D. Thomas / ProCityHub.
Standard library only. Empirical Lattice Law remains HYPOTHESIS_UNDER_TEST.
"""
import math

PHI = (1 + math.sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2

def positive(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False

def coherence(observer, actor, bridge):
    """Return None for undefined or unrepresentable scalar; never clamp inputs."""
    if not all(positive(v) for v in (observer, actor, bridge)):
        return None
    try:
        result = math.exp(math.log(observer) + ALPHA * math.log(actor) + BETA * math.log(bridge))
    except OverflowError:
        return None
    return result if positive(result) else None

def next_rsi(previous, scalar, *, verification):
    """Pure candidate transition; caller must supply independently verified status."""
    if verification != "VERIFIED" or not positive(previous) or not positive(scalar):
        return previous
    try:
        result = math.exp(BETA * math.log(previous) + ALPHA * math.log(scalar))
    except OverflowError:
        return previous
    return result if positive(result) else previous
