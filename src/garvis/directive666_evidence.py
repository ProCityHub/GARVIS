"""Directive 666: independent numeric observation comparison.
Architect: Adrien D. Thomas / ProCityHub.
Pure standard-library prototype; source identity is not authentication.
"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Prediction:
    cycle_id: str
    target: float
    tolerance: float
    units: str
    frozen_at: float

@dataclass(frozen=True)
class Receipt:
    cycle_id: str
    actuator: str
    completed_at: float

@dataclass(frozen=True)
class Observation:
    cycle_id: str
    source: str
    value: float
    units: str
    observed_at: float
    uncertainty: float

def compare(prediction: Prediction, receipt: Receipt, observation: Observation):
    """Compare only; never authorize action or promote memory.
    An independent trusted acquisition boundary must authenticate these records.
    """
    p, a, o = prediction, receipt, observation
    hold = {"status": "AMBIGUOUS", "error": None}
    if not p.cycle_id or p.cycle_id != a.cycle_id or p.cycle_id != o.cycle_id:
        return hold
    if not a.actuator or not o.source or a.actuator == o.source:
        return hold
    if not p.units or p.units != o.units:
        return hold
    numbers = (p.target, p.tolerance, p.frozen_at, a.completed_at,
               o.value, o.observed_at, o.uncertainty)
    try:
        if not all(type(v) in (int, float) and isfinite(v) for v in numbers):
            return hold
    except OverflowError:
        return hold
    if p.tolerance < 0 or o.uncertainty < 0:
        return hold
    if not p.frozen_at < a.completed_at < o.observed_at:
        return hold
    error = o.value - p.target
    if not isfinite(error):
        return hold
    magnitude = abs(error)
    if magnitude + o.uncertainty <= p.tolerance:
        verdict = "WITHIN_TOLERANCE"
    elif magnitude - o.uncertainty > p.tolerance:
        verdict = "OUTSIDE_TOLERANCE"
    else:
        verdict = "AMBIGUOUS"
    return {"status": verdict, "error": error}
