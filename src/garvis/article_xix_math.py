"""Article XIX numerical boundary, attributed to Adrien D. Thomas.

Model arithmetic only; a score never establishes empirical verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import frexp, isfinite, ldexp, sqrt

PHI = (1 + sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2


def positive(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("a positive finite numeric value is required")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError("measurement exceeds the finite float range") from exc
    if not isfinite(converted) or converted <= 0:
        raise ValueError("a positive finite numeric value is required")
    return converted


@dataclass(frozen=True)
class Measurement:
    value: float
    definition: str
    scale: str
    source: str
    observed_at: str

    def __post_init__(self) -> None:
        positive(self.value)
        for item in (self.definition, self.scale, self.source, self.observed_at):
            if not isinstance(item, str) or not item.strip():
                raise ValueError("measurement provenance is required")


def lattice_c(observer: float, actor: float, bridge: float) -> float:
    """C = O * A**ALPHA * B**BETA for positive finite inputs.

    Single arithmetic implementation of the canonical product. ``lattice_law``
    is this product after measurement provenance is checked. There is no
    epsilon floor: missing, zero, negative, and nonfinite inputs raise.
    """
    # Multiply mantissas first so an intermediate float cannot overflow
    # or underflow before the third factor restores the product's scale.
    observer = positive(observer)
    actor = positive(actor)
    bridge = positive(bridge)
    o, oe = frexp(observer)
    a, ae = frexp(actor**ALPHA)
    b, be = frexp(bridge**BETA)
    try:
        return positive(ldexp(o * a * b, oe + ae + be))
    except OverflowError as exc:
        raise ValueError("lattice result exceeds the finite float range") from exc


def lattice_law(observer: Measurement, actor: Measurement, bridge: Measurement) -> float:
    """C = O * A**alpha * B**beta, for explicitly sourced positive inputs."""
    return lattice_c(observer.value, actor.value, bridge.value)


@dataclass(frozen=True)
class RSITransition:
    previous: float
    candidate: float | None
    next_state: float
    verification: str
    updated: bool


def rsi_transition(
    previous: float,
    coherence: float | None,
    verification: str,
) -> RSITransition:
    """Pure transition: caller supplies independently established verification."""
    previous = positive(previous)
    if verification not in ("VERIFIED", "FAILED", "AMBIGUOUS"):
        raise ValueError("unknown verification status")
    candidate = (
        positive(previous**BETA * positive(coherence)**ALPHA)
        if coherence is not None else None
    )
    accepted = verification == "VERIFIED" and candidate is not None
    return RSITransition(
        previous, candidate, candidate if accepted and candidate is not None else previous,
        verification, accepted,
    )
