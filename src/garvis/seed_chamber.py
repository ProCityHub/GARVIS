"""Seedling Chamber pure-math addressing (research-only).

Origin/architecture: Adrien D. Thomas / ProCityHub.

Defined structure: one neutral seed at the centre, six directions,
six chambers deep per direction = 36 outer chambers, aggregate
address weight 1 + ... + 36 = 666. Chamber count is not weight.

Not defined, and deliberately not invented here: wall transfer
functions, corner valves, coupling, phase, routing, colour-to-
direction/weight assignment, identity-Actor numeric value, and the
state-transition function. Stage-2/runtime wiring is not approved;
this module is addressing arithmetic with tests only. The neutral
seed address (0.0) is an address, never a zero OAB input: canonical
OAB inputs remain finite and strictly positive.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

DIRECTIONS = 6
DEPTH = 6
OUTER_CHAMBERS = DIRECTIONS * DEPTH  # 36
AGGREGATE_WEIGHT = OUTER_CHAMBERS * (OUTER_CHAMBERS + 1) // 2  # 666
SEED_ADDRESS = 0.0


class Direction(Enum):
    """Six chamber directions (names are addresses, not physics)."""

    D1 = 1
    D2 = 2
    D3 = 3
    D4 = 4
    D5 = 5
    D6 = 6


@dataclass(frozen=True)
class Chamber:
    """One outer chamber address: direction, depth 1..6, weight 1..36."""

    direction: Direction
    depth: int

    def __post_init__(self) -> None:
        if not 1 <= self.depth <= DEPTH:
            raise ValueError("depth must be within 1..6")

    @property
    def weight(self) -> int:
        """Unique address weight in 1..36 (direction-major order)."""
        return (self.direction.value - 1) * DEPTH + self.depth


def all_chambers() -> tuple[Chamber, ...]:
    """All 36 outer chambers in weight order."""
    return tuple(
        Chamber(direction, depth)
        for direction in Direction
        for depth in range(1, DEPTH + 1)
    )


def chamber_by_weight(weight: int) -> Chamber:
    """Inverse addressing: weight 1..36 -> chamber."""
    if not 1 <= weight <= OUTER_CHAMBERS:
        raise ValueError("weight must be within 1..36")
    direction = Direction((weight - 1) // DEPTH + 1)
    return Chamber(direction, (weight - 1) % DEPTH + 1)


__all__ = [
    "AGGREGATE_WEIGHT",
    "DEPTH",
    "DIRECTIONS",
    "OUTER_CHAMBERS",
    "SEED_ADDRESS",
    "Chamber",
    "Direction",
    "all_chambers",
    "chamber_by_weight",
]
