"""Filtration and ambiguous recovery inside native GARVIS.

Origin/architecture: Adrien D. Thomas / ProCityHub. Adrien's ruling
(2026-12-24): Native = Abaddon, one engine; filtration and ambiguous
recovery live inside native GARVIS, not in a competing engine.

Colour filtration here is a symbolic 3-bit mask classifier, not a
physical-optics claim. Primaries: Red, Blue, Yellow. Secondaries are
pairwise unions: Orange = Red+Yellow, Green = Blue+Yellow,
Purple = Red+Blue. The 36 ordered interactions partition as
6 match / 18 overlap / 6 rebound / 6 undefined. The undefined class is
exactly the distinct-primary pairs: whether they rebound or combine is
Adrien's open decision and is deliberately not invented here.

Ambiguous recovery keeps the candidate set contained: ambiguity is a
set, not a guess. A discriminating question is chosen by partition
quality so active observation can shrink the set honestly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

T = TypeVar("T")


class Colour(Enum):
    """Symbolic colour masks (R=001, B=010, Y=100)."""

    RED = 0b001
    BLUE = 0b010
    YELLOW = 0b100
    ORANGE = 0b101  # Red + Yellow
    GREEN = 0b110  # Blue + Yellow
    PURPLE = 0b011  # Red + Blue

    @property
    def is_primary(self) -> bool:
        return self in (Colour.RED, Colour.BLUE, Colour.YELLOW)


class Interaction(Enum):
    MATCH = "match"
    OVERLAP = "overlap"
    REBOUND = "rebound"
    # Distinct primaries: rebound-vs-combine is Adrien's decision.
    UNDEFINED = "undefined"


def classify_filtration(signal: Colour, wall: Colour) -> Interaction:
    """Classify one ordered signal/wall interaction.

    Match: identical masks. Undefined: two distinct primaries (open
    decision, never silently resolved). Overlap: masks share a primary
    component. Rebound: complementary masks share nothing.
    """
    if signal is wall:
        return Interaction.MATCH
    if signal.is_primary and wall.is_primary:
        return Interaction.UNDEFINED
    if signal.value & wall.value:
        return Interaction.OVERLAP
    return Interaction.REBOUND


def interaction_partition() -> dict[Interaction, int]:
    """Count all 36 ordered interactions (expected 6/18/6/6)."""
    counts = {kind: 0 for kind in Interaction}
    for signal in Colour:
        for wall in Colour:
            counts[classify_filtration(signal, wall)] += 1
    return counts


def passes_wall(signal: Colour, wall: Colour) -> bool | None:
    """True pass, False rebound, None when the interaction is undefined."""
    kind = classify_filtration(signal, wall)
    if kind is Interaction.UNDEFINED:
        return None
    return kind is not Interaction.REBOUND


@dataclass(frozen=True)
class Recovery(Generic[T]):
    """Contained candidate set after filtration/recovery."""

    candidates: tuple[T, ...]

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1

    @property
    def exact(self) -> bool:
        return len(self.candidates) == 1

    @property
    def empty(self) -> bool:
        return len(self.candidates) == 0


def recover(candidates: Iterable[T], keep: Callable[[T], bool]) -> Recovery[T]:
    """Filter candidates without guessing; order and duplicates kept."""
    return Recovery(tuple(candidate for candidate in candidates if keep(candidate)))


def choose_question(
    candidates: Iterable[T],
    questions: Mapping[str, Callable[[T], bool]],
) -> str | None:
    """Pick the question whose yes/no split best discriminates.

    Quality is the smaller side of the partition (maximised); ties break
    by question name for determinism. Returns None when no question
    splits the set (including empty/singleton candidate sets).
    """
    pool = tuple(candidates)
    if len(pool) < 2:
        return None
    best: tuple[int, str] | None = None
    for name in sorted(questions):
        yes = sum(1 for candidate in pool if questions[name](candidate))
        quality = min(yes, len(pool) - yes)
        if quality and (best is None or quality > best[0]):
            best = (quality, name)
    return best[1] if best else None


__all__ = [
    "Colour",
    "Interaction",
    "Recovery",
    "choose_question",
    "classify_filtration",
    "interaction_partition",
    "passes_wall",
    "recover",
]
