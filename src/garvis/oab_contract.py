"""Typed OAB contract record for assistant/provider consumption.

Origin/architecture: Adrien D. Thomas / ProCityHub.

Canonical mathematics: C = O * A^alpha * B^beta, alpha = 1/phi,
beta = 1/phi^2, finite strictly positive inputs (see
article_xix_math). The retracted scalar form must not be used.

B's definition is Adrien's open decision (Bridge in most directives,
Background/environment/context in one GARVIS version). This record
therefore carries an explicit ``b_label`` and defaults to
``"unresolved"``; it never chooses silently.

Direction is state: the OAB path permutation travels with the record,
so convergence of scalar C never erases path identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Literal

from .article_xix_math import lattice_c, positive

BLabel = Literal["Bridge", "Background", "unresolved"]
_PATHS = frozenset(permutations("OAB"))


@dataclass(frozen=True)
class OABRecord:
    """One provenance-carrying O/A/B observation with path identity."""

    observer: float
    actor: float
    bridge_value: float
    source: str
    observed_at: str
    path: tuple[str, str, str] = ("O", "A", "B")
    b_label: BLabel = "unresolved"

    def __post_init__(self) -> None:
        positive(self.observer)
        positive(self.actor)
        positive(self.bridge_value)
        if not self.source.strip() or not self.observed_at.strip():
            raise ValueError("OAB provenance (source, observed_at) is required")
        if tuple(self.path) not in _PATHS:
            raise ValueError("path must be a permutation of O, A, B")
        if self.b_label not in ("Bridge", "Background", "unresolved"):
            raise ValueError("b_label must name the B definition or stay unresolved")

    @property
    def coherence(self) -> float:
        """Canonical C for this record."""
        return lattice_c(self.observer, self.actor, self.bridge_value)

    def as_metadata(self) -> dict[str, object]:
        """JSON-ready metadata for provider/assistant request envelopes."""
        return {
            "oab": {
                "observer": self.observer,
                "actor": self.actor,
                "bridge_value": self.bridge_value,
                "b_label": self.b_label,
                "path": list(self.path),
                "coherence": self.coherence,
                "source": self.source,
                "observed_at": self.observed_at,
            }
        }


def attach_oab(metadata: dict[str, object], record: OABRecord) -> dict[str, object]:
    """Return a copy of request metadata carrying the OAB record."""
    merged = dict(metadata)
    merged.update(record.as_metadata())
    return merged


__all__ = ["BLabel", "OABRecord", "attach_oab"]
