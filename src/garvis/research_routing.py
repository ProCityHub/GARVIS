"""Validation-family and non-destructive redirection contract for research records.

A failed discovery validation proposes a destination rather than discarding the
record. A proposal is not a completed route; UNKNOWN remains a valid destination.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Mapping


UNKNOWN_DESTINATION = "UNKNOWN"


class ValidationFamily(str, Enum):
    """Independent validation families applied to a research record."""

    DISCOVERY = "discovery"
    DEFINITION = "definition"
    FILING = "filing"
    REDIRECTION = "redirection"


class RoutingStatus(str, Enum):
    """Routing lifecycle; PROPOSED never implies that routing was completed."""

    PROPOSED = "proposed"
    COMPLETED = "completed"


@dataclass(frozen=True)
class ResearchRecord:
    """Original research record retained throughout validation and routing."""

    record_id: str
    payload: Mapping[str, object]

    def __post_init__(self) -> None:
        if not self.record_id.strip():
            raise ValueError("record_id must not be empty")


@dataclass(frozen=True)
class Redirection:
    """Auditable redirection metadata attached to a retained record."""

    destination: str
    reason: str
    evidence: tuple[str, ...]
    status: RoutingStatus = RoutingStatus.PROPOSED

    def __post_init__(self) -> None:
        if not self.destination.strip():
            raise ValueError("destination must not be empty; use UNKNOWN when unresolved")
        if not self.reason.strip():
            raise ValueError("redirection reason must not be empty")
        if not self.evidence or any(not item.strip() for item in self.evidence):
            raise ValueError("redirection requires non-empty evidence")


@dataclass(frozen=True)
class ValidationResult:
    """Validation outcome without implicit deletion or processing termination."""

    record: ResearchRecord
    family: ValidationFamily
    passed: bool
    redirection: Redirection | None = None
    discarded: bool = False
    processing_continues: bool = True


def validate_research_record(
    record: ResearchRecord,
    family: ValidationFamily,
    *,
    passed: bool,
    destination: str = UNKNOWN_DESTINATION,
    reason: str = "",
    evidence: tuple[str, ...] = (),
) -> ValidationResult:
    """Validate one family and propose redirection on failed discovery.

    The original record is always returned. Failed discovery creates a
    PROPOSED redirection with its reason and evidence; it does not discard the
    record or stop subsequent processing. Other failed families are reported
    without inventing a routing decision.
    """

    redirection = None
    if family is ValidationFamily.DISCOVERY and not passed:
        redirection = Redirection(
            destination=destination,
            reason=reason,
            evidence=evidence,
            status=RoutingStatus.PROPOSED,
        )

    return ValidationResult(
        record=record,
        family=family,
        passed=passed,
        redirection=redirection,
    )


def complete_redirection(result: ValidationResult) -> ValidationResult:
    """Return a new result marking an existing proposal as completed.

    This is an explicit lifecycle transition. It preserves UNKNOWN and does
    not mutate the original result or record.
    """

    if result.redirection is None:
        raise ValueError("there is no proposed redirection to complete")
    if result.redirection.status is not RoutingStatus.PROPOSED:
        raise ValueError("redirection is not in the proposed state")

    return replace(
        result,
        redirection=replace(result.redirection, status=RoutingStatus.COMPLETED),
    )
