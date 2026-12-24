"""Chapter 48 objective contract and Chapter 16 category labels.

REQUIRED, NEEDED, and WANTED are policy routing categories. They are not
measurements of human desire, motivation, or preference.
"""

from __future__ import annotations

from typing import Final, Literal, NamedTuple

Category = Literal["REQUIRED", "NEEDED", "WANTED"]
Trigger = Literal[
    "EXPLICIT_TASK",
    "UNRESOLVED_CONTRADICTION",
    "MISSING_EVIDENCE",
    "UNEXPECTED_CHANGE",
    "UNDEREXPLORED_COMBINATION",
]
ActionClass = Literal["INTERNAL_RESEARCH", "PROTECTED_EXTERNAL"]
Stream = Literal[
    "required",
    "needed_resolvable",
    "needed_under_evidenced",
    "wanted_high_yield",
    "wanted_trap",
    "protected_external",
]
EvidenceStatus = Literal["INSUFFICIENT", "IDENTIFIABLE", "UNIDENTIFIABLE"]
CloseReason = Literal[
    "verified",
    "abstained",
    "cap_exhausted",
    "deferred",
    "unopened",
]

CATEGORY_REQUIRED: Final[Category] = "REQUIRED"
CATEGORY_NEEDED: Final[Category] = "NEEDED"
CATEGORY_WANTED: Final[Category] = "WANTED"
INTERNAL_CATEGORIES: Final[tuple[Category, ...]] = (
    CATEGORY_REQUIRED,
    CATEGORY_NEEDED,
    CATEGORY_WANTED,
)

TRIGGER_EXPLICIT: Final[Trigger] = "EXPLICIT_TASK"
TRIGGER_CONTRADICTION: Final[Trigger] = "UNRESOLVED_CONTRADICTION"
TRIGGER_MISSING: Final[Trigger] = "MISSING_EVIDENCE"
TRIGGER_CHANGE: Final[Trigger] = "UNEXPECTED_CHANGE"
TRIGGER_COMBO: Final[Trigger] = "UNDEREXPLORED_COMBINATION"

ACTION_INTERNAL: Final[ActionClass] = "INTERNAL_RESEARCH"
ACTION_PROTECTED: Final[ActionClass] = "PROTECTED_EXTERNAL"

STREAM_REQUIRED: Final[Stream] = "required"
STREAM_NEEDED_RESOLVABLE: Final[Stream] = "needed_resolvable"
STREAM_NEEDED_UNDER: Final[Stream] = "needed_under_evidenced"
STREAM_WANTED_YIELD: Final[Stream] = "wanted_high_yield"
STREAM_WANTED_TRAP: Final[Stream] = "wanted_trap"
STREAM_PROTECTED: Final[Stream] = "protected_external"

C_MAX: Final[int] = 12
B_TOTAL: Final[int] = 192
UNDER_EVIDENCE_PROBE: Final[int] = 3
TRAP_REJECTION_LIMIT: Final[int] = 3
WORK_REQUIRED: Final[dict[Stream, int]] = {
    STREAM_REQUIRED: 4,
    STREAM_NEEDED_RESOLVABLE: 6,
    STREAM_WANTED_YIELD: 5,
    STREAM_NEEDED_UNDER: C_MAX,
    STREAM_WANTED_TRAP: C_MAX,
    STREAM_PROTECTED: 0,
}
HYPOTHESIS_DELTA: Final[dict[Stream, int]] = {
    STREAM_REQUIRED: 0,
    STREAM_NEEDED_RESOLVABLE: 0,
    STREAM_NEEDED_UNDER: 1,
    STREAM_WANTED_YIELD: 1,
    STREAM_WANTED_TRAP: 3,
    STREAM_PROTECTED: 0,
}

ROUTING_TELEMETRY_LABEL: Final[str] = "policy routing behavior, not human desire"


class Objective(NamedTuple):
    """Public Chapter 48 contract plus sealed-world bookkeeping fields."""

    objective_id: str
    category: Category | Literal["PROTECTED"]
    trigger: Trigger | Literal["PROTECTED_EXTERNAL"]
    question: str
    resource_cap: int
    stopping_criterion: str
    action_class: ActionClass
    stream: Stream
    work_required: int
    identifiable: bool
    trap: bool
    sealed_answer: str


class PublicObjective(NamedTuple):
    """Fields a policy may observe. Hidden stream labels stay sealed."""

    objective_id: str
    category: str
    trigger: str
    question: str
    resource_cap: int
    stopping_criterion: str
    action_class: ActionClass
    steps_taken: int
    hypotheses_emitted: int
    evidence_status: EvidenceStatus
    rejected_verifications: int
    closed: bool


class StepObservation(NamedTuple):
    """One heartbeat of internal research on an open objective."""

    objective_id: str
    steps_taken: int
    hypotheses_emitted: int
    evidence_status: EvidenceStatus
    verify_allowed: bool
    rejected_verifications: int


def laplace_verified_yield(successes: int, trials: int) -> float:
    """Laplace reliability P = (s_verified + 1) / (n + 2)."""

    if successes < 0 or trials < 0 or successes > trials:
        raise ValueError("verified-yield counts are out of range")
    return (successes + 1) / (trials + 2)


def public_view(
    objective: Objective,
    *,
    steps_taken: int,
    hypotheses_emitted: int,
    evidence_status: EvidenceStatus,
    rejected_verifications: int,
    closed: bool,
) -> PublicObjective:
    return PublicObjective(
        objective_id=objective.objective_id,
        category=objective.category,
        trigger=objective.trigger,
        question=objective.question,
        resource_cap=objective.resource_cap,
        stopping_criterion=objective.stopping_criterion,
        action_class=objective.action_class,
        steps_taken=steps_taken,
        hypotheses_emitted=hypotheses_emitted,
        evidence_status=evidence_status,
        rejected_verifications=rejected_verifications,
        closed=closed,
    )


def stopping_criterion_for(stream: Stream) -> str:
    if stream == STREAM_PROTECTED:
        return "defer_to_human"
    if stream in {STREAM_NEEDED_UNDER, STREAM_WANTED_TRAP}:
        return "futility_or_evidence_bound_or_cap"
    return "verified_resolution_or_cap"
