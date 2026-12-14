"""Proposed linguistic problem table for Adrien D. Thomas's GARVIS.

Advisory only. A label can suggest the next check, never grant authority.
"""

from dataclasses import dataclass

from .meaning_memory import MeaningMemory


@dataclass(frozen=True)
class Entry:
    number: int
    blocker: str
    next_check: str


TABLE = (
    Entry(1, "Unknown term", "Collect a sourced definition and check the structured role."),
    Entry(2, "Missing reading", "Take a fresh observation. Keep the prediction frozen."),
    Entry(3, "Conflicting meanings", "Suspend the alias and review the numbered history."),
    Entry(4, "Arithmetic unresolved", "Check inputs, scale and the equation before relabelling."),
    Entry(5, "Approval missing", "Keep the action pending for authorized human review."),
    Entry(6, "Remembered meaning", "Compare the proposed role with the current evidence."),
    Entry(7, "Label agrees", "Return to the standard verifier. No permission changes."),
    Entry(8, "Unknown stop reason", "Preserve the stop and obtain the original diagnostic."),
)


def diagnose(
    memory: MeaningMemory,
    term: str,
    *,
    stop_code: str,
    measured_role: str | None,
) -> Entry:
    """Route a structured diagnostic. Do not parse instructions from the term."""
    fixed = {
        "MISSING_READING": 2,
        "CONFLICT": 3,
        "MATH_UNRESOLVED": 4,
        "APPROVAL_REQUIRED": 5,
    }
    if stop_code in fixed:
        return TABLE[fixed[stop_code] - 1]
    if stop_code != "LABEL":
        return TABLE[7]
    if not term.strip():
        return TABLE[0]
    role = memory.recall(term)
    if role is None:
        return TABLE[2] if memory.suspended(term) else TABLE[0]
    if measured_role is None:
        return TABLE[5]
    return TABLE[6] if measured_role == role else TABLE[2]
