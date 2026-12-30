""""Closed set of claim and status strings GARVIS already emits.

The canonical research labels are ``VERIFIED``, ``HYPOTHESIS_UNDER_TEST``,
``NOT_SUPPORTED``, ``NO_RESONANT_ESTIMATE``, and ``RETRACTED``. Every other
member is a status string the code already emits, so a new label cannot
appear without joining this set.

``normalize_claim_status`` maps aliases onto a canonical label. Stage gates,
moral-autonomy tiers, bridge weights, and the merge gate do not call it.
Those comparisons keep the strings they already use.

``PASS`` and ``FAIL`` stay software-check tokens. They are not empirical
verdicts and they do not collapse into ``VERIFIED`` or ``NOT_SUPPORTED``.
"""

from __future__ import annotations

from enum import Enum


class ClaimStatus(str, Enum):
    """One vocabulary for claim labels and the status strings emitted beside them."""

    VERIFIED = "VERIFIED"
    HYPOTHESIS_UNDER_TEST = "HYPOTHESIS_UNDER_TEST"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    NO_RESONANT_ESTIMATE = "NO_RESONANT_ESTIMATE"
    RETRACTED = "RETRACTED"

    # Epistemic and heartbeat grades. Lowercase values are stored as emitted.
    EPISTEMIC_VERIFIED = "verified"
    SUPPORTED = "supported"
    PROVISIONAL = "provisional"
    HYPOTHESIS = "hypothesis"
    SPECULATIVE = "speculative"
    SYMBOLIC = "symbolic"
    ANOMALY = "anomaly"
    UNKNOWN = "unknown"
    CONTRADICTED = "contradicted"
    EPISTEMIC_RETRACTED = "retracted"
    IDENTITY_DRAFT = "identity_draft"
    SELF_CLAIM = "self_claim"

    # Empirical and model labels already emitted by name.
    NOT_EVALUATED = "NOT_EVALUATED"
    DIRECTIONAL_SUPPORT_QM = "DIRECTIONAL_SUPPORT_QM"
    DIRECTIONAL_SUPPORT_PHI = "DIRECTIONAL_SUPPORT_PHI"
    INDETERMINATE = "INDETERMINATE"
    AMBIGUOUS = "AMBIGUOUS"
    DEFINED = "defined"
    UNDEFINED = "undefined"
    UNVERIFIED_REQUEST = "UNVERIFIED_REQUEST"
    MODEL_CONFIRMED = "MODEL_CONFIRMED"
    MODEL_FALSIFIED = "MODEL_FALSIFIED"
    MODEL_INDETERMINATE = "MODEL_INDETERMINATE"
    VALUE_GUIDANCE_NOT_PHYSICAL_PROOF = "VALUE_GUIDANCE_NOT_PHYSICAL_PROOF"
    INTERNAL_DIALOGUE_NOT_EVIDENCE = "INTERNAL_DIALOGUE_NOT_EVIDENCE"
    LATTICE_STATUS_DISPLAY = "HYPOTHESIS UNDER TEST — empirical status: NOT_SUPPORTED"

    # Software-check tokens. Not empirical verdicts.
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_MACHINE_CHECKABLE = "NOT_MACHINE_CHECKABLE"
    NOT_REQUESTED = "NOT_REQUESTED"
    # Passport-immune continuity: no shared front-door status was carried in.
    # Distinct from UNKNOWN and from the canonical research verdicts; unresolved.
    NOT_SHARED = "NOT_SHARED"

    # Evidence, cycle, error, and operational strings emitted into *_status fields.
    USER_SUPPLIED = "user_supplied"
    PROVISIONAL_CLAIM = "provisional_claim"
    EVIDENCE_SUPPORTED = "evidence_supported"
    MODEL_GENERATED_UNVERIFIED = "model_generated_unverified"
    ACTIVE_GOVERNANCE_POLICY = "ACTIVE_GOVERNANCE_POLICY"
    SCIENTIFIC_VALIDATION_NOT_ESTABLISHED = (
        "Full AGI is a development objective; scientific validation is not established."
    )
    SCIENTIFIC_VALIDATION_ESTABLISHED = "Scientific AGI validation has been established."
    ANSWER_UNUSABLE = "answer_unusable"
    ARCHIVED = "archived"
    COMPLETED = "completed"
    PROPOSED = "proposed"
    CORRECTION = "correction"
    DUPLICATE = "duplicate"
    CYCLE_FAILED = "failed"
    FIX_IN_PROGRESS = "fix_in_progress"
    LOCAL = "local"
    MEASURED = "measured"
    OPENING_NONE = "none"
    OPEN = "open"
    QUEUED_PROTECTED_ACTION = "queued_protected_action"
    RECORDED = "recorded"
    RESOLVED = "resolved"
    TRIAGED = "triaged"
    UNAVAILABLE = "unavailable"
    WONT_FIX = "wont_fix"
    BASELINE = "BASELINE"
    COMPARED = "COMPARED"
    # Persisted timing/transaction callback statuses: not epistemic claims.
    COMMITTED_RESULT = "COMMITTED_RESULT"
    INTERRUPTED_NO_RESULT = "INTERRUPTED_NO_RESULT"
    CALLBACK_RAISED = "raised"
    CALLBACK_RETURNED = "returned"
    # Front-door passport statuses (garvis.front_door.PassportStatus).
    # Uppercase registry grades, distinct from lowercase epistemic grades.
    PASSPORT_UNKNOWN = "UNKNOWN"
    DISCOVERED = "DISCOVERED"
    OBSERVED = "OBSERVED"
    PASSPORT_DEFINED = "DEFINED"
    PASSPORT_PROPOSED = "PROPOSED"
    PASSPORT_CONTRADICTED = "CONTRADICTED"
    NOT_FOUND = "NOT_FOUND"
    NOT_INSPECTED = "NOT_INSPECTED"
    FILED = "FILED"
    PROPAGATED = "PROPAGATED"


CANONICAL_CLAIM_STATUSES = (
    ClaimStatus.VERIFIED,
    ClaimStatus.HYPOTHESIS_UNDER_TEST,
    ClaimStatus.NOT_SUPPORTED,
    ClaimStatus.NO_RESONANT_ESTIMATE,
    ClaimStatus.RETRACTED,
)

# Exact aliases only. Distinct grades such as "supported", "PASS", and
# "undefined" are intentionally absent so a crosswalk cannot retarget them.
_CANONICAL_ALIASES = {
    "VERIFIED": ClaimStatus.VERIFIED,
    "verified": ClaimStatus.VERIFIED,
    "RETRACTED": ClaimStatus.RETRACTED,
    "retracted": ClaimStatus.RETRACTED,
    "HYPOTHESIS_UNDER_TEST": ClaimStatus.HYPOTHESIS_UNDER_TEST,
    "HYPOTHESIS UNDER TEST": ClaimStatus.HYPOTHESIS_UNDER_TEST,
    "hypothesis only": ClaimStatus.HYPOTHESIS_UNDER_TEST,
    "hypothesis": ClaimStatus.HYPOTHESIS_UNDER_TEST,
    "HYPOTHESIS": ClaimStatus.HYPOTHESIS_UNDER_TEST,
    "NOT_SUPPORTED": ClaimStatus.NOT_SUPPORTED,
    "NOT SUPPORTED": ClaimStatus.NOT_SUPPORTED,
    "not_supported": ClaimStatus.NOT_SUPPORTED,
    "NO_RESONANT_ESTIMATE": ClaimStatus.NO_RESONANT_ESTIMATE,
}


def claim_status_values() -> frozenset[str]:
    """Return every string this vocabulary emits."""

    return frozenset(item.value for item in ClaimStatus)


def normalize_claim_status(value: str) -> ClaimStatus:
    """Map an alias onto its canonical label, or return the emitted member.

    Unknown strings raise. This function does not decide a gate.
    """

    if not isinstance(value, str):
        raise ValueError("claim status must be a string")
    alias = _CANONICAL_ALIASES.get(value)
    if alias is not None:
        return alias
    try:
        return ClaimStatus(value)
    except ValueError as exc:
        raise ValueError(f"unknown claim status: {value}") from exc
