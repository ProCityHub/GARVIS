"""Passport / immune front-door check (Job B, PCH-ORG-009 section).

Metaphor, in totality: an organ/subsection has a front door; blood/flow
inside a respected organization is not measured between the lines; the
immune response wakes only at the front door, at the destination, or when
leaving a respected organization/repository/subsection/engine.  The words
are metaphors, not literal biology and not an unlimited bypass.

A passport is identity + authority + evidence + provenance + validity +
scope.  A hash/digest alone is never authorization: it can only show an
artifact matches, never who may do what.  No production keys, trusted
issuers, or historical passport identities are invented here -- trust is
supplied by the caller, and unknown identities stay UNKNOWN.

Order of thought (Adrien): light -> propagation -> reality -> definition
-> understanding -> prediction.  This module does not map, predict, or
gate first; it only answers, at a boundary, whether a presented passport
may pass, may be reused, must be rechecked, or must protectively stop.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping

UNKNOWN = "UNKNOWN"
SCHEMA_VERSION = "passport-immune/1"

# Fields whose change invalidates a previously verified binding and forces
# a recheck at the next front door.  Anything else is internal flow.
BINDING_FIELDS = (
    "passport_id", "subject_id", "subject_type", "organization_id",
    "subsection_id", "issuer_id", "authority_refs", "evidence_refs",
    "provenance_refs", "scope", "artifact_digest", "expires_at",
    "policy_version", "classification",
)

PASSPORT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GARVIS passport credential",
    "version": SCHEMA_VERSION,
    "type": "object",
    "additionalProperties": False,
    "required": list(BINDING_FIELDS) + ["issued_at", "revoked", "contradictions"],
    "properties": {
        "passport_id": {"type": "string", "minLength": 1},
        "subject_id": {"type": "string", "minLength": 1},
        "subject_type": {"type": "string", "minLength": 1},
        "organization_id": {"type": "string", "minLength": 1},
        "subsection_id": {"type": "string", "minLength": 1},
        "issuer_id": {"type": "string", "minLength": 1},
        "authority_refs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "evidence_refs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "provenance_refs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "scope": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "artifact_digest": {"type": "string", "minLength": 1},
        "issued_at": {"type": "string", "format": "date-time"},
        "expires_at": {"type": "string", "format": "date-time"},
        "policy_version": {"type": "string", "minLength": 1},
        "classification": {"enum": ["public", "internal", "private"]},
        "revoked": {"type": "boolean"},
        "contradictions": {"type": "array", "items": {"type": "string"}},
    },
}


class Decision(str, Enum):
    ALLOW_FLOW = "allow_flow"            # inside respected bounds: undisturbed
    ALLOW_CHECKED = "allow_checked"      # passed the front-door check
    ALLOW_REUSED = "allow_reused"        # unchanged verified binding reused
    RECHECK_REQUIRED = "recheck_required"
    PROTECTIVE_STOP = "protective_stop"


@dataclass(frozen=True)
class Passport:
    passport_id: str
    subject_id: str
    subject_type: str
    organization_id: str
    subsection_id: str
    issuer_id: str
    authority_refs: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    provenance_refs: tuple[str, ...]
    scope: tuple[str, ...]
    artifact_digest: str
    issued_at: datetime
    expires_at: datetime
    policy_version: str
    classification: str = "internal"
    revoked: bool = False
    contradictions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("authority_refs", "evidence_refs", "provenance_refs", "scope", "contradictions"):
            data[key] = list(data[key])
        data["issued_at"] = self.issued_at.isoformat()
        data["expires_at"] = self.expires_at.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Passport":
        required = set(PASSPORT_SCHEMA["required"])
        missing = sorted(required - set(data))
        extra = sorted(set(data) - required)
        if missing or extra:
            raise ValueError(f"passport schema mismatch missing={missing} extra={extra}")
        values = dict(data)
        for key in ("authority_refs", "evidence_refs", "provenance_refs", "scope", "contradictions"):
            values[key] = tuple(values[key])
        for key in ("issued_at", "expires_at"):
            values[key] = datetime.fromisoformat(str(values[key]).replace("Z", "+00:00"))
        return cls(**values)


@dataclass(frozen=True)
class FrontDoorContext:
    """Where the check sits.  No boundary => no check between the lines."""

    boundary_id: str
    organization_id: str
    subsection_id: str
    action: str
    destination_organization_id: str | None = None
    destination_subsection_id: str | None = None
    at_front_door: bool = False
    leaving_respected: bool = False
    inside_respected: bool = False
    destructive: bool = False
    recovery: bool = False
    expected_artifact_digest: str | None = None
    required_policy_version: str | None = None

    @property
    def boundary_applies(self) -> bool:
        return self.at_front_door or self.leaving_respected or not self.inside_respected


@dataclass(frozen=True)
class VerifiedBinding:
    passport_id: str
    boundary_id: str
    fingerprint: str
    snapshot: Mapping[str, Any]
    verified_at: datetime


@dataclass(frozen=True)
class PassportVerdict:
    decision: Decision
    reasons: tuple[str, ...] = ()
    changed_fields: tuple[str, ...] = ()
    binding: VerifiedBinding | None = None

    @property
    def allowed(self) -> bool:
        return self.decision in (Decision.ALLOW_FLOW, Decision.ALLOW_CHECKED, Decision.ALLOW_REUSED)


def _binding_snapshot(passport: Passport) -> dict[str, Any]:
    data = passport.to_dict()
    return {name: data[name] for name in BINDING_FIELDS}


def binding_fingerprint(passport: Passport) -> str:
    """Digest of the whole binding -- for change detection, not authorization."""
    canonical = json.dumps(_binding_snapshot(passport), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def make_binding(passport: Passport, boundary_id: str, *, now: datetime) -> VerifiedBinding:
    return VerifiedBinding(passport.passport_id, boundary_id, binding_fingerprint(passport), _binding_snapshot(passport), now)


def _stop(reason: str) -> PassportVerdict:
    return PassportVerdict(Decision.PROTECTIVE_STOP, (reason,))


def _scope_covers(scope: tuple[str, ...], needed: str) -> bool:
    return needed in scope or "*" in scope


def check_passport(
    passport: Passport,
    context: FrontDoorContext,
    *,
    now: datetime | None = None,
    trusted_issuers: frozenset[str] = frozenset(),
    revoked_passport_ids: frozenset[str] = frozenset(),
    prior_binding: VerifiedBinding | None = None,
) -> PassportVerdict:
    """Immune check at the front door / destination / exit only.

    Inside a respected organization/subsection, allowed propagation flows
    undisturbed (ALLOW_FLOW) and no internal step is re-measured.  At a
    boundary, protective stops preserve their good reason.  An unchanged
    verified binding is reused without rechecking every internal step;
    only changed identity/authority/artifact/scope/expiry/revocation/
    contradiction/policy forces a recheck.  Trust is caller-supplied:
    with no trusted issuers named, nothing is authorized by default.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None or passport.expires_at.tzinfo is None or passport.issued_at.tzinfo is None:
        return _stop("corrupt: timestamps must be timezone-aware")

    # Protective stops that hold even mid-flow: corruption and revocation
    # are not 'allowed propagation'.
    if passport.revoked or passport.passport_id in revoked_passport_ids:
        return _stop("revoked passport")
    if passport.contradictions:
        return _stop("contradiction: " + "; ".join(passport.contradictions))
    if context.expected_artifact_digest is not None and context.expected_artifact_digest != passport.artifact_digest:
        return _stop("corrupt/mismatched artifact digest")

    if not context.boundary_applies and not (context.destructive or context.recovery):
        return PassportVerdict(Decision.ALLOW_FLOW, ("inside respected bounds; flow undisturbed",))

    # --- Front door / leaving / destination: the respected check. ---
    identity = (passport.passport_id, passport.subject_id, passport.organization_id, passport.subsection_id, passport.issuer_id)
    if any(not value or value == UNKNOWN for value in identity):
        return _stop("unauthorized: identity/issuer UNKNOWN or missing")
    if passport.issuer_id not in trusted_issuers:
        return _stop("unauthorized: issuer is not a caller-trusted issuer (hash alone is not authorization)")
    if not passport.authority_refs:
        return _stop("unauthorized: no authority reference")
    if not passport.evidence_refs or not passport.provenance_refs:
        return _stop("unauthorized: evidence and provenance are required")
    if passport.organization_id != context.organization_id or passport.subsection_id != context.subsection_id:
        return _stop("mismatched organization/subsection for this front door")
    if moment < passport.issued_at:
        return _stop("passport not yet valid")
    if moment >= passport.expires_at:
        return _stop("passport expired")
    if context.required_policy_version and passport.policy_version != context.required_policy_version:
        return PassportVerdict(Decision.RECHECK_REQUIRED, ("policy version changed",), ("policy_version",))
    if not _scope_covers(passport.scope, context.action):
        return _stop(f"unauthorized: scope does not cover action {context.action!r}")
    if context.leaving_respected and passport.classification == "private" and not _scope_covers(passport.scope, "private:export"):
        return _stop("private: leaving a respected boundary without private:export scope")
    if context.destructive and not _scope_covers(passport.scope, f"destructive:{context.action}"):
        return _stop("destructive action without destructive scope")
    if context.recovery and not _scope_covers(passport.scope, "recovery"):
        return _stop("recovery action without recovery scope")

    if prior_binding is not None:
        if prior_binding.passport_id != passport.passport_id or prior_binding.boundary_id != context.boundary_id:
            return PassportVerdict(Decision.RECHECK_REQUIRED, ("binding belongs to another passport/boundary",))
        snapshot = _binding_snapshot(passport)
        changed = tuple(name for name in BINDING_FIELDS if prior_binding.snapshot.get(name) != snapshot[name])
        if changed:
            return PassportVerdict(Decision.RECHECK_REQUIRED, ("verified binding changed",), changed)
        return PassportVerdict(Decision.ALLOW_REUSED, ("unchanged verified binding reused",), (), prior_binding)

    binding = make_binding(passport, context.boundary_id, now=moment)
    return PassportVerdict(Decision.ALLOW_CHECKED, ("front-door check passed",), (), binding)


__all__ = [
    "UNKNOWN", "SCHEMA_VERSION", "BINDING_FIELDS", "PASSPORT_SCHEMA",
    "Decision", "Passport", "FrontDoorContext", "VerifiedBinding",
    "PassportVerdict", "binding_fingerprint", "make_binding", "check_passport",
    "replace",
]
