"""Passport / immune front-door check (Job B, PCH-ORG-009 section).

Shared contract: Job A owns identity/front-door/passport registration
(``FrontDoorPassport`` / ``FrontDoorRegistry`` in ``garvis.front_door``,
draft PR #271; integration order A -> B -> C).  This module does NOT
duplicate that registry or silently replace its schema.  It is the immune
layer over the shared identity: ``from_front_door_passport`` adapts a
shared passport plus a caller-supplied authority grant, duck-typed so B
stays isolated until A reconciles and merges.  Formal contract-change
proposal (for A/ChatGPT audit, not silently adopted): the shared passport
gains optional issuer/authority/scope/validity/classification/revocation/
policy/destination fields, or B's grant stays a separate signed record
271/#272: A passport_id is observed object identity (address = passport_id + version);
B subject_id = passport_id; shared_version/shared_status carry continuity.

Metaphor, in totality: organ/blood/immune/DNA/fuse/front door are
metaphors, not literal biology or an unlimited bypass.  Allowed
propagation inside a respected organization/subsection flows undisturbed;
no check between the lines.  The immune response wakes only at the front
door, at the destination, or when leaving a respected organization/
repository/subsection/engine (including leaving-read-back).

A passport is identity + authority + evidence + provenance + validity +
scope + destination.  A hash alone is never authorization.  No production
keys, trusted issuers, or verified references are invented: trust and
reference verification are caller-supplied, empty means unresolved.
Unknown identities stay UNKNOWN and distinct from a protective stop.
Order: light -> propagation -> reality -> definition -> understanding ->
prediction; do not map, predict, or gate first.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any

UNKNOWN = "UNKNOWN"
SCHEMA_VERSION = "passport-immune/1"
CLASSIFICATIONS = ("public", "internal", "private")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# Explicit shared-status policy: only VERIFIED/DEFINED may pass a front door;
# every other Job A status (and NOT_SHARED/unrecognized) is unresolved,
# except CONTRADICTED which protectively stops.
SHARED_STATUS_PASS = frozenset({"VERIFIED", "DEFINED"})

BINDING_FIELDS = (
    "passport_id",
    "shared_version",
    "shared_status",
    "subject_id",
    "subject_type",
    "organization_id",
    "subsection_id",
    "issuer_id",
    "authority_refs",
    "evidence_refs",
    "provenance_refs",
    "scope",
    "authorized_destinations",
    "artifact_digest",
    "issued_at",
    "expires_at",
    "policy_version",
    "classification",
    "revoked",
    "contradictions",
    "contract_version",
)
_LIST_FIELDS = (
    "authority_refs",
    "evidence_refs",
    "provenance_refs",
    "scope",
    "authorized_destinations",
    "contradictions",
)
_STR_FIELDS = tuple(
    f
    for f in BINDING_FIELDS
    if f not in _LIST_FIELDS and f not in ("issued_at", "expires_at", "revoked", "shared_version")
)

PASSPORT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GARVIS passport immune grant (over Job A FrontDoorPassport)",
    "version": SCHEMA_VERSION,
    "type": "object",
    "additionalProperties": False,
    "required": list(BINDING_FIELDS),
    "properties": {
        **{name: {"type": "string", "minLength": 1} for name in _STR_FIELDS},
        **{
            name: {"type": "array", "items": {"type": "string", "minLength": 1}}
            for name in _LIST_FIELDS
        },
        "classification": {"enum": list(CLASSIFICATIONS)},
        "issued_at": {"type": "string", "format": "date-time"},
        "expires_at": {"type": "string", "format": "date-time"},
        "revoked": {"type": "boolean"},
        "shared_version": {"type": "integer", "minimum": 1},
    },
}


class Decision(str, Enum):
    ALLOW_FLOW = "allow_flow"
    ALLOW_CHECKED = "allow_checked"
    ALLOW_REUSED = "allow_reused"
    RECHECK_REQUIRED = "recheck_required"
    UNRESOLVED_UNKNOWN = "unresolved_unknown"
    PROTECTIVE_STOP = "protective_stop"


class Boundary(str, Enum):
    """Explicit boundary state; omission is unresolved, never inferred."""

    INSIDE_RESPECTED = "inside_respected"
    FRONT_DOOR = "front_door"
    DESTINATION = "destination"
    LEAVING_RESPECTED = "leaving_respected"
    LEAVING_READ_BACK = "leaving_read_back"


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
    authorized_destinations: tuple[str, ...] = ()
    classification: str = "internal"
    revoked: bool = False
    contradictions: tuple[str, ...] = ()
    shared_version: int = 1
    shared_status: str = "NOT_SHARED"
    contract_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in _LIST_FIELDS:
            data[key] = list(data[key])
        data["issued_at"] = self.issued_at.isoformat()
        data["expires_at"] = self.expires_at.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Passport:
        if not isinstance(data, Mapping):
            raise ValueError("passport must be an object")
        required = set(BINDING_FIELDS)
        missing, extra = sorted(required - set(data)), sorted(set(data) - required)
        if missing or extra:
            raise ValueError(f"passport schema mismatch missing={missing} extra={extra}")
        values: dict[str, Any] = {}
        for name in _STR_FIELDS:
            if not isinstance(data[name], str) or not data[name]:
                raise ValueError(f"{name} must be a non-empty string")
            values[name] = data[name]
        if values["classification"] not in CLASSIFICATIONS:
            raise ValueError("classification must be public, internal, or private")
        for name in _LIST_FIELDS:
            raw = data[name]
            if not isinstance(raw, (list, tuple)) or not all(isinstance(v, str) and v for v in raw):
                raise ValueError(f"{name} must be a list of non-empty strings")
            values[name] = tuple(raw)
        if not isinstance(data["revoked"], bool):
            raise ValueError("revoked must be a boolean")
        values["revoked"] = data["revoked"]
        if type(data["shared_version"]) is not int or data["shared_version"] < 1:
            raise ValueError("shared_version must be a positive integer")
        values["shared_version"] = data["shared_version"]
        if values["artifact_digest"] != UNKNOWN and not _DIGEST.fullmatch(
            values["artifact_digest"]
        ):
            raise ValueError("artifact_digest must be UNKNOWN or sha256:<64 lowercase hex>")
        for name in ("issued_at", "expires_at"):
            try:
                parsed = datetime.fromisoformat(str(data[name]).replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"{name} must be an ISO date-time") from exc
            if parsed.tzinfo is None:
                raise ValueError(f"{name} must be timezone-aware")
            values[name] = parsed
        return cls(**values)


def from_front_door_passport(shared: Any, grant: Mapping[str, Any]) -> Passport:
    """Adapt Job A's FrontDoorPassport (duck-typed) + caller authority grant.

    Shared identity is reused, never re-registered: passport_id,
    object_kind, evidence_refs, and content_sha256 come from A; authority,
    scope, validity, destination, and policy come from the grant.
    """
    try:
        from garvis.front_door import FrontDoorPassport as _SharedPassport
    except ImportError:
        _SharedPassport = None  # Job A not merged yet; duck-typed until A -> B
    if _SharedPassport is not None and not isinstance(shared, _SharedPassport):
        raise TypeError("shared passport must be Job A FrontDoorPassport")
    if isinstance(shared.evidence_refs, (str, bytes)) or not isinstance(
        shared.content_sha256, (str, type(None))
    ):
        raise TypeError("shared evidence_refs/content_sha256 type mismatch")
    data = dict(grant)
    data.update(
        passport_id=shared.passport_id,
        subject_id=shared.passport_id,
        subject_type=getattr(shared.object_kind, "value", shared.object_kind),
        shared_version=getattr(shared, "version", 1),
        shared_status=getattr(
            getattr(shared, "status", "UNKNOWN"), "value", getattr(shared, "status", "UNKNOWN")
        ),
        evidence_refs=tuple(shared.evidence_refs),
        artifact_digest=(
            shared.content_sha256
            if shared.content_sha256 and shared.content_sha256.startswith("sha256:")
            else f"sha256:{shared.content_sha256}"
            if shared.content_sha256
            else UNKNOWN
        ),
    )
    for _key in ("issued_at", "expires_at"):
        if isinstance(data.get(_key), datetime):
            data[_key] = data[_key].isoformat()
    return Passport.from_dict(data)


@dataclass(frozen=True)
class FrontDoorContext:
    boundary_id: str
    organization_id: str
    subsection_id: str
    action: str
    boundary: Boundary | None = None
    destination: str | None = None
    destructive: bool = False
    recovery: bool = False
    expected_artifact_digest: str | None = None
    required_policy_version: str | None = None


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
    measurement: Mapping[str, Any] = None  # type: ignore[assignment]

    @property
    def allowed(self) -> bool:
        return self.decision in (Decision.ALLOW_FLOW, Decision.ALLOW_CHECKED, Decision.ALLOW_REUSED)


def _snapshot(passport: Passport) -> dict[str, Any]:
    data = passport.to_dict()
    return {
        name: (tuple(data[name]) if isinstance(data[name], list) else data[name])
        for name in BINDING_FIELDS
    }


def binding_fingerprint(passport: Passport) -> str:
    canonical = json.dumps(_snapshot(passport), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _make_binding(
    passport: Passport, boundary_id: str, *, now: datetime
) -> VerifiedBinding:  # B1 in-memory only; not issuance authority, reuse revalidates fully
    return VerifiedBinding(
        passport.passport_id,
        boundary_id,
        binding_fingerprint(passport),
        MappingProxyType(_snapshot(passport)),
        now,
    )


def check_passport(
    passport: Passport,
    context: FrontDoorContext,
    *,
    now: datetime | None = None,
    trusted_issuers: frozenset[str] = frozenset(),
    verified_authority_refs: frozenset[str] = frozenset(),
    verified_evidence_refs: frozenset[str] = frozenset(),
    verified_provenance_refs: frozenset[str] = frozenset(),
    revoked_passport_ids: frozenset[str] = frozenset(),
    prior_binding: VerifiedBinding | None = None,
    max_binding_age: timedelta | None = None,
) -> PassportVerdict:
    """Immune check at front door/destination/leaving only.

    A tripped check is measurement evidence: every verdict carries a
    measurement record separating what was observed, whether the boundary
    permits passage, and that the propagating artifact is preserved.
    """
    moment = now or datetime.now(timezone.utc)
    stage_evidence = {
        "identified": False,
        "recognized": False,
        "valid": False,
        "bound": False,
        "scope": False,
        "authorized": False,
    }

    def mark(stage: str) -> bool:
        stage_evidence[stage] = True
        return False

    def verdict(
        decision: Decision,
        reason: str,
        changed: tuple[str, ...] = (),
        binding: VerifiedBinding | None = None,
    ) -> PassportVerdict:
        measurement = {
            "observed": reason,
            "binding_lifetime": (
                "no expiry declared" if max_binding_age is None else str(max_binding_age)
            ),
            "destination_state": (
                "absent"
                if context.destination is None
                else "unknown"
                if context.destination in ("", UNKNOWN)
                else "concrete"
            ),
            "tripped": decision
            in (Decision.PROTECTIVE_STOP, Decision.RECHECK_REQUIRED, Decision.UNRESOLVED_UNKNOWN),
            "boundary_permits": decision
            in (Decision.ALLOW_FLOW, Decision.ALLOW_CHECKED, Decision.ALLOW_REUSED),
            "propagation_preserved": True,
            "boundary": context.boundary.value if context.boundary else UNKNOWN,
            "passport_id": passport.passport_id,
            "artifact_digest": passport.artifact_digest,
            "identity": {
                "subject_id": passport.subject_id,
                "issuer_id": passport.issuer_id,
                "passport_id": passport.passport_id,
                "shared_version": passport.shared_version,
                "contract_version": passport.contract_version,
                "binding_fingerprint": binding.fingerprint if binding else None,
            },
            "stages": {
                **stage_evidence,
                "bound": binding is not None,
                "authorized": decision
                in (Decision.ALLOW_FLOW, Decision.ALLOW_CHECKED, Decision.ALLOW_REUSED),
            },
        }
        return PassportVerdict(decision, (reason,), changed, binding, MappingProxyType(measurement))

    if context.boundary is None:
        return verdict(
            Decision.UNRESOLVED_UNKNOWN, "boundary state UNKNOWN: caller must state it explicitly"
        )
    if (
        moment.tzinfo is None
        or passport.expires_at.tzinfo is None
        or passport.issued_at.tzinfo is None
    ):
        return verdict(Decision.PROTECTIVE_STOP, "corrupt: timestamps must be timezone-aware")
    if passport.classification not in CLASSIFICATIONS:
        return verdict(Decision.PROTECTIVE_STOP, "corrupt: unknown classification")
    if passport.contract_version != SCHEMA_VERSION:
        return verdict(Decision.UNRESOLVED_UNKNOWN, "unresolved: unknown contract version")
    if passport.revoked or passport.passport_id in revoked_passport_ids:
        return verdict(Decision.PROTECTIVE_STOP, "revoked passport")
    if passport.contradictions:
        return verdict(
            Decision.PROTECTIVE_STOP,
            "contradiction preserved: " + "; ".join(passport.contradictions),
        )
    if (
        context.expected_artifact_digest is not None
        and context.expected_artifact_digest != passport.artifact_digest
    ):
        return verdict(Decision.PROTECTIVE_STOP, "corrupt/mismatched artifact digest")

    # B275-GATE-ORDER-001: tamper/destructive/contradiction before ALLOW_FLOW;
    # clean inside flow remains unmeasured (passport omission).
    if (
        context.boundary is Boundary.INSIDE_RESPECTED
        and not (context.destructive or context.recovery)
        and prior_binding is None
        and passport.shared_status in SHARED_STATUS_PASS
        and context.action in passport.scope
    ):
        return verdict(Decision.ALLOW_FLOW, "inside respected bounds; flow undisturbed")

    identity = (
        passport.passport_id,
        passport.subject_id,
        passport.subject_type,
        passport.organization_id,
        passport.subsection_id,
        passport.issuer_id,
    )
    if any(not value or value == UNKNOWN for value in identity):
        return verdict(
            Decision.UNRESOLVED_UNKNOWN, "identity/issuer UNKNOWN: unresolved, not authorized"
        )
    if mark("identified") or passport.shared_status == "CONTRADICTED":
        return verdict(
            Decision.PROTECTIVE_STOP, "contradiction preserved: shared passport status CONTRADICTED"
        )
    if passport.shared_status not in SHARED_STATUS_PASS:
        return verdict(
            Decision.UNRESOLVED_UNKNOWN,
            f"shared passport status {passport.shared_status}: unresolved, not authorized",
        )
    if passport.artifact_digest == UNKNOWN:
        return verdict(
            Decision.UNRESOLVED_UNKNOWN, "artifact digest UNKNOWN: unresolved, not authorized"
        )
    if not _DIGEST.fullmatch(passport.artifact_digest):
        return verdict(
            Decision.PROTECTIVE_STOP, "corrupt: artifact digest must be sha256:<64 lowercase hex>"
        )
    if not trusted_issuers:
        return verdict(
            Decision.UNRESOLVED_UNKNOWN,
            "issuer trust unresolved: no caller-trusted issuers (hash alone is not authorization)",
        )
    if passport.issuer_id not in trusted_issuers or mark("recognized"):
        return verdict(
            Decision.PROTECTIVE_STOP,
            "unauthorized: issuer is not a caller-trusted issuer (hash alone is not authorization)",
        )
    for label, refs, verified in (
        ("authority", passport.authority_refs, verified_authority_refs),
        ("evidence", passport.evidence_refs, verified_evidence_refs),
        ("provenance", passport.provenance_refs, verified_provenance_refs),
    ):
        if not refs:
            return verdict(
                Decision.PROTECTIVE_STOP if label == "authority" else Decision.UNRESOLVED_UNKNOWN,
                f"unauthorized: no {label} reference",
            )
        if any(not ref or ref == UNKNOWN for ref in refs) or not set(refs) <= verified:
            return verdict(
                Decision.UNRESOLVED_UNKNOWN,
                f"{label} references unresolved: not all caller-verified",
            )
    if (
        passport.organization_id != context.organization_id
        or passport.subsection_id != context.subsection_id
    ):
        return verdict(
            Decision.PROTECTIVE_STOP, "mismatched organization/subsection for this front door"
        )
    if moment < passport.issued_at:
        return verdict(Decision.PROTECTIVE_STOP, "passport not yet valid")
    if moment >= passport.expires_at:
        return verdict(Decision.PROTECTIVE_STOP, "passport expired")
    if (
        context.required_policy_version
        and passport.policy_version != context.required_policy_version
    ):
        return verdict(Decision.RECHECK_REQUIRED, "policy version changed", ("policy_version",))
    if (
        mark("valid")
        or not context.action
        or context.action == UNKNOWN
        or context.action not in passport.scope
    ):  # exact scope only; no wildcard
        return verdict(
            Decision.PROTECTIVE_STOP,
            f"unauthorized: scope does not cover action {context.action!r}",
        )
    leaving = context.boundary in (
        Boundary.LEAVING_RESPECTED,
        Boundary.LEAVING_READ_BACK,
        Boundary.DESTINATION,
    ) or (
        context.boundary is Boundary.FRONT_DOOR and context.destination not in (None, "", UNKNOWN)
    )  # concrete front-door destination must be authorized
    if leaving:
        if not context.destination or context.destination == UNKNOWN:
            return verdict(
                Decision.UNRESOLVED_UNKNOWN, "destination UNKNOWN: unresolved, not authorized"
            )
        if context.destination not in passport.authorized_destinations:
            return verdict(Decision.PROTECTIVE_STOP, "unauthorized destination for this passport")
    if leaving and passport.classification == "private" and "private:export" not in passport.scope:
        return verdict(
            Decision.PROTECTIVE_STOP,
            "private: leaving a respected boundary without private:export scope",
        )
    if context.destructive and f"destructive:{context.action}" not in passport.scope:
        return verdict(Decision.PROTECTIVE_STOP, "destructive action without destructive scope")
    if context.recovery and "recovery" not in passport.scope:
        return verdict(Decision.PROTECTIVE_STOP, "recovery action without recovery scope")

    if mark("scope") or prior_binding is not None:
        if (
            prior_binding.passport_id != passport.passport_id
            or prior_binding.boundary_id != context.boundary_id
        ):
            return verdict(
                Decision.RECHECK_REQUIRED, "binding belongs to another passport/boundary"
            )
        if (
            prior_binding.verified_at.tzinfo is None
            or prior_binding.verified_at > moment
            or (
                max_binding_age is not None and moment - prior_binding.verified_at > max_binding_age
            )
        ):
            return verdict(
                Decision.RECHECK_REQUIRED, "binding verified_at is naive or in the future"
            )
        if (
            prior_binding.fingerprint
            != hashlib.sha256(
                json.dumps(
                    dict(prior_binding.snapshot), sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
        ):
            snapshot = _snapshot(passport)
            changed = tuple(
                name
                for name in BINDING_FIELDS
                if (
                    list(prior_binding.snapshot.get(name))
                    if isinstance(prior_binding.snapshot.get(name), tuple)
                    else prior_binding.snapshot.get(name)
                )
                != (list(snapshot[name]) if isinstance(snapshot[name], tuple) else snapshot[name])
            )
            return verdict(
                Decision.RECHECK_REQUIRED,
                "binding fingerprint does not match snapshot",
                changed,
            )
        snapshot = _snapshot(passport)
        changed = tuple(
            name
            for name in BINDING_FIELDS
            if (
                list(prior_binding.snapshot.get(name))
                if isinstance(prior_binding.snapshot.get(name), tuple)
                else prior_binding.snapshot.get(name)
            )
            != (list(snapshot[name]) if isinstance(snapshot[name], tuple) else snapshot[name])
        )
        if changed:
            return verdict(Decision.RECHECK_REQUIRED, "verified binding changed", changed)
        return verdict(
            Decision.ALLOW_REUSED, "unchanged verified binding reused", (), prior_binding
        )

    binding = _make_binding(passport, context.boundary_id, now=moment)
    return verdict(Decision.ALLOW_CHECKED, "front-door check passed", (), binding)


__all__ = [
    "UNKNOWN",
    "SCHEMA_VERSION",
    "BINDING_FIELDS",
    "PASSPORT_SCHEMA",
    "Decision",
    "Boundary",
    "Passport",
    "FrontDoorContext",
    "VerifiedBinding",
    "PassportVerdict",
    "binding_fingerprint",
    "check_passport",
    "from_front_door_passport",
]

# --- Integration preparation (A -> B), design unknowns recorded, not invented ---
# Trusted-issuer source, binding issuance authority, signing/key custody,
# revocation feed, and binding persistence are UNKNOWN until Adrien/Job A
# decide them.  Callers supply trusted_issuers and verified reference sets;
# check_passport issues an in-memory VerifiedBinding only.  No production
# issuer, key, or registry is created here.
INTEGRATION_UNKNOWNS = (
    "trusted issuer source and rotation",
    "binding issuance authority and signing/key custody",
    "revocation feed and freshness bound",
    "binding persistence and cross-process reuse",
    "grant record storage: shared passport fields vs separate signed record",
    "destination registry source for authorized_destinations",
)
