import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from garvis.passport_immune import (  # noqa: E402
    UNKNOWN,
    Decision,
    FrontDoorContext,
    Passport,
    binding_fingerprint,
    check_passport,
)

NOW = datetime(2026, 12, 28, 19, 30, tzinfo=timezone.utc)
TRUSTED = frozenset({"issuer:test-fixture"})  # test fixture only, not a production issuer


def passport(**overrides):
    base = Passport(
        passport_id="passport:test-1",
        subject_id="subject:test-1",
        subject_type="engine",
        organization_id="org:respected",
        subsection_id="subsection:passport",
        issuer_id="issuer:test-fixture",
        authority_refs=("authority:test-1",),
        evidence_refs=("evidence:test-1",),
        provenance_refs=("provenance:test-1",),
        scope=("propagate",),
        artifact_digest="sha256:fixture",
        issued_at=NOW - timedelta(hours=1),
        expires_at=NOW + timedelta(hours=1),
        policy_version="policy/1",
    )
    return replace(base, **overrides)


def door(**overrides):
    base = FrontDoorContext(
        boundary_id="front-door:org:respected/subsection:passport",
        organization_id="org:respected",
        subsection_id="subsection:passport",
        action="propagate",
        at_front_door=True,
    )
    return replace(base, **overrides)


def check(p=None, ctx=None, **kw):
    return check_passport(p or passport(), ctx or door(), now=NOW, trusted_issuers=TRUSTED, **kw)


def test_front_door_passes_and_issues_binding():
    verdict = check()
    assert verdict.decision is Decision.ALLOW_CHECKED
    assert verdict.binding is not None
    assert verdict.binding.fingerprint == binding_fingerprint(passport())


def test_inside_respected_bounds_flows_undisturbed():
    ctx = door(at_front_door=False, inside_respected=True)
    # Even an untrusted issuer is not re-measured between the lines;
    # the respected check sits at the front door / exit, not mid-flow.
    verdict = check_passport(passport(issuer_id="issuer:other"), ctx, now=NOW)
    assert verdict.decision is Decision.ALLOW_FLOW


def test_hash_alone_is_not_authorization():
    ctx = door(expected_artifact_digest="sha256:fixture")
    verdict = check_passport(passport(), ctx, now=NOW)  # no trusted issuers supplied
    assert verdict.decision is Decision.PROTECTIVE_STOP
    assert "hash alone" in verdict.reasons[0]


def test_unknown_identity_stays_unknown_and_stops():
    verdict = check(passport(subject_id=UNKNOWN))
    assert verdict.decision is Decision.PROTECTIVE_STOP
    assert "UNKNOWN" in verdict.reasons[0]


@pytest.mark.parametrize(
    "overrides,ctx_overrides,kw,fragment",
    [
        ({"revoked": True}, {}, {}, "revoked"),
        ({}, {}, {"revoked_passport_ids": frozenset({"passport:test-1"})}, "revoked"),
        ({"contradictions": ("identity conflict",)}, {}, {}, "contradiction"),
        ({}, {"expected_artifact_digest": "sha256:other"}, {}, "mismatched"),
        ({"expires_at": NOW - timedelta(seconds=1)}, {}, {}, "expired"),
        ({"issued_at": NOW + timedelta(hours=1)}, {}, {}, "not yet valid"),
        ({"authority_refs": ()}, {}, {}, "authority"),
        ({"evidence_refs": ()}, {}, {}, "evidence"),
        ({"provenance_refs": ()}, {}, {}, "evidence"),
        ({"scope": ("read",)}, {}, {}, "scope"),
        ({"organization_id": "org:elsewhere"}, {}, {}, "mismatched"),
        ({"classification": "private"}, {"leaving_respected": True}, {}, "private"),
        ({}, {"destructive": True}, {}, "destructive"),
        ({}, {"recovery": True}, {}, "recovery"),
    ],
)
def test_protective_stops_preserve_good_reason(overrides, ctx_overrides, kw, fragment):
    verdict = check(passport(**overrides), door(**ctx_overrides), **kw)
    assert verdict.decision is Decision.PROTECTIVE_STOP
    assert fragment in verdict.reasons[0]


def test_private_destructive_recovery_pass_with_explicit_scope():
    p = passport(classification="private", scope=("propagate", "private:export", "destructive:propagate", "recovery"))
    ctx = door(leaving_respected=True, destructive=True, recovery=True)
    assert check(p, ctx).decision is Decision.ALLOW_CHECKED


def test_unchanged_verified_binding_is_reused():
    first = check()
    second = check(prior_binding=first.binding)
    assert second.decision is Decision.ALLOW_REUSED
    assert second.binding is first.binding


@pytest.mark.parametrize(
    "overrides,changed",
    [
        ({"subject_id": "subject:test-2"}, "subject_id"),
        ({"authority_refs": ("authority:test-2",)}, "authority_refs"),
        ({"artifact_digest": "sha256:changed"}, "artifact_digest"),
        ({"scope": ("propagate", "read")}, "scope"),
        ({"expires_at": NOW + timedelta(hours=2)}, "expires_at"),
        ({"policy_version": "policy/2"}, "policy_version"),
    ],
)
def test_changed_binding_forces_recheck_only_for_changed_field(overrides, changed):
    first = check()
    verdict = check(passport(**overrides), prior_binding=first.binding)
    assert verdict.decision is Decision.RECHECK_REQUIRED
    assert verdict.changed_fields == (changed,)


def test_policy_version_mismatch_rechecks():
    verdict = check(ctx=door(required_policy_version="policy/2"))
    assert verdict.decision is Decision.RECHECK_REQUIRED
    assert verdict.changed_fields == ("policy_version",)


def test_schema_round_trip_and_strictness():
    p = passport()
    assert Passport.from_dict(p.to_dict()) == p
    bad = p.to_dict()
    bad["invented_key"] = "nope"
    with pytest.raises(ValueError):
        Passport.from_dict(bad)
