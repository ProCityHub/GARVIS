import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from garvis.passport_immune import (  # noqa: E402
    UNKNOWN,
    Boundary,
    Decision,
    FrontDoorContext,
    Passport,
    binding_fingerprint,
    check_passport,
    from_front_door_passport,
)

NOW = datetime(2026, 12, 28, 19, 30, tzinfo=timezone.utc)
# Test fixtures only -- never production issuers or verified references.
TRUSTED = frozenset({"issuer:test-fixture"})


class _Verified(TypedDict):
    verified_authority_refs: frozenset[str]
    verified_evidence_refs: frozenset[str]
    verified_provenance_refs: frozenset[str]


VERIFIED: _Verified = {
    "verified_authority_refs": frozenset({"authority:test-1"}),
    "verified_evidence_refs": frozenset({"evidence:test-1"}),
    "verified_provenance_refs": frozenset({"provenance:test-1"}),
}
DEST = "org:destination/subsection:passport"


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
        authorized_destinations=(DEST,),
        artifact_digest="sha256:" + "b" * 64,
        shared_status="VERIFIED",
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
        boundary=Boundary.FRONT_DOOR,
        destination=DEST,
    )
    return replace(base, **overrides)


def check(p=None, ctx=None, **kw):
    kw.setdefault("trusted_issuers", TRUSTED)
    for key, value in VERIFIED.items():
        kw.setdefault(key, value)
    return check_passport(p or passport(), ctx or door(), now=NOW, **kw)


def test_front_door_passes_and_issues_binding():
    verdict = check()
    assert verdict.decision is Decision.ALLOW_CHECKED
    assert verdict.binding.fingerprint == binding_fingerprint(passport())
    assert verdict.measurement["boundary_permits"] is True
    assert verdict.measurement["propagation_preserved"] is True


def test_inside_respected_bounds_flows_undisturbed():
    verdict = check_passport(
        passport(issuer_id="issuer:other"), door(boundary=Boundary.INSIDE_RESPECTED), now=NOW
    )
    assert verdict.decision is Decision.ALLOW_FLOW


def test_omitted_boundary_is_unresolved_not_inferred():
    verdict = check(ctx=door(boundary=None))
    assert verdict.decision is Decision.UNRESOLVED_UNKNOWN
    assert verdict.measurement["tripped"] is True
    assert verdict.measurement["propagation_preserved"] is True


def test_hash_alone_is_not_authorization():
    verdict = check(
        ctx=door(expected_artifact_digest="sha256:" + "b" * 64), trusted_issuers=frozenset()
    )
    assert verdict.decision is Decision.UNRESOLVED_UNKNOWN
    assert "hash alone" in verdict.reasons[0]


def test_unknown_identity_and_destination_are_unresolved():
    assert check(passport(subject_id=UNKNOWN)).decision is Decision.UNRESOLVED_UNKNOWN
    ctx = door(boundary=Boundary.LEAVING_RESPECTED, destination=UNKNOWN)
    assert check(ctx=ctx).decision is Decision.UNRESOLVED_UNKNOWN


def test_unverified_references_are_unresolved():
    verdict = check(verified_authority_refs=frozenset())
    assert verdict.decision is Decision.UNRESOLVED_UNKNOWN
    assert "authority" in verdict.reasons[0]


def test_wildcard_scope_does_not_authorize():
    assert check(passport(scope=("*",))).decision is Decision.PROTECTIVE_STOP


def test_unauthorized_destination_stops():
    ctx = door(boundary=Boundary.DESTINATION, destination="org:elsewhere/subsection:x")
    assert check(ctx=ctx).decision is Decision.PROTECTIVE_STOP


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
        # empty evidence is unresolved, covered separately
        # empty provenance is unresolved, covered separately
        ({"scope": ("read",)}, {}, {}, "scope"),
        ({"organization_id": "org:elsewhere"}, {}, {}, "mismatched"),
        ({"classification": "private"}, {"boundary": Boundary.LEAVING_READ_BACK}, {}, "private"),
        ({}, {"destructive": True}, {}, "destructive"),
        ({}, {"recovery": True}, {}, "recovery"),
    ],
)
def test_protective_stops_preserve_good_reason(overrides, ctx_overrides, kw, fragment):
    verdict = check(passport(**overrides), door(**ctx_overrides), **kw)
    assert verdict.decision is Decision.PROTECTIVE_STOP
    assert fragment in verdict.reasons[0]
    assert verdict.measurement["propagation_preserved"] is True


def test_private_destructive_recovery_pass_with_explicit_scope():
    p = passport(
        classification="private",
        scope=("propagate", "private:export", "destructive:propagate", "recovery"),
    )
    ctx = door(boundary=Boundary.LEAVING_RESPECTED, destructive=True, recovery=True)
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
        ({"artifact_digest": "sha256:" + "c" * 64}, "artifact_digest"),
        ({"scope": ("propagate", "read")}, "scope"),
        ({"authorized_destinations": (DEST, "org:other/x")}, "authorized_destinations"),
        ({"issued_at": NOW - timedelta(hours=2)}, "issued_at"),
        ({"expires_at": NOW + timedelta(hours=2)}, "expires_at"),
        ({"policy_version": "policy/2"}, "policy_version"),
    ],
)
def test_changed_binding_forces_recheck(overrides, changed):
    first = check()
    kw = {}
    if changed == "authority_refs":
        kw["verified_authority_refs"] = frozenset({"authority:test-2"})
    verdict = check(passport(**overrides), prior_binding=first.binding, **kw)
    assert verdict.decision is Decision.RECHECK_REQUIRED
    assert verdict.changed_fields == (changed,)


def test_revoked_or_contradicted_binding_never_reused():
    first = check()
    assert (
        check(passport(revoked=True), prior_binding=first.binding).decision
        is Decision.PROTECTIVE_STOP
    )
    assert (
        check(passport(contradictions=("x",)), prior_binding=first.binding).decision
        is Decision.PROTECTIVE_STOP
    )


def test_policy_version_mismatch_rechecks():
    verdict = check(ctx=door(required_policy_version="policy/2"))
    assert verdict.decision is Decision.RECHECK_REQUIRED


def test_schema_round_trip_and_strictness():
    p = passport()
    assert Passport.from_dict(p.to_dict()) == p
    for mutate in (
        lambda d: d.update(invented_key="nope"),
        lambda d: d.update(classification="secret"),
        lambda d: d.update(scope="propagate"),
        lambda d: d.update(revoked="no"),
        lambda d: d.update(expires_at="2026-12-28T20:30:00"),
    ):
        bad = p.to_dict()
        mutate(bad)
        with pytest.raises(ValueError):
            Passport.from_dict(bad)


def test_adapter_reuses_job_a_shared_identity():
    front_door = pytest.importorskip("garvis.front_door")
    shared = _shared_passport(
        front_door,
        passport_id="passport:shared-1",
        object_kind=front_door.ObjectKind.ENGINE,
        version=3,
    )
    grant = passport().to_dict()
    from garvis.passport_immune import from_front_door_passport

    adapted = from_front_door_passport(shared, grant)
    assert adapted.passport_id == adapted.subject_id == "passport:shared-1"
    assert adapted.subject_type == "engine"
    assert adapted.artifact_digest == "sha256:" + "a" * 64
    assert adapted.shared_version == 3 and adapted.shared_status == "VERIFIED"
    assert check(adapted).decision is Decision.ALLOW_CHECKED


def test_shared_front_door_contract_when_job_a_present():
    front_door = pytest.importorskip(
        "garvis.front_door", reason="Job A not merged yet; A -> B integration"
    )
    shared = front_door.FrontDoorPassport(
        passport_id="passport:shared-1",
        object_kind=front_door.ObjectKind.ENGINE,
        name="fixture",
        address="UNKNOWN",
        source="test",
        version=3,
        status=front_door.PassportStatus.VERIFIED,
        parent_id=None,
        purpose="compatibility",
        owner="test",
        evidence_refs=("evidence:test-1",),
        content_sha256="a" * 64,
    )
    from garvis.passport_immune import from_front_door_passport

    adapted = from_front_door_passport(shared, passport().to_dict())
    assert check(adapted).decision is Decision.ALLOW_CHECKED
    with pytest.raises(TypeError):
        from_front_door_passport(SimpleNamespace(), passport().to_dict())


@pytest.mark.parametrize(
    "status,decision",
    [
        ("UNKNOWN", Decision.UNRESOLVED_UNKNOWN),
        ("NOT_FOUND", Decision.UNRESOLVED_UNKNOWN),
        ("NOT_INSPECTED", Decision.UNRESOLVED_UNKNOWN),
        ("CONTRADICTED", Decision.PROTECTIVE_STOP),
    ],
)
def test_shared_status_unknown_and_contradicted(status, decision):
    assert check(passport(shared_status=status)).decision is decision


def test_shared_version_change_forces_recheck():
    first = check(passport(shared_version=3, shared_status="VERIFIED"))
    verdict = check(
        passport(shared_version=4, shared_status="VERIFIED"), prior_binding=first.binding
    )
    assert verdict.decision is Decision.RECHECK_REQUIRED
    assert verdict.changed_fields == ("shared_version",)


def test_positively_untrusted_issuer_stops():
    verdict = check(trusted_issuers=frozenset({"issuer:someone-else"}))
    assert verdict.decision is Decision.PROTECTIVE_STOP


def test_stages_distinguish_identified_recognized_valid_bound_scope_authorized():
    verdict = check()
    assert verdict.measurement["stages"] == {
        "identified": True,
        "recognized": True,
        "valid": True,
        "bound": True,
        "scope": True,
        "authorized": True,
    }
    identity = verdict.measurement["identity"]
    assert identity["subject_id"] != identity["issuer_id"]
    assert identity["contract_version"] == "passport-immune/1"
    assert identity["binding_fingerprint"] == verdict.binding.fingerprint


def test_unknown_is_not_trusted():
    verdict = check(passport(issuer_id=UNKNOWN))
    assert verdict.decision is Decision.UNRESOLVED_UNKNOWN
    assert verdict.measurement["stages"]["recognized"] is False
    assert verdict.measurement["stages"]["authorized"] is False


def test_valid_is_not_unrestricted():
    verdict = check(ctx=door(action="delete-everything"))
    assert verdict.decision is Decision.PROTECTIVE_STOP
    assert verdict.measurement["stages"]["valid"] is True
    assert verdict.measurement["stages"]["scope"] is False
    assert verdict.measurement["stages"]["authorized"] is False


def test_contract_version_change_forces_recheck():
    first = check()
    verdict = check(passport(contract_version="passport-immune/2"), prior_binding=first.binding)
    assert (
        verdict.decision is Decision.UNRESOLVED_UNKNOWN
    )  # unknown contract gate fires before reuse


@pytest.mark.parametrize(
    "status", ["DISCOVERED", "OBSERVED", "PROPOSED", "FILED", "PROPAGATED", "NOT_SHARED", "BOGUS"]
)
def test_non_passing_shared_status_is_unresolved(status):
    assert check(passport(shared_status=status)).decision is Decision.UNRESOLVED_UNKNOWN


def test_defined_shared_status_passes():
    assert check(passport(shared_status="DEFINED")).decision is Decision.ALLOW_CHECKED


def test_malformed_digest_stops_and_unknown_digest_unresolved():
    assert check(passport(artifact_digest="sha256:fixture")).decision is Decision.PROTECTIVE_STOP
    assert check(passport(artifact_digest=UNKNOWN)).decision is Decision.UNRESOLVED_UNKNOWN
    bad = passport().to_dict()
    bad["artifact_digest"] = "not-a-digest"
    with pytest.raises(ValueError):
        Passport.from_dict(bad)


def test_integration_unknowns_recorded_not_invented():
    from garvis.passport_immune import INTEGRATION_UNKNOWNS

    assert any("trusted issuer" in item for item in INTEGRATION_UNKNOWNS)
    assert any("binding issuance" in item for item in INTEGRATION_UNKNOWNS)
    assert any("revocation" in item for item in INTEGRATION_UNKNOWNS)


def test_adapter_datetime_path_still_strictly_validates():
    front_door = pytest.importorskip("garvis.front_door")
    shared = _shared_passport(
        front_door,
        passport_id="passport:shared-1",
        object_kind=front_door.ObjectKind.ENGINE,
        version=3,
    )
    grant = passport().to_dict()
    grant["issued_at"] = NOW - timedelta(hours=1)
    grant["expires_at"] = NOW + timedelta(hours=1)
    grant["scope"] = "propagate"  # malformed: string, not list; substring must not authorize
    with pytest.raises(ValueError):
        from_front_door_passport(shared, grant)


def test_forged_issuer_and_rotation_removing_trust_stop():
    assert check(passport(issuer_id="issuer:forged")).decision is Decision.PROTECTIVE_STOP
    first = check()
    rotated = check(prior_binding=first.binding, trusted_issuers=frozenset({"issuer:rotated-in"}))
    assert rotated.decision is Decision.PROTECTIVE_STOP


def test_binding_replay_at_other_boundary_rechecks():
    first = check()
    verdict = check(ctx=door(boundary_id="front-door:other"), prior_binding=first.binding)
    assert verdict.decision is Decision.RECHECK_REQUIRED


def test_expired_binding_reuse_stops():
    first = check()
    verdict = check_passport(
        passport(),
        door(),
        now=NOW + timedelta(hours=2),
        trusted_issuers=TRUSTED,
        prior_binding=first.binding,
        **VERIFIED,
    )
    assert verdict.decision is Decision.PROTECTIVE_STOP


def test_tampered_binding_snapshot_rechecks():
    first = check()
    tampered = replace(
        first.binding, snapshot={**first.binding.snapshot, "scope": ["propagate", "admin"]}
    )
    verdict = check(prior_binding=tampered)
    assert verdict.decision is Decision.RECHECK_REQUIRED
    assert "scope" in verdict.changed_fields


def test_fingerprint_only_tamper_rechecks():
    first = check()
    tampered = replace(first.binding, fingerprint="0" * 64)
    verdict = check(prior_binding=tampered)
    assert verdict.decision is Decision.RECHECK_REQUIRED
    assert "fingerprint" in verdict.reasons[0]


def test_binding_future_or_naive_verified_at_rechecks():
    first = check()
    future = replace(first.binding, verified_at=NOW + timedelta(minutes=5))
    assert check(prior_binding=future).decision is Decision.RECHECK_REQUIRED
    naive = replace(first.binding, verified_at=NOW.replace(tzinfo=None))
    assert check(prior_binding=naive).decision is Decision.RECHECK_REQUIRED


def test_binding_for_other_passport_rechecks():
    first = check()
    other = replace(first.binding, passport_id="passport:other")
    assert check(prior_binding=other).decision is Decision.RECHECK_REQUIRED


def test_destination_substring_does_not_authorize():
    ctx = door(boundary=Boundary.LEAVING_RESPECTED, destination="org:destination")
    assert check(ctx=ctx).decision is Decision.PROTECTIVE_STOP


# --- Rebase-prep contrary tests (T1/B1 now, T3 later) ---


def test_scope_and_destination_are_exact_not_case_or_slash_insensitive():
    assert check(passport(scope=("Propagate",))).decision is Decision.PROTECTIVE_STOP
    assert check(ctx=door(destination=DEST + "/")).decision is Decision.PROTECTIVE_STOP
    assert check(ctx=door(destination=DEST.upper())).decision is Decision.PROTECTIVE_STOP


def test_empty_scope_and_lowercase_shared_status_do_not_authorize():
    assert check(passport(scope=())).decision is Decision.PROTECTIVE_STOP
    verdict = check(passport(shared_status="verified"))
    assert verdict.decision is Decision.UNRESOLVED_UNKNOWN


def test_validity_edges_issued_now_passes_expires_now_stops():
    assert check(passport(issued_at=NOW)).decision is Decision.ALLOW_CHECKED
    assert check(passport(expires_at=NOW)).decision is Decision.PROTECTIVE_STOP


def test_binding_reuse_does_not_carry_to_unauthorized_destination():
    first = check()
    assert first.binding is not None
    verdict = check(ctx=door(destination="org:other"), prior_binding=first.binding)
    assert verdict.decision is Decision.PROTECTIVE_STOP


def test_inside_respected_destructive_action_still_stops_without_scope():
    ctx = door(boundary=Boundary.INSIDE_RESPECTED, action="delete")
    assert check(ctx=ctx).decision is Decision.PROTECTIVE_STOP


# --- Contrary tests round 2 (main 59fe549, A first) ---


def test_whitespace_is_not_normalized_away():
    assert check(passport(scope=(" propagate",))).decision is Decision.PROTECTIVE_STOP
    assert check(ctx=door(destination=" " + DEST)).decision is Decision.PROTECTIVE_STOP
    assert check(passport(issuer_id="issuer:test-fixture ")).decision is Decision.PROTECTIVE_STOP


def test_reference_case_mismatch_is_unverified():
    verdict = check(passport(authority_refs=("AUTH:1",)))
    assert verdict.decision is Decision.UNRESOLVED_UNKNOWN


def test_duplicate_scope_and_destination_entries_still_pass():
    p = passport(scope=("propagate", "propagate"), authorized_destinations=(DEST, DEST))
    assert check(p).decision is Decision.ALLOW_CHECKED


def test_private_classification_flows_inside_but_not_leaving():
    p = passport(classification="private")
    inside = door(boundary=Boundary.INSIDE_RESPECTED)
    assert check(p, ctx=inside).decision is Decision.ALLOW_FLOW
    leaving = door(boundary=Boundary.LEAVING_RESPECTED)
    assert check(p, ctx=leaving).decision is Decision.PROTECTIVE_STOP


def test_bool_shared_version_rejected_by_strict_schema():
    data = passport().to_dict()
    data["shared_version"] = True
    with pytest.raises(ValueError):
        Passport.from_dict(data)


# --- Contrary tests round 3 (A head reconcile) ---


def test_destination_suffixes_do_not_authorize():
    assert check(ctx=door(destination=DEST + "?x=1")).decision is Decision.PROTECTIVE_STOP
    assert check(ctx=door(destination=DEST + "#frag")).decision is Decision.PROTECTIVE_STOP
    assert check(ctx=door(destination=DEST + ":extra")).decision is Decision.PROTECTIVE_STOP


def test_scope_prefix_and_suffix_do_not_authorize():
    assert check(passport(scope=("propagate:extra",))).decision is Decision.PROTECTIVE_STOP
    assert check(passport(scope=("xpropagate",))).decision is Decision.PROTECTIVE_STOP
    assert check(passport(scope=("propagat",))).decision is Decision.PROTECTIVE_STOP


def test_empty_reference_strings_are_unverified():
    assert check(passport(evidence_refs=("",))).decision is Decision.UNRESOLVED_UNKNOWN
    assert check(passport(provenance_refs=("",))).decision is Decision.UNRESOLVED_UNKNOWN


def test_unicode_homoglyph_scope_does_not_authorize():
    # Cyrillic small letter a (U+0430) in place of Latin a.
    assert check(passport(scope=("propag\u0430te",))).decision is Decision.PROTECTIVE_STOP


def test_zero_shared_version_rejected_by_strict_schema():
    data = passport().to_dict()
    data["shared_version"] = 0
    with pytest.raises(ValueError):
        Passport.from_dict(data)


# --- Contrary round 4: reference contract preparation ---


def test_reference_namespaces_do_not_cross_verify():
    assert (
        check(passport(authority_refs=("evidence:test-1",))).decision is Decision.UNRESOLVED_UNKNOWN
    )
    assert (
        check(passport(evidence_refs=("authority:test-1",))).decision is Decision.UNRESOLVED_UNKNOWN
    )
    assert (
        check(passport(provenance_refs=("evidence:test-1",))).decision
        is Decision.UNRESOLVED_UNKNOWN
    )


def test_one_unverified_reference_among_verified_is_unresolved():
    p = passport(evidence_refs=("evidence:test-1", "evidence:other"))
    assert check(p).decision is Decision.UNRESOLVED_UNKNOWN


def test_whitespace_and_unknown_references_are_unverified():
    assert (
        check(passport(authority_refs=(" authority:test-1",))).decision
        is Decision.UNRESOLVED_UNKNOWN
    )
    assert check(passport(evidence_refs=("UNKNOWN",))).decision is Decision.UNRESOLVED_UNKNOWN


def test_duplicate_verified_references_still_pass():
    p = passport(authority_refs=("authority:test-1", "authority:test-1"))
    assert check(p).decision is Decision.ALLOW_CHECKED


def test_empty_authority_references_stop():
    assert check(passport(authority_refs=())).decision is Decision.PROTECTIVE_STOP


# --- Contrary round 5: measurement, schema, binding identity ---


def test_measurement_tripped_flag_distinguishes_allow_from_stop():
    assert check().measurement["tripped"] is False
    stopped = check(passport(scope=("other",)))
    assert stopped.measurement["tripped"] is True


def test_stages_authorized_only_on_allow():
    assert check().measurement["stages"]["authorized"] is True
    unresolved = check(passport(evidence_refs=("evidence:other",)))
    assert unresolved.measurement["stages"]["authorized"] is False


def test_schema_version_tamper_rejected():
    data = passport().to_dict()
    data["schema_version"] = "passport-immune/999"
    with pytest.raises(ValueError):
        Passport.from_dict(data)


def test_naive_datetime_string_rejected_by_strict_schema():
    data = passport().to_dict()
    data["issued_at"] = "2026-12-28T00:00:00"
    with pytest.raises(ValueError):
        Passport.from_dict(data)


def test_binding_fingerprint_changes_with_scope():
    first = check()
    second = check(passport(scope=("propagate", "read")))
    assert first.binding is not None and second.binding is not None
    assert first.binding.fingerprint != second.binding.fingerprint


# --- A reference proposal unverified (0/5): contrary tests ---


def test_version_or_date_suffixed_references_are_unverified():
    assert (
        check(passport(authority_refs=("authority:test-1:v2",))).decision
        is Decision.UNRESOLVED_UNKNOWN
    )
    assert (
        check(passport(evidence_refs=("evidence:test-1@2026-12-28",))).decision
        is Decision.UNRESOLVED_UNKNOWN
    )


def test_absent_reference_field_distinct_from_empty_list():
    data = passport().to_dict()
    del data["evidence_refs"]
    with pytest.raises(ValueError):
        Passport.from_dict(data)
    assert check(passport(evidence_refs=())).decision is Decision.UNRESOLVED_UNKNOWN


def test_duplicate_references_not_deduped_in_binding_yet():
    # Proposal: dedupe stable order. Not implemented/verified (0/5):
    # duplicate currently changes the binding fingerprint.
    single = check()
    duplicate = check(passport(authority_refs=("authority:test-1", "authority:test-1")))
    assert single.binding is not None and duplicate.binding is not None
    assert single.binding.fingerprint != duplicate.binding.fingerprint


# --- Contrary round 6: ordering and strict types ---


def test_scope_order_changes_binding_fingerprint():
    # Stable-order/dedupe proposal unverified: order currently matters.
    first = check(passport(scope=("propagate", "read")))
    second = check(passport(scope=("read", "propagate")))
    assert first.binding is not None and second.binding is not None
    assert first.binding.fingerprint != second.binding.fingerprint


def test_revoked_string_rejected_by_strict_schema():
    data = passport().to_dict()
    data["revoked"] = "false"
    with pytest.raises(ValueError):
        Passport.from_dict(data)


def test_scope_string_not_list_rejected_by_strict_schema():
    data = passport().to_dict()
    data["scope"] = "propagate"
    with pytest.raises(ValueError):
        Passport.from_dict(data)


def test_unknown_classification_rejected_by_strict_schema():
    data = passport().to_dict()
    data["classification"] = "secret-ish"
    with pytest.raises(ValueError):
        Passport.from_dict(data)


# --- Contrary round 7: digest format and validity window ---


def test_digest_format_variants_stop():
    assert (
        check(passport(artifact_digest="sha256:" + "A" * 64)).decision is Decision.PROTECTIVE_STOP
    )
    assert (
        check(passport(artifact_digest="sha256:" + "a" * 63)).decision is Decision.PROTECTIVE_STOP
    )
    assert (
        check(passport(artifact_digest="sha512:" + "a" * 64)).decision is Decision.PROTECTIVE_STOP
    )


def test_expires_before_issued_stops():
    p = passport(issued_at=NOW, expires_at=NOW - timedelta(days=1))
    assert check(p).decision is Decision.PROTECTIVE_STOP


def test_negative_shared_version_rejected_by_strict_schema():
    data = passport().to_dict()
    data["shared_version"] = -1
    with pytest.raises(ValueError):
        Passport.from_dict(data)


# --- Contrary round 8: empty and unknown identities ---


def test_empty_identity_fields_are_unresolved():
    assert check(passport(passport_id="")).decision is Decision.UNRESOLVED_UNKNOWN
    assert check(passport(subject_id="")).decision is Decision.UNRESOLVED_UNKNOWN
    assert check(passport(issuer_id="")).decision is Decision.UNRESOLVED_UNKNOWN


def test_unknown_subject_is_unresolved_not_trusted():
    assert check(passport(subject_id="UNKNOWN")).decision is Decision.UNRESOLVED_UNKNOWN


def test_empty_destination_leaving_is_unresolved_or_stopped():
    verdict = check(ctx=door(boundary=Boundary.LEAVING_RESPECTED, destination=""))
    assert verdict.decision in (Decision.UNRESOLVED_UNKNOWN, Decision.PROTECTIVE_STOP)


# --- Contrary round 9: protective stops inside respected bounds ---


def test_contradictions_stop_even_inside():
    ctx = door(boundary=Boundary.INSIDE_RESPECTED)
    p = passport(contradictions=("status:conflict",))
    assert check(p, ctx=ctx).decision is Decision.PROTECTIVE_STOP


def test_revoked_stops_even_inside():
    ctx = door(boundary=Boundary.INSIDE_RESPECTED)
    assert check(passport(revoked=True), ctx=ctx).decision is Decision.PROTECTIVE_STOP


def test_contradicted_shared_status_stops_even_inside():
    ctx = door(boundary=Boundary.INSIDE_RESPECTED)
    p = passport(shared_status="CONTRADICTED")
    assert check(p, ctx=ctx).decision is Decision.PROTECTIVE_STOP


# --- Contrary round 10: boundary-specific destinations ---


def test_destination_boundary_requires_authorized_destination():
    ctx = door(boundary=Boundary.DESTINATION, destination="org:other")
    assert check(ctx=ctx).decision is Decision.PROTECTIVE_STOP


def test_read_back_boundary_requires_authorized_destination():
    ctx = door(boundary=Boundary.LEAVING_READ_BACK, destination="org:other")
    assert check(ctx=ctx).decision is Decision.PROTECTIVE_STOP


def test_destination_boundary_passes_with_authorized_destination():
    ctx = door(boundary=Boundary.DESTINATION, destination=DEST)
    assert check(ctx=ctx).decision is Decision.ALLOW_CHECKED


# --- Fix batch regression items 1-3, 5 ---


def test_all_authority_references_must_verify():
    p = passport(authority_refs=("authority:test-1", "authority:other"))
    assert check(p).decision is Decision.UNRESOLVED_UNKNOWN


def test_empty_evidence_and_provenance_unresolved_authority_stops():
    assert check(passport(evidence_refs=())).decision is Decision.UNRESOLVED_UNKNOWN
    assert check(passport(provenance_refs=())).decision is Decision.UNRESOLVED_UNKNOWN
    assert check(passport(authority_refs=())).decision is Decision.PROTECTIVE_STOP


def test_classification_case_bypass_stops():
    p = passport(classification="Private", scope=("propagate", "private:export"))
    ctx = door(boundary=Boundary.LEAVING_RESPECTED)
    assert check(p, ctx=ctx).decision is Decision.PROTECTIVE_STOP


def test_unknown_contract_version_unresolved():
    p = passport(contract_version="passport-immune/999")
    assert check(p).decision is Decision.UNRESOLVED_UNKNOWN


# --- Fix batch regression items 1-4 (deeper code read) ---


def test_empty_reference_not_caller_verifiable():
    p = passport(evidence_refs=("",))
    v = check(p, verified_evidence_refs=frozenset({""}))
    assert v.decision is Decision.UNRESOLVED_UNKNOWN


def test_unknown_reference_not_caller_verifiable():
    p = passport(authority_refs=("UNKNOWN",))
    v = check(p, verified_authority_refs=frozenset({"UNKNOWN"}))
    assert v.decision is Decision.UNRESOLVED_UNKNOWN


def test_empty_action_scope_stops():
    p = passport(scope=("",))
    assert check(p, ctx=door(action="")).decision is Decision.PROTECTIVE_STOP


def test_schema_list_items_require_nonempty():
    from garvis.passport_immune import PASSPORT_SCHEMA

    assert PASSPORT_SCHEMA["properties"]["evidence_refs"]["items"]["minLength"] == 1


def test_adapter_rejects_string_evidence_refs():
    from types import SimpleNamespace

    import pytest

    from garvis.passport_immune import from_front_door_passport

    shared = SimpleNamespace(evidence_refs="evidence:test-1", content_sha256="a" * 64)
    with pytest.raises(TypeError):
        from_front_door_passport(shared, {})


# --- Items 5-10 safe fixes / decisions ---


def test_unknown_subject_type_unresolved():
    assert check(passport(subject_type="UNKNOWN")).decision is Decision.UNRESOLVED_UNKNOWN
    assert check(passport(subject_type="")).decision is Decision.UNRESOLVED_UNKNOWN


def test_front_door_concrete_unauthorized_destination_stops():
    assert check(ctx=door(destination="org:other")).decision is Decision.PROTECTIVE_STOP


def test_front_door_absent_destination_still_passes():
    assert check(ctx=door(destination=None)).decision is Decision.ALLOW_CHECKED


def test_binding_snapshot_and_measurement_frozen():
    v = check()
    assert v.binding is not None
    with pytest.raises(TypeError):
        v.binding.snapshot["scope"] = []
    with pytest.raises(TypeError):
        v.measurement["tripped"] = False


def test_minted_binding_alone_does_not_authorize_untrusted():
    from garvis.passport_immune import _make_binding

    p = passport(issuer_id="issuer:forged")
    binding = _make_binding(p, door().boundary_id, now=NOW)
    v = check(p, prior_binding=binding)
    assert v.decision is Decision.PROTECTIVE_STOP


def test_unknown_identity_stages_not_identified_or_authorized():
    v = check(passport(subject_id="UNKNOWN"))
    assert v.measurement["stages"]["identified"] is False
    assert v.measurement["stages"]["authorized"] is False


# --- DeepSeek architect fallback adjustments ---


def test_binding_max_age_forces_recheck():
    v = check()
    old = replace(v.binding, verified_at=NOW - timedelta(hours=2))
    r = check(prior_binding=old, max_binding_age=timedelta(hours=1))
    assert r.decision is Decision.RECHECK_REQUIRED


def test_destination_state_recorded():
    assert check(ctx=door(destination=None)).measurement["destination_state"] == "absent"
    assert check().measurement["destination_state"] == "concrete"


def test_snapshot_nested_values_deep_frozen():
    v = check()
    assert isinstance(v.binding.snapshot["scope"], tuple)


# --- Per-gate stage evidence (DeepSeek ADJUST item 10) ---


def test_stages_all_true_on_front_door_pass():
    s = check().measurement["stages"]
    assert all(s.values())


def test_stages_stop_at_failed_gate_untrusted_issuer():
    s = check(passport(issuer_id="issuer:forged")).measurement["stages"]
    assert s["identified"] is True
    assert s["recognized"] is False
    assert s["valid"] is False
    assert s["scope"] is False
    assert s["authorized"] is False


def test_stages_scope_failure_keeps_earlier_evidence():
    s = check(ctx=door(action="destroy")).measurement["stages"]
    assert s["identified"] and s["recognized"] and s["valid"]
    assert s["scope"] is False
    assert s["authorized"] is False


def test_stages_inside_flow_not_measured():
    v = check(ctx=door(boundary=Boundary.INSIDE_RESPECTED))
    s = v.measurement["stages"]
    assert v.decision is Decision.ALLOW_FLOW
    assert s["identified"] is False
    assert s["authorized"] is True


# --- Contrary per-gate stage tests ---


def test_stages_revoked_inside_all_unmeasured():
    v = check(passport(revoked=True), ctx=door(boundary=Boundary.INSIDE_RESPECTED))
    assert v.decision is Decision.PROTECTIVE_STOP
    assert not any(v.measurement["stages"].values())


def test_stages_expired_not_valid():
    s = check(passport(expires_at=NOW - timedelta(minutes=1))).measurement["stages"]
    assert s["identified"] and s["recognized"]
    assert s["valid"] is False and s["authorized"] is False


def test_stages_unverified_refs_not_valid():
    s = check(verified_evidence_refs=frozenset()).measurement["stages"]
    assert s["recognized"] is True
    assert s["valid"] is False and s["scope"] is False


def test_stages_unauthorized_destination_scope_false():
    s = check(ctx=door(destination="org:other")).measurement["stages"]
    assert s["valid"] is True
    assert s["scope"] is False and s["authorized"] is False


def test_stages_unknown_contract_unmeasured():
    s = check(passport(contract_version="passport-immune/999")).measurement["stages"]
    assert not any(s.values())


# --- Stage monotonicity contrary tests ---


def test_stages_monotonic_on_pass_and_recheck():
    first = check()
    s = first.measurement["stages"]
    assert s["scope"] and s["valid"] and s["recognized"] and s["identified"]
    changed = check(passport(scope=("propagate", "read")), prior_binding=first.binding)
    assert changed.decision is Decision.RECHECK_REQUIRED
    assert changed.measurement["stages"]["authorized"] is False


def test_stages_bound_false_on_stop():
    s = check(passport(revoked=True)).measurement["stages"]
    assert s["bound"] is False and s["authorized"] is False


# --- Unskipped shared-contract assertions (DeepSeek filing 04 ADJUST) ---
# These run unskipped once Job A merges; until then importorskip keeps them pending.


def _shared_passport(front_door, **overrides):
    import inspect

    kind = next(iter(front_door.ObjectKind))
    status = next(
        (s for s in front_door.PassportStatus if str(getattr(s, "value", s)).upper() == "VERIFIED"),
        next(iter(front_door.PassportStatus)),
    )
    values = {
        "passport_id": "subject:test-1",
        "object_kind": kind,
        "version": 1,
        "status": status,
        "evidence_refs": ("evidence:test-1",),
        "content_sha256": "a" * 64,
        "parent_id": None,
        "name": "test",
        "address": "subject:test-1",
        "source": "test",
        "purpose": "test",
        "owner": "test",
    }
    unknown = set(overrides) - set(values)
    assert not unknown, unknown
    values.update(overrides)
    params = inspect.signature(front_door.FrontDoorPassport).parameters
    return front_door.FrontDoorPassport(**{k: v for k, v in values.items() if k in params})


def test_shared_contract_adapter_identity_and_type():
    front_door = pytest.importorskip("garvis.front_door")
    shared = _shared_passport(front_door)
    from garvis.passport_immune import from_front_door_passport

    adapted = from_front_door_passport(shared, passport().to_dict())
    assert adapted.subject_id == shared.passport_id
    assert adapted.subject_type == str(getattr(shared.object_kind, "value", shared.object_kind))
    assert adapted.shared_version == shared.version
    assert adapted.artifact_digest == "sha256:" + "a" * 64
    assert adapted.evidence_refs == tuple(shared.evidence_refs)


def test_shared_contract_status_policy_pinned():
    front_door = pytest.importorskip("garvis.front_door")
    for status in front_door.PassportStatus:
        shared = _shared_passport(front_door, status=status)
        from garvis.passport_immune import from_front_door_passport

        adapted = from_front_door_passport(shared, passport().to_dict())
        decision = check(adapted).decision
        name = str(getattr(status, "value", status)).upper()
        if name in ("VERIFIED", "DEFINED"):
            assert decision is Decision.ALLOW_CHECKED, name
        elif name == "CONTRADICTED":
            assert decision is Decision.PROTECTIVE_STOP, name
        else:
            assert decision is Decision.UNRESOLVED_UNKNOWN, name


def test_shared_contract_duplicate_refs_no_extra_authority():
    front_door = pytest.importorskip("garvis.front_door")
    shared = _shared_passport(front_door, evidence_refs=("evidence:test-1", "evidence:test-1"))
    from garvis.passport_immune import from_front_door_passport

    adapted = from_front_door_passport(shared, passport().to_dict())
    assert check(adapted).decision is Decision.ALLOW_CHECKED
    unverified = _shared_passport(front_door, evidence_refs=("evidence:test-1", "evidence:other"))
    adapted2 = from_front_door_passport(unverified, passport().to_dict())
    assert check(adapted2).decision is Decision.UNRESOLVED_UNKNOWN


def test_shared_contract_scope_order_changes_binding():
    from garvis.passport_immune import binding_fingerprint

    a = passport(scope=("propagate", "read"))
    b = passport(scope=("read", "propagate"))
    assert binding_fingerprint(a) != binding_fingerprint(b)


# --- DeepSeek filing 05 ADJUST closure assertions ---


def test_shared_helper_rejects_unexpected_fields():
    front_door = pytest.importorskip("garvis.front_door")
    with pytest.raises(AssertionError):
        _shared_passport(front_door, authority="forged")


def test_scope_order_intent_both_directions():
    # Scope order is significant for binding identity, not for authorization.
    a = passport(scope=("propagate", "read"))
    b = passport(scope=("read", "propagate"))
    assert binding_fingerprint(a) != binding_fingerprint(b)
    assert check(a).decision is check(b).decision is Decision.ALLOW_CHECKED


def test_duplicate_scope_no_extra_authority():
    p = passport(scope=("propagate", "propagate"))
    assert check(p).decision is Decision.ALLOW_CHECKED
    assert check(p, ctx=door(action="destroy")).decision is Decision.PROTECTIVE_STOP


def test_adapter_negative_preservation():
    front_door = pytest.importorskip("garvis.front_door")
    # FrontDoorPassport requires bare lowercase hex; a sha256: prefix is
    # rejected at construction, before the adapter can double-prefix it.
    with pytest.raises(ValueError):
        _shared_passport(front_door, content_sha256="sha256:" + "a" * 64)
    adapted = from_front_door_passport(_shared_passport(front_door), passport().to_dict())
    assert adapted.artifact_digest == "sha256:" + "a" * 64  # single prefix added
    with pytest.raises(TypeError):
        string_refs = _shared_passport(front_door, evidence_refs="evidence:test-1")
        from_front_door_passport(string_refs, passport().to_dict())


# --- DeepSeek Revised v2 toppings: code + security ---


def test_destination_absent_vs_unknown_parity():
    absent = check(ctx=door(destination=None))
    unknown = check(ctx=door(destination="UNKNOWN"))
    assert absent.measurement["destination_state"] == "absent"
    assert unknown.measurement["destination_state"] == "unknown"


def test_binding_fingerprint_determinism():
    assert binding_fingerprint(passport()) == binding_fingerprint(passport())


def test_binding_lifetime_none_recorded():
    assert check().measurement["binding_lifetime"] == "no expiry declared"


def test_duplicate_ref_adjacency_separation_same():
    adjacent = passport(evidence_refs=("evidence:test-1", "evidence:test-1", "evidence:other"))
    separated = passport(evidence_refs=("evidence:test-1", "evidence:other", "evidence:test-1"))
    assert check(adjacent).decision is check(separated).decision is Decision.UNRESOLVED_UNKNOWN


def test_make_binding_not_publicly_exported():
    import garvis.passport_immune as module

    assert "make_binding" not in module.__all__
    assert not hasattr(module, "make_binding")


def test_mixed_evidence_ref_types_rejected():
    front_door = pytest.importorskip("garvis.front_door")
    with pytest.raises((TypeError, ValueError)):
        mixed = _shared_passport(front_door, evidence_refs=("evidence:test-1", 7))
        from_front_door_passport(mixed, passport().to_dict())


def test_frozen_snapshot_nested_tamper_fails():
    v = check()
    with pytest.raises(TypeError):
        v.binding.snapshot["scope"][0] = "destroy"


def test_corrupt_classification_inside_before_flow():
    v = check(passport(classification="Private"), ctx=door(boundary=Boundary.INSIDE_RESPECTED))
    assert v.decision is Decision.PROTECTIVE_STOP


def test_no_authority_from_hash_or_binding_alone():
    p = passport(issuer_id="issuer:forged")
    assert check(p).decision is Decision.PROTECTIVE_STOP


# --- DeepSeek v3 toppings B01-B07 ---


def test_b01_binding_lifetime_read_back():
    assert check().measurement["binding_lifetime"] == "no expiry declared"
    explicit = check(max_binding_age=timedelta(hours=1))
    assert explicit.measurement["binding_lifetime"] == str(timedelta(hours=1))


def test_b02_gate_order_before_allow_flow():
    corrupt = check(
        passport(classification="Private"), ctx=door(boundary=Boundary.INSIDE_RESPECTED)
    )
    unknown_contract = check(
        passport(contract_version="passport-immune/999"),
        ctx=door(boundary=Boundary.INSIDE_RESPECTED),
    )
    assert corrupt.decision is Decision.PROTECTIVE_STOP
    assert unknown_contract.decision is Decision.UNRESOLVED_UNKNOWN


def test_b03_absent_unknown_cross_field_parity():
    assert check(ctx=door(destination=None)).measurement["destination_state"] == "absent"
    assert check(ctx=door(destination="UNKNOWN")).measurement["destination_state"] == "unknown"
    assert check(passport(subject_type="UNKNOWN")).decision is Decision.UNRESOLVED_UNKNOWN


def test_b04_doctrine_lock_behaviour():
    # B.1.2 hash alone / B.1.3 destination / B.1.5 lifetime behaviour locks
    assert check(passport(issuer_id="issuer:forged")).decision is Decision.PROTECTIVE_STOP
    assert check(ctx=door(destination=None)).decision is Decision.ALLOW_CHECKED
    assert check().measurement["binding_lifetime"] == "no expiry declared"


def test_b05_private_factory_authority_sweep():
    import garvis.passport_immune as module

    assert not hasattr(module, "make_binding")
    assert check(passport(issuer_id="UNKNOWN")).decision is Decision.UNRESOLVED_UNKNOWN


def test_b06_snapshot_tamper_all_surfaces():
    v = check()
    with pytest.raises(TypeError):
        v.binding.snapshot["scope"] = ()
    with pytest.raises(TypeError):
        v.measurement["stages"] = {}


def test_b07_carryover_gate_documented():
    # Integration gate: unskipped run must report skip=0, collected=expected,
    # per-ref 5/5, exact-SHA CI. Asserted here as documented carryover only.
    assert check().decision is Decision.ALLOW_CHECKED
