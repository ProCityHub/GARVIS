from typing import Any

from validator import resolve_status, validate, validate_receipt

E = {"source": "pr272", "head": "h", "date": "2026-12-28", "provenance": "job-a"}
BASE = {
    "namespace": "job-a/interface@v1",
    "issuer_id": "job-a",
    "subject_id": "interface",
    "head": "h",
    "base": "b",
    "scope": "interface",
    "sequence": 1,
    "status": "attested",
    "evidence_refs": [E],
    "issued_at": "2026-12-28",
    "expires_at": "2027-01-28",
}
KW = {
    "head": "h",
    "base": "b",
    "prior": "open",
    "prior_sequence": 0,
    "now": "2026-12-28",
    "trusted_issuers": {"job-a"},
    "signature_verifier": lambda r: True,
}


def test_valid():
    assert validate(BASE, **KW) == ("pass", [])


def test_authority_crypto_unknown():
    r = validate(BASE, head="h", base="b", prior="open", prior_sequence=0, now="2026-12-28")
    assert r[0] == "unknown" and "authority-unknown" in r[1] and "crypto-unknown" in r[1]


def test_invalid_namespace_type():
    assert "namespace" in validate({**BASE, "namespace": "JobA/interface@v1"}, **KW)[1]
    assert "type:namespace" in validate({**BASE, "namespace": 1}, **KW)[1]


def test_stale_and_missing_expected():
    assert "stale-head" in validate(BASE, **{**KW, "head": "x"})[1]
    assert "stale-base" in validate(BASE, **{**KW, "base": "x"})[1]
    assert "missing-expected-head" in validate(BASE, base="b")[1]


def test_sequence_bool_negative():
    assert "sequence" in validate({**BASE, "sequence": True}, **KW)[1]
    assert "sequence" in validate({**BASE, "sequence": -1}, **KW)[1]


def test_expiry_transition():
    assert "expired" in validate({**BASE, "expires_at": "2026-12-28"}, **KW)[1]
    assert "transition" in validate(BASE, **{**KW, "prior": "revoked"})[1]


def test_empty_duplicate_conflict():
    assert "empty-evidence" in validate({**BASE, "evidence_refs": []}, **KW)[1]
    assert "duplicate-evidence" in validate({**BASE, "evidence_refs": [E, E]}, **KW)[1]
    assert (
        "conflicting-evidence"
        in validate({**BASE, "evidence_refs": [E, {**E, "provenance": "other"}]}, **KW)[1]
    )


def test_resolve_tie_conflict():
    assert (
        resolve_status(
            [
                {"issuer_id": "a", "sequence": 2, "status": "revoked"},
                {"issuer_id": "a", "sequence": 2, "status": "attested"},
            ]
        )[0]
        == "unknown"
    )
    assert (
        resolve_status(
            [
                {"issuer_id": "a", "sequence": 2, "status": "revoked"},
                {"issuer_id": "b", "sequence": 3, "status": "attested"},
            ]
        )[0]
        == "unknown"
    )


def test_receipt():
    r: dict[str, Any] = {
        "directive": "d",
        "status": "open",
        "result": "r",
        "evidence": [E],
        "deviation": "none",
        "open_items": [],
        "next_action": "n",
        "date": "2026-12-28",
        "rejected": [],
        "deferred": [],
        "expected": {"head": "h", "base": "b", "status": "open"},
        "observed": {"head": "h", "base": "b", "status": "open"},
    }
    assert validate_receipt(r) == ("pass", [])
    assert validate_receipt({k: v for k, v in r.items() if k != "date"})[0] == "unknown"
    assert "empty-evidence" in validate_receipt({**r, "evidence": []})[1]
    assert "evidence-item" in validate_receipt({**r, "evidence": ["pr272"]})[1]
    assert (
        "expected-observed-mismatch"
        in validate_receipt({**r, "observed": {**r["observed"], "head": "x"}})[1]
    )
    assert (
        "complete-with-open-items"
        in validate_receipt({**r, "status": "complete", "open_items": ["x"]})[1]
    )


def test_malformed_monotonic_verifier():
    assert resolve_status([{"issuer_id": "a", "sequence": "2", "status": []}])[0] == "unknown"
    assert validate({**BASE, "status": []}, **KW)[0] == "unknown"
    assert "sequence-monotonic" in validate(BASE, **{**KW, "prior_sequence": 1})[1]


def test_fresh_p00_gaps():
    assert (
        "no-evidence"
        in validate({**BASE, "evidence_refs": [], "no_evidence_reason": "none"}, **KW)[1]
    )
    assert (
        "unexpected-no-evidence-reason" in validate({**BASE, "no_evidence_reason": "none"}, **KW)[1]
    )
    assert (
        "evidence-head-mismatch"
        in validate({**BASE, "evidence_refs": [{**E, "head": "x"}]}, **KW)[1]
    )
    assert (
        "evidence-date-after-issued"
        in validate({**BASE, "evidence_refs": [{**E, "date": "2026-12-29"}]}, **KW)[1]
    )
    assert "invalid-validity-window" in validate({**BASE, "expires_at": "2026-12-28"}, **KW)[1]
    assert "sequence-gap" in validate({**BASE, "sequence": 3}, **KW)[1]
    assert "authority-unknown" in validate(BASE, **{**KW, "trusted_issuers": "job-a-evil"})[1]
    assert "issued_at" in validate({**BASE, "issued_at": "2026-12-28 00:00:00"}, **KW)[1]
    assert "prior-evidence-required" in validate(BASE, **{**KW, "prior": "unknown"})[1]
    assert (
        "new-evidence-required"
        in validate(BASE, **{**KW, "prior": "unknown", "prior_evidence_refs": [E]})[1]
    )


def test_resolve_chain():
    chain = [
        {"issuer_id": "a", "sequence": 0, "status": "open", "head": "h"},
        {"issuer_id": "a", "sequence": 1, "status": "attested", "head": "h"},
    ]
    assert resolve_status(chain) == ("attested", [])
    assert resolve_status(chain[:1] + [{**chain[1], "sequence": 2}])[0] == "unknown"
    assert resolve_status(chain[:1] + [{**chain[1], "head": "x"}])[0] == "unknown"
    assert resolve_status([chain[0], chain[0], chain[1]]) == ("attested", [])
    assert (
        resolve_status(
            [
                chain[0],
                {**chain[1], "status": "revoked"},
                {"issuer_id": "a", "sequence": 2, "status": "attested", "head": "h"},
            ]
        )[0]
        == "unknown"
    )
