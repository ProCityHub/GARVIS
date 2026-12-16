"""Focused GARVIS conversation-basis regression tests.

New code is evaluated separately from historical verified research records.
"""

from __future__ import annotations

from math import isclose

from garvis.article_xix_math import ALPHA, BETA, lattice_c, rsi_transition
from garvis.conversation_basis import render_conversation_basis
from garvis.local_language_runtime import classify_request, render_local_prompt


def test_canonical_equations_and_distinctions() -> None:
    assert isclose(ALPHA + BETA, 1.0, rel_tol=0.0, abs_tol=1e-15)
    assert 0.6 != ALPHA
    # Explicit fixture, not claimed empirical measurements.
    assert isclose(lattice_c(2.0, 3.0, 3.0), 6.0, rel_tol=1e-12)
    assert 36 * 37 // 2 == 666
    assert sum(p * p for p in (2, 3, 5, 7, 11, 13, 17)) == 666


def test_prompt_preserves_mathematical_policy_and_action_boundaries() -> None:
    rules = render_conversation_basis()
    for fragment in (
        "Adrien D. Thomas",
        "alpha+beta=1 EXACTLY",
        "0.6 is NOT alpha",
        "C=O * A**alpha * B**beta",
        "O=Observer, A=Actor, B=Bridge",
        "R_(t+1)=R_t**beta * C_t**alpha",
        "If not VERIFIED, R_(t+1)=R_t",
        "PASS",
        "FAILED",
        "UNDEFINED",
        "UNVERIFIED",
        "THAT mathematical claim",
        "approval",
        "NOT_SUPPORTED",
        "RAW_PRE -> PREDICT -> ACT -> RAW_POST -> DIFF -> VERIFY -> LEARN",
    ):
        assert fragment in rules
    assert "Qwen" in rules


def test_local_model_prompt_receives_new_basis() -> None:
    envelope = classify_request("Explain the GARVIS communication status")
    rendered = render_local_prompt(envelope)
    assert rendered.startswith("/no_think ")
    assert "GARVIS CONVERSATION BASIS" in rendered
    assert "User request:" in rendered
    assert rendered.index("GARVIS CONVERSATION BASIS") < rendered.index("User request:")


def test_words_do_not_upgrade_user_claims_to_verified_facts() -> None:
    assert classify_request("Verified calculation").evidence_status == "user_supplied"
    assert classify_request("Measured observation").evidence_status == "user_supplied"
    assert classify_request("There is evidence").evidence_status == "user_supplied"
    assert classify_request("A verified hypothesis").evidence_status == "provisional_claim"


def test_mathematics_never_grants_external_authorization() -> None:
    envelope = classify_request("Please publish the verified calculation")
    assert envelope.permission == "approval_required_before_external_action"
    assert envelope.evidence_status == "user_supplied"


def test_existing_rsi_implementation_accepts_only_verified_update() -> None:
    verified = rsi_transition(2.0, 8.0, "VERIFIED")
    failed = rsi_transition(2.0, 8.0, "FAILED")
    ambiguous = rsi_transition(2.0, 8.0, "AMBIGUOUS")
    assert verified.updated is True
    assert isclose(verified.next_state, 2.0**BETA * 8.0**ALPHA)
    assert failed.updated is False and failed.next_state == 2.0
    assert ambiguous.updated is False and ambiguous.next_state == 2.0
    assert isclose(rsi_transition(3.0, 3.0, "VERIFIED").next_state, 3.0)


def test_single_chat_turn_preserves_guidance_and_escaped_evidence() -> None:
    prompt = render_local_prompt(
        classify_request("Hello"),
        repository_context="line one\r\nline two",
        external_context="first\nsecond",
    )
    assert (prompt + "\n").splitlines() == [prompt]
    assert " ".join(render_conversation_basis().splitlines()) in prompt
    assert r"line one\r\nline two" in prompt
    assert r"first\nsecond" in prompt
    assert prompt.endswith('User request: "Hello"')


def test_prompt_preserves_unicode_evidence_as_json() -> None:
    import json

    evidence = "Cree ᓀᐦᐃᔭᐍᐏᐣ\u0085α\u2028β\u2029φ"
    prompt = render_local_prompt(classify_request("Hello"), repository_context=evidence)
    payload = prompt.split("evidence block verbatim: ", 1)[1]
    assert json.JSONDecoder().raw_decode(payload)[0] == evidence
    assert prompt.splitlines() == [prompt]
