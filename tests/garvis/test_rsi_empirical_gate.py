"""Committed RSI moves only after a measured RAW_POST matches a frozen PREDICT."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from garvis.article_xix_math import Measurement, lattice_c, rsi_transition
from garvis.episodes.filer import EpisodeFiler, EpisodeOrderError
from garvis.episodes.rsi_verification import RSIVerification, committed_advance_allowed
from garvis.heartbeat_service import AutomaticHeartbeatService


def _measurement(value: float) -> Measurement:
    return Measurement(value, "axis", "dimensionless", "unit test", "fixture")


def _inputs() -> dict[str, Measurement]:
    return {
        "observer": _measurement(2),
        "actor": _measurement(3),
        "bridge": _measurement(5),
    }


def _post() -> dict[str, float]:
    return {"observer": 2, "actor": 3, "bridge": 5}


def _coherence() -> float:
    return lattice_c(2, 3, 5)


def test_model_only_pass_updates_shadow_and_leaves_committed_rsi(tmp_path: Path) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    coherence = _coherence()
    first = rsi_transition(2, coherence, "VERIFIED")
    second = rsi_transition(first.next_state, coherence, "VERIFIED")
    try:
        service.run_once(_inputs(), mathematical_model_only=True)
        assert service.rsi == 2
        assert service.shadow_rsi == first.next_state
        service.run_once(_inputs(), mathematical_model_only=True)
        assert service.rsi == 2
        assert service.shadow_rsi == second.next_state
        reported = service.health()
        assert reported["article_xix_shadow_rsi"] == service.shadow_rsi
        assert reported["article_xix_shadow_feeds_committed"] is False
        assert reported["article_xix_shadow_feeds_checkpoint"] is False
    finally:
        service.close()

    saved = json.loads((tmp_path / "heartbeat_state.json").read_text(encoding="utf-8"))
    assert saved["article_xix_rsi"] == 2
    assert "article_xix_shadow_rsi" not in saved
    assert "shadow_rsi" not in saved
    saved["article_xix_shadow_rsi"] = 99
    (tmp_path / "heartbeat_state.json").write_text(
        json.dumps(saved),
        encoding="utf-8",
    )
    restored = AutomaticHeartbeatService(tmp_path)
    try:
        assert restored.rsi == 2
        assert restored.shadow_rsi == second.next_state
        assert restored.shadow_rsi != 99
    finally:
        restored.close()


def test_empirical_verified_episode_moves_committed_rsi_exactly(tmp_path: Path) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    coherence = _coherence()
    transition = rsi_transition(2, coherence, "VERIFIED")
    try:
        service.run_once(_inputs(), mathematical_model_only=True)
        shadow = service.shadow_rsi
        assert service.rsi == 2
        assert isinstance(shadow, float)
        assert shadow == rsi_transition(2, coherence, "VERIFIED").next_state
        state = service.run_once(_inputs(), post_raw=_post())
        assert service.rsi == transition.next_state
        stepped_from_shadow = rsi_transition(shadow, coherence, "VERIFIED")
        assert service.rsi != stepped_from_shadow.next_state
        record = service.rsi_record
        assert isinstance(record, dict)
        assert record["next_state"] == transition.next_state
        assert record["previous"] == 2
        assert record["verification"] == "VERIFIED"
        assert record["updated"] is True
        assert service.shadow_rsi == shadow
        replayed = service.submit_episode_report(state.cycle_id)
        assert replayed["accepted"] is False
        assert replayed["reason"] == "replayed"
        assert service.rsi == transition.next_state
        records = service.episodes.replay(state.cycle_id)
        predict = next(
            record
            for record in records
            if record["stage"] == "PREDICT" and not record.get("corrects")
        )
        stale = service.submit_episode_report(
            state.cycle_id,
            episode_nonce=str(predict["episode_nonce"]),
            predict_sha256=str(predict["sha256"]),
            report_chain=str(predict["chain_sha256"]),
        )
        assert stale["accepted"] is False
        assert stale["reason"] == "stale"
        assert service.rsi == transition.next_state
        learned = records[-1]
        assert learned["status"] == "accepted"
        learned_body = learned["body"]
        assert isinstance(learned_body, dict)
        moved = learned_body["state_transition"]
        assert isinstance(moved, dict)
        assert moved["next_state"] == transition.next_state
        verify = next(record for record in records if record["stage"] == "VERIFY")
        verify_body = verify["body"]
        assert isinstance(verify_body, dict)
        classification = verify_body["rsi_verification"]
        assert isinstance(classification, dict)
        assert classification["kind"] == "EMPIRICAL"
        assert classification["outcome"] == "VERIFIED"
        assert classification["predict_frozen_before_act"] is True
        assert classification["caller_flag_ignored"] is True
        nonce = records[0]["episode_nonce"]
        assert nonce
        assert all(record["episode_nonce"] == nonce for record in records)
        assert records[0]["prev_sha256"] == ""
        assert records[1]["prev_sha256"] == records[0]["sha256"]
        act = next(record for record in records if record["stage"] == "ACT")
        cited = act["references"]
        assert isinstance(cited, list)
        assert f"predict_sha256:{predict['sha256']}" in cited
        before = service.rsi
        predict_path = tmp_path / "episodes" / state.cycle_id / "PREDICT.jsonl"
        tampered = re.sub(
            r'"prev_sha256":"[^"]*"',
            '"prev_sha256":"' + ("0" * 64) + '"',
            predict_path.read_text(encoding="utf-8"),
            count=1,
        )
        predict_path.write_text(tampered, encoding="utf-8")
        broken = service.submit_episode_report(state.cycle_id)
        assert broken["accepted"] is False
        assert broken["reason"] == "chain_broken"
        assert service.rsi == before
    finally:
        service.close()

    filer = EpisodeFiler(tmp_path / "episodes")
    with pytest.raises(EpisodeOrderError, match="hash chain"):
        filer.validate_chain(state.cycle_id)


def test_replayed_report_does_not_advance_a_fresh_service(tmp_path: Path) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    transition = rsi_transition(2, _coherence(), "VERIFIED")
    try:
        state = service.run_once(_inputs(), post_raw=_post())
        assert service.rsi == transition.next_state
        cycle_id = state.cycle_id
    finally:
        service.close()
    restored = AutomaticHeartbeatService(tmp_path)
    try:
        again = restored.submit_episode_report(cycle_id)
        assert again["accepted"] is False
        assert again["reason"] == "replayed"
        assert restored.rsi == transition.next_state
    finally:
        restored.close()


@pytest.mark.parametrize(
    "post_raw",
    [
        {"observer": 0, "actor": 3, "bridge": 5},
        {"observer": 2, "actor": 3},
        {"observer": 2, "actor": -4, "bridge": 5},
        {"observer": 2, "actor": 3, "bridge": math.nan},
        {"observer": float("inf"), "actor": 3, "bridge": 5},
    ],
)
def test_undefined_c_does_not_move_rsi(
    tmp_path: Path,
    post_raw: dict[str, float],
) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    try:
        state = service.run_once(_inputs(), post_raw=post_raw, measurements_verified=True)
        assert service.rsi == 2
        assert service.shadow_rsi is None
        assert state.verification["article_xix_caller_claimed_verified"] is True
        assert state.verification["article_xix_measurements_verified"] is False
    finally:
        service.close()
    records = EpisodeFiler(tmp_path / "episodes").replay(state.cycle_id)
    verify = next(record for record in records if record["stage"] == "VERIFY")
    body = verify["body"]
    assert isinstance(body, dict)
    classification = body["rsi_verification"]
    assert isinstance(classification, dict)
    assert classification["kind"] == "EMPIRICAL"
    assert classification["reason"] == "undefined_c"
    assert classification["caller_claimed_verified"] is True
    assert records[-1]["status"] == "held"
    saved = json.loads((tmp_path / "heartbeat_state.json").read_text(encoding="utf-8"))
    assert saved["article_xix_rsi"] == 2


def test_caller_verified_flag_never_authorizes_committed_rsi() -> None:
    empirical = RSIVerification(
        kind="EMPIRICAL",
        outcome="VERIFIED",
        predict_sha256="predict",
        predict_frozen_before_act=True,
        episode_nonce="epn",
        chain_intact=True,
        coherence=1.5,
        reason="measured_raw_post_matches_frozen_predict",
        caller_claimed_verified=False,
    )
    assert committed_advance_allowed(empirical) is True
    flagged = RSIVerification(
        kind=empirical.kind,
        outcome=empirical.outcome,
        predict_sha256=empirical.predict_sha256,
        predict_frozen_before_act=empirical.predict_frozen_before_act,
        episode_nonce=empirical.episode_nonce,
        chain_intact=empirical.chain_intact,
        coherence=empirical.coherence,
        reason=empirical.reason,
        caller_claimed_verified=True,
    )
    assert committed_advance_allowed(flagged) is True
    model_only = RSIVerification(
        kind="MODEL_ONLY",
        outcome="AMBIGUOUS",
        predict_sha256="predict",
        predict_frozen_before_act=True,
        episode_nonce="epn",
        chain_intact=True,
        coherence=None,
        reason="model_only",
        caller_claimed_verified=True,
    )
    assert committed_advance_allowed(model_only) is False


def test_model_only_post_measurement_still_cannot_move_committed_rsi(tmp_path: Path) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    transition = rsi_transition(2, _coherence(), "VERIFIED")
    try:
        state = service.run_once(
            _inputs(),
            mathematical_model_only=True,
            post_raw=_post(),
            measurements_verified=True,
        )
        assert service.rsi == 2
        assert service.shadow_rsi == transition.next_state
        assert state.verification["article_xix_measurements_verified"] is False
    finally:
        service.close()
    records = EpisodeFiler(tmp_path / "episodes").replay(state.cycle_id)
    verify = next(record for record in records if record["stage"] == "VERIFY")
    body = verify["body"]
    assert isinstance(body, dict)
    classification = body["rsi_verification"]
    assert isinstance(classification, dict)
    assert classification["kind"] == "MODEL_ONLY"
    assert records[-1]["status"] == "held"
