"""Seven-stage episode filing beside the heartbeat witness ledger."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from garvis.article_xix_math import ALPHA, BETA, Measurement
from garvis.episodes import STAGES, EpisodeFiler, EpisodeOrderError
from garvis.heartbeat_kernel import (
    HeartbeatKernel,
    PredictionWitnessLedger,
    SideEffectQueue,
)
from garvis.heartbeat_service import AutomaticHeartbeatService
from garvis.self_authority import GarvisSelfAuthority, InternalAction


def _measurement(value: float) -> Measurement:
    return Measurement(value, "axis", "dimensionless", "unit test", "fixture")


def _inputs() -> dict[str, Measurement]:
    return {
        "observer": _measurement(2),
        "actor": _measurement(3),
        "bridge": _measurement(5),
    }


def _file_prefix(filer: EpisodeFiler, cycle_id: str, *, predict_body: dict[str, object]) -> str:
    filer.append_raw_pre(
        cycle_id,
        body={"seen": True},
        producing_component="test",
        source="unit",
        source_time=None,
        units="unavailable",
    )
    predict = filer.append_predict(
        cycle_id,
        body=predict_body,
        producing_component="test",
        source="unit",
        source_time="2026-12-07T00:00:00+00:00",
        units="dimensionless",
    )
    return str(predict["sha256"])


def test_predict_is_frozen_before_act_and_corrections_append(tmp_path: Path) -> None:
    filer = EpisodeFiler(tmp_path / "episodes")
    with pytest.raises(EpisodeOrderError, match="PREDICT must be frozen"):
        filer.append_act(
            "cycle-1",
            body={"receipt": "early"},
            producing_component="test",
            source="unit",
            source_time="unavailable",
            units="unavailable",
        )

    digest = _file_prefix(filer, "cycle-1", predict_body={"target": 1, "phase": 0.2})
    with pytest.raises(EpisodeOrderError, match="next stage is RAW_PRE"):
        filer.append_predict(
            "cycle-1b",
            body={"phase": 0.2, "target": 1},
            producing_component="test",
            source="unit",
            source_time="fixture",
            units="dimensionless",
        )
    _file_prefix(filer, "cycle-1c", predict_body={"phase": 0.2, "target": 1})
    reordered = filer.frozen_predict("cycle-1c")
    assert reordered is not None
    assert reordered["sha256"] == digest

    predict_path = tmp_path / "episodes" / "cycle-1" / "PREDICT.jsonl"
    original = predict_path.read_bytes()
    act = filer.append_act(
        "cycle-1",
        body={"receipt": "act-1", "authority": "Adrien D. Thomas"},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="unavailable",
    )
    references = act["references"]
    assert isinstance(references, list)
    assert f"predict_sha256:{digest}" in references
    with pytest.raises(EpisodeOrderError, match="next stage is RAW_POST"):
        filer.append_predict(
            "cycle-1",
            body={"target": 99},
            producing_component="test",
            source="unit",
            source_time="unavailable",
            units="dimensionless",
        )
    predict = filer.frozen_predict("cycle-1")
    assert predict is not None
    assert predict["sha256"] == digest
    correction = filer.append_correction(
        "cycle-1",
        "PREDICT",
        corrects=str(predict["record_id"]),
        body={"target": 1, "phase": 0.2, "note": "annotation only"},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="dimensionless",
    )
    assert correction["corrects"] == predict["record_id"]
    assert predict_path.read_bytes().startswith(original)
    frozen = filer.frozen_predict("cycle-1")
    assert frozen is not None
    assert frozen["sha256"] == digest
    assert len(predict_path.read_text(encoding="utf-8").splitlines()) == 2

    view = EpisodeFiler(tmp_path / "episodes").restart_view()
    assert view.last_checkpoint is not None
    assert view.last_checkpoint.stage == "PREDICT"
    assert view.outstanding_act is not None
    assert view.outstanding_act.receipt == "act-1"
    assert view.outstanding_act.cycle_id == "cycle-1"


def test_learn_reuses_article_xix_and_restart_clears_a_closed_act(tmp_path: Path) -> None:
    filer = EpisodeFiler(tmp_path / "episodes")
    _file_prefix(filer, "cycle-2", predict_body={"coherence": 4})
    filer.append_act(
        "cycle-2",
        body={"receipt": "act-2", "authority": "Adrien D. Thomas"},
        producing_component="test",
        source="unit",
        source_time=None,
        units="unavailable",
    )
    assert filer.committed_records("cycle-2")[0]["source_time"] == "unavailable"
    filer.append_raw_post(
        "cycle-2",
        body={"observed": 4},
        producing_component="test",
        source="sensor",
        source_time="2026-12-07T00:00:01+00:00",
        units="count",
        raw=b"observed=4",
    )
    posted = next(
        record for record in filer.committed_records("cycle-2") if record["stage"] == "RAW_POST"
    )
    assert posted["sha256_basis"] == "raw_bytes"
    filer.append_diff(
        "cycle-2",
        body={"delta": 0},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="count",
    )
    filer.append_verify(
        "cycle-2",
        outcome="FAILED",
        body={"criterion": "frozen"},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="unavailable",
    )
    held = filer.append_learn(
        "cycle-2",
        previous=2,
        coherence=4,
        claim="must not be accepted",
        memory_ref="memory:cycle-2",
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="dimensionless",
    )
    assert held["status"] == "held"
    body = held["body"]
    assert isinstance(body, dict)
    transition = body["state_transition"]
    assert isinstance(transition, dict)
    assert transition["updated"] is False
    assert transition["next_state"] == 2
    assert transition["candidate"] == pytest.approx(2**BETA * 4**ALPHA)
    assert "reason" in body

    replacement = filer.append_correction(
        "cycle-2",
        "VERIFY",
        corrects=str(
            next(
                record["record_id"]
                for record in filer.committed_records("cycle-2")
                if record["stage"] == "VERIFY" and not record.get("corrects")
            )
        ),
        body={"criterion": "frozen", "note": "original failure stands"},
        status="FAILED",
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="unavailable",
    )
    assert replacement["status"] == "FAILED"
    stages = [record["stage"] for record in filer.replay("cycle-2") if not record.get("corrects")]
    assert stages == list(STAGES)
    manifest = (tmp_path / "episodes" / "cycle-2" / "manifest.jsonl").read_text(encoding="utf-8")
    assert manifest.count("\n") >= len(STAGES)

    closed = EpisodeFiler(tmp_path / "episodes").restart_view()
    assert closed.outstanding_act is None
    assert closed.last_checkpoint is not None
    assert closed.last_checkpoint.stage == "VERIFY"


def test_verified_learn_accepts_only_through_rsi_transition(tmp_path: Path) -> None:
    filer = EpisodeFiler(tmp_path / "episodes")
    _file_prefix(filer, "cycle-3", predict_body={"coherence": 4})
    filer.append_act(
        "cycle-3",
        body={"receipt": "act-3"},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="unavailable",
    )
    filer.append_raw_post(
        "cycle-3",
        body={"observed": 4},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="count",
    )
    filer.append_diff(
        "cycle-3",
        body={"delta": 0},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="count",
    )
    filer.append_verify(
        "cycle-3",
        outcome="VERIFIED",
        body={"criterion": "model"},
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="unavailable",
    )
    undefined = filer.append_learn(
        "cycle-3",
        previous=2,
        coherence=0,
        claim="zero is not a coherence",
        memory_ref="memory:cycle-3",
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="dimensionless",
        corrects=None,
    )
    # The original LEARN is the undefined hold. A later correction can accept.
    assert undefined["status"] == "held"
    held_body = undefined["body"]
    assert isinstance(held_body, dict)
    assert held_body["candidate"] is None
    accepted = filer.append_learn(
        "cycle-3",
        previous=2,
        coherence=4,
        claim="model transition accepted",
        memory_ref="memory:cycle-3",
        producing_component="test",
        source="unit",
        source_time="unavailable",
        units="dimensionless",
        corrects=str(undefined["record_id"]),
    )
    assert accepted["status"] == "accepted"
    accepted_body = accepted["body"]
    assert isinstance(accepted_body, dict)
    assert accepted_body["claim"] == "model transition accepted"
    assert accepted_body["memory_ref"] == "memory:cycle-3"
    moved = accepted_body["state_transition"]
    assert isinstance(moved, dict)
    assert moved["updated"] is True
    assert moved["next_state"] == pytest.approx(2**BETA * 4**ALPHA)


def test_identical_axes_with_opposite_phase_stay_distinct(tmp_path: Path) -> None:
    filer = EpisodeFiler(tmp_path / "episodes")
    shared = {"raw_o": 2, "raw_a": 2, "raw_b": 2, "positive_domain_c": 4.0}
    for cycle_id, phase in (("phase-pos", 0.3), ("phase-neg", -0.3)):
        filer.append_raw_pre(
            cycle_id,
            body={**shared, "phase": phase},
            producing_component="test",
            source="sensor",
            source_time="fixture",
            units="dimensionless",
        )
    positive = filer.replay("phase-pos")[0]["body"]
    negative = filer.replay("phase-neg")[0]["body"]
    assert isinstance(positive, dict)
    assert isinstance(negative, dict)
    assert positive["raw_o"] == negative["raw_o"]
    assert positive["raw_a"] == negative["raw_a"]
    assert positive["raw_b"] == negative["raw_b"]
    assert positive["positive_domain_c"] == negative["positive_domain_c"]
    assert positive["phase"] != negative["phase"]


def test_protected_act_receipt_survives_restart(tmp_path: Path) -> None:
    filer = EpisodeFiler(tmp_path / "episodes")
    kernel = HeartbeatKernel(
        PredictionWitnessLedger(tmp_path / "witness.sqlite3"),
        SideEffectQueue(tmp_path / "effects.sqlite3"),
        episode_filer=filer,
    )

    def _forbid(_proposal: Mapping[str, Any]) -> dict[str, Any]:
        raise AssertionError("protected action must not run")

    state = kernel.run_cycle(
        observe=lambda: {"observed_at": "t0"},
        predict=lambda _pre: {"value": 1},
        propose=lambda _pre, _pred: {"kind": "external"},
        plan=lambda _pre, _pred, _proposal: {"steps": []},
        is_protected=lambda _proposal: True,
        execute_internal=_forbid,
        verify=lambda _pre, _post, _pred: {},
        diff=lambda _pre, _post: {},
        learn=lambda _state: None,
        provenance={"creator": "Adrien D. Thomas"},
    )
    view = EpisodeFiler(tmp_path / "episodes").restart_view()
    assert view.outstanding_act is not None
    assert view.outstanding_act.cycle_id == state.cycle_id
    assert view.outstanding_act.authority == "Adrien D. Thomas"
    assert view.last_checkpoint is not None
    assert view.last_checkpoint.stage == "ACT"
    records = filer.replay(state.cycle_id)
    assert [record["stage"] for record in records] == ["RAW_PRE", "PREDICT", "ACT"]
    assert records[1]["sha256"]
    cited = records[2]["references"]
    assert isinstance(cited, list)
    assert f"predict_sha256:{records[1]['sha256']}" in cited


def test_heartbeat_episode_keeps_phase_and_article_xix_hold(tmp_path: Path) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2.0)
    try:
        service.run_once(_inputs(), phase=0.4, measurements_verified=True)
        service.run_once(_inputs(), phase=-0.4, measurements_verified=True)
        assert service.rsi == 2
    finally:
        service.close()

    filer = EpisodeFiler(tmp_path / "episodes")
    view = filer.restart_view()
    assert view.last_checkpoint is not None
    assert view.last_checkpoint.stage == "LEARN"
    assert view.outstanding_act is None
    phases = []
    coherences = []
    for cycle in sorted(path.name for path in (tmp_path / "episodes").iterdir() if path.is_dir()):
        records = filer.replay(cycle)
        assert [record["stage"] for record in records] == list(STAGES)
        raw = records[0]["body"]
        learned = records[-1]
        assert isinstance(raw, dict)
        observed = raw["raw_observations"]
        assert isinstance(observed, dict)
        phases.append(observed["phase"])
        coherences.append(observed["positive_domain_c"])
        assert learned["status"] == "held"
        learned_body = learned["body"]
        assert isinstance(learned_body, dict)
        assert str(learned_body["memory_ref"]).startswith("heartbeat_state.json#")
    assert phases == [0.4, -0.4] or phases == [-0.4, 0.4]
    assert coherences[0] == pytest.approx(coherences[1])
    assert coherences[0] is not None
    saved = json.loads((tmp_path / "heartbeat_state.json").read_text(encoding="utf-8"))
    assert saved["episode_last_stage"] == "LEARN"
    assert saved["episode_outstanding_act"] is None
    assert (tmp_path / "heartbeat_predictions.sqlite3").exists()


def test_failed_execute_closes_with_held_learn(tmp_path: Path) -> None:
    # Reject ACT at its own authority boundary, without changing the
    # phase-closure function that is also needed for durable recovery.
    permitted = tuple(
        action.value for action in InternalAction
        if action is not InternalAction.CONSOLIDATE
    )
    service = AutomaticHeartbeatService(
        tmp_path, initial_rsi=2.0,
        self_authority=GarvisSelfAuthority(allowed_actions=permitted),
    )
    try:
        state = service.run_once()
    finally:
        service.close()
    assert state.status.value == "failed"
    records = EpisodeFiler(tmp_path / "episodes").replay(state.cycle_id)
    assert [record["stage"] for record in records] == list(STAGES)
    verify = next(record for record in records if record["stage"] == "VERIFY")
    assert verify["status"] == "FAILED"
    assert records[-1]["status"] == "held"
    view = EpisodeFiler(tmp_path / "episodes").restart_view()
    assert view.outstanding_act is None
    assert service.rsi == 2


def test_heartbeat_model_replay_keeps_committed_rsi_on_the_shadow_lane(tmp_path: Path) -> None:
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2.0)
    expected = 2**BETA * (2 * 3**ALPHA * 5**BETA) ** ALPHA
    try:
        state = service.run_once(_inputs(), mathematical_model_only=True)
        assert service.rsi == 2
        assert service.shadow_rsi == pytest.approx(expected)
    finally:
        service.close()
    records = EpisodeFiler(tmp_path / "episodes").replay(state.cycle_id)
    learned = records[-1]
    assert learned["status"] == "held"
    body = learned["body"]
    assert isinstance(body, dict)
    transition = body["state_transition"]
    assert isinstance(transition, dict)
    assert transition["updated"] is False
    assert transition["verification"] == "AMBIGUOUS"
    assert transition["next_state"] == 2
    verify = next(record for record in records if record["stage"] == "VERIFY")
    verify_body = verify["body"]
    assert isinstance(verify_body, dict)
    classification = verify_body["rsi_verification"]
    assert isinstance(classification, dict)
    assert classification["kind"] == "MODEL_ONLY"
    post = next(record["body"] for record in records if record["stage"] == "RAW_POST")
    assert isinstance(post, dict)
    baseline = post["phi_baseline"]
    assert isinstance(baseline, dict)
    frozen = baseline["frozen_measurements"]
    assert isinstance(frozen, dict)
    assert frozen["observer"]["value"] == 2
    assert frozen["actor"]["value"] == 3
    assert frozen["bridge"]["value"] == 5
    assert baseline["coherence_candidate"] == pytest.approx(
        2 * 3**ALPHA * 5**BETA
    )
    assert baseline["empirical_verified"] is False
