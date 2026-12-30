"""Stage-1 Seed 001 software tests. PASS/FAIL apply to these tests only.

Canonical Lattice Law stays HYPOTHESIS_UNDER_TEST. These tests do not
establish empirical support, general intelligence, or consciousness.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from garvis.article_xix_learning import freeze_math, replay_math
from garvis.article_xix_math import (
    ALPHA,
    BETA,
    PHI,
    Measurement,
    lattice_c,
    lattice_law,
    positive,
    rsi_transition,
)
from garvis.episodes.filer import STAGES, EpisodeFiler
from garvis.episodes.rsi_verification import assess_episode, committed_advance_allowed
from research.seed_001 import seed_001
from research.seed_001.seed_001 import (
    EPS_AMB,
    EPS_VER,
    Seed001,
    SeedState,
    classify_seed_observation,
    explicit_identity_actor_measurement,
    identity_actor,
    initialize_seed,
    predict_next,
    replay_recorded_heartbeat,
    require_positive_oab,
)

_SEED_SOURCE = Path(__file__).resolve().parents[2] / "research" / "seed_001" / "seed_001.py"


def _measurement(value: float, name: str) -> Measurement:
    return Measurement(value, name, "dimensionless", "seed-001-test", "fixture")


def _oab() -> tuple[Measurement, Measurement, Measurement]:
    observer = _measurement(2.0, "observer")
    actor = explicit_identity_actor_measurement(source="seed-001-test", observed_at="fixture")
    bridge = _measurement(3.0, "bridge")
    return observer, actor, bridge


def _runner(tmp_path: Path, *, r0: float = 1.0) -> Seed001:
    ticks = iter(f"2026-12-24T00:00:{index:02d}+00:00" for index in range(64))
    return Seed001(tmp_path / "episodes", r0=r0, clock=lambda: next(ticks))


def _matching_post(
    runner: Seed001,
    observer: Measurement,
    actor: Measurement,
    bridge: Measurement,
    *,
    dt: float = 1.0,
    dtheta: float = 0.0,
) -> tuple[SeedState, tuple[float, float, float]]:
    predicted = predict_next(runner.seed.state, "identity", dt, dtheta)
    return predicted, (observer.value, actor.value, bridge.value)


def test_01_canonical_constants_and_exponent_identity() -> None:
    assert seed_001.PHI is PHI
    assert seed_001.ALPHA is ALPHA
    assert seed_001.BETA is BETA
    assert PHI == (1 + math.sqrt(5)) / 2
    assert ALPHA == 1 / PHI
    assert BETA == 1 / PHI**2
    assert ALPHA + BETA == pytest.approx(1.0)
    source = _SEED_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assigned = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "PHI" not in assigned
    assert "ALPHA" not in assigned
    assert "BETA" not in assigned
    assert "from garvis.article_xix_math import" in source
    assert "lattice_c" in source
    assert "lattice_law" in source
    assert "rsi_transition" in source
    assert "native_propagation" not in source
    assert "propagate(" not in source
    observer, actor, bridge = _oab()
    assert lattice_law(observer, actor, bridge) == lattice_c(2.0, 1.0, 3.0)


def test_02_neutral_seed_initialization() -> None:
    seed = initialize_seed(r0=1.0)
    assert seed.chamber_address == 0
    assert seed.state == SeedState(x=0.0, f=1.0, theta=0.0, E=1.0, t=0.0, n=0)
    assert seed.rsi == 1.0
    assert seed.rsi == positive(1.0)
    with pytest.raises(TypeError):
        initialize_seed()  # type: ignore[call-arg]
    for bad in (0, -1.0, 0.0):
        with pytest.raises(ValueError):
            initialize_seed(r0=bad)
    with pytest.raises(ValueError):
        initialize_seed(r0=float("nan"))
    with pytest.raises(ValueError):
        initialize_seed(r0=float("inf"))
    observer, actor, bridge = _oab()
    assert observer.value > 0 and actor.value > 0 and bridge.value > 0
    assert seed.chamber_address != observer.value


def test_03_positive_oab_input_enforcement() -> None:
    assert require_positive_oab(2.0, 1.0, 3.0) == (2.0, 1.0, 3.0)
    for bad in (0, 0.0, -1, -0.5, math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValueError):
            require_positive_oab(bad, 1.0, 3.0)
        with pytest.raises(ValueError):
            require_positive_oab(2.0, bad, 3.0)
        with pytest.raises(ValueError):
            require_positive_oab(2.0, 1.0, bad)
        with pytest.raises(ValueError):
            Measurement(bad, "axis", "dimensionless", "seed-001-test", "fixture")
    source = _SEED_SOURCE.read_text(encoding="utf-8")
    assert "epsilon" not in source.lower()
    assert "1e-12" not in source


def test_04_identity_transformation() -> None:
    start = SeedState(x=0.0, f=1.0, theta=0.0, E=1.0, t=0.0, n=0)
    moved = identity_actor(start, dt=0.5, dtheta=0.25)
    assert moved.x == start.x
    assert moved.f == start.f
    assert moved.E == start.E
    assert moved.t == pytest.approx(0.5)
    assert moved.n == 1
    assert moved.theta == pytest.approx(0.25)
    predicted = predict_next(start, "identity", 0.5, 0.25)
    assert predicted == moved
    actor = explicit_identity_actor_measurement(source="seed-001-test", observed_at="fixture")
    assert actor.value == 1.0
    assert actor.definition
    assert actor.scale
    assert actor.source
    assert actor.observed_at
    with pytest.raises(ValueError):
        identity_actor(start, dt=0.0)


def test_05_frozen_prediction_integrity(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    observer, actor, bridge = _oab()
    with pytest.raises(Exception, match="PREDICT must be frozen"):
        runner.filer.append_act(
            "early",
            body={"receipt": "too-soon"},
            producing_component="test",
            source="unit",
            source_time="fixture",
            units="dimensionless",
        )
    predicted, observed_oab = _matching_post(runner, observer, actor, bridge)
    result = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=predicted,
        observed_oab=observed_oab,
        cycle_id="freeze-1",
    )
    records = runner.filer.replay("freeze-1")
    stages = [record["stage"] for record in records if not record.get("corrects")]
    assert stages == list(STAGES)
    predict = runner.filer.frozen_predict("freeze-1")
    assert predict is not None
    digest = predict["sha256"]
    predict_index = next(i for i, record in enumerate(records) if record["stage"] == "PREDICT")
    act_index = next(i for i, record in enumerate(records) if record["stage"] == "ACT")
    assert predict_index < act_index
    original_bytes = (tmp_path / "episodes" / "freeze-1" / "PREDICT.jsonl").read_bytes()
    correction = runner.append_predict_correction("freeze-1", note="annotation only")
    assert correction["corrects"] == predict["record_id"]
    frozen = runner.filer.frozen_predict("freeze-1")
    assert frozen is not None
    assert frozen["sha256"] == digest
    assert (tmp_path / "episodes" / "freeze-1" / "PREDICT.jsonl").read_bytes().startswith(
        original_bytes
    )
    witness = freeze_math(
        1.0,
        {"observer": observer, "actor": actor, "bridge": bridge},
    )
    tampered = dict(witness)
    tampered["coherence"] = float(witness["coherence"]) + 1.0
    held = replay_math(1.0, tampered, True, outcome="VERIFIED")
    assert held["updated"] is False
    assert held["next_state"] == 1.0
    assert result.next_rsi != 1.0 or result.outcome != "VERIFIED"


def test_06_successful_heartbeat_verification(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    observer, actor, bridge = _oab()
    coherence = lattice_law(observer, actor, bridge)
    expected = rsi_transition(1.0, coherence, "VERIFIED")
    predicted, observed_oab = _matching_post(runner, observer, actor, bridge)
    result = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=predicted,
        observed_oab=observed_oab,
        cycle_id="ok-1",
    )
    assert result.outcome == "VERIFIED"
    assert result.next_rsi == expected.next_state
    assert result.next_rsi == pytest.approx(1.0**BETA * coherence**ALPHA)
    assert runner.seed.rsi == expected.next_state
    records = runner.filer.replay("ok-1")
    assert [record["stage"] for record in records] == list(STAGES)
    for record in records:
        assert record["episode_nonce"]
        assert record["record_id"]
        assert "prev_sha256" in record
        assert record["chain_sha256"]
        assert "corrects" in record
    learn = records[-1]
    assert learn["stage"] == "LEARN"
    assert learn["status"] == "accepted"
    gate = assess_episode(runner.filer, "ok-1")
    assert committed_advance_allowed(gate) is True
    assert len(runner.echo) == 1
    echo = runner.echo.verified_learn_records()[0]
    assert echo.independent_evidence is False
    assert echo.payload["record_id"] == learn["record_id"]
    body = learn["body"]
    assert isinstance(body, dict)
    transition = body["state_transition"]
    assert isinstance(transition, dict)
    assert transition["next_state"] == expected.next_state


def test_07_failed_prediction_preserves_rsi(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    observer, actor, bridge = _oab()
    predicted = predict_next(runner.seed.state, "identity", 1.0)
    failed_obs: dict[str, object] = dict(predicted.as_dict())
    failed_obs["x"] = float(predicted.x) + 1.0
    result = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=failed_obs,
        observed_oab=(observer.value, actor.value, bridge.value),
        cycle_id="fail-1",
    )
    assert result.outcome == "FAILED"
    assert result.next_rsi == 1.0
    assert runner.seed.rsi == 1.0
    assert runner.seed.state.n == 0
    records = runner.filer.replay("fail-1")
    diff = next(record for record in records if record["stage"] == "DIFF")
    body = diff["body"]
    assert isinstance(body, dict)
    assert body["seed_outcome"] == "FAILED"
    assert records[-1]["status"] == "held"
    assert len(runner.echo) == 0


def test_08_ambiguous_observation_preserves_rsi(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    observer, actor, bridge = _oab()
    predicted = predict_next(runner.seed.state, "identity", 1.0)

    missing: dict[str, object] = dict(predicted.as_dict())
    missing["theta"] = None
    first = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=missing,
        observed_oab=(observer.value, actor.value, bridge.value),
        cycle_id="amb-missing",
    )
    assert first.outcome == "AMBIGUOUS"
    assert first.next_rsi == 1.0
    assert len(runner.echo) == 0

    nonfinite: dict[str, object] = dict(predicted.as_dict())
    nonfinite["E"] = math.nan
    second = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=nonfinite,
        observed_oab=(observer.value, actor.value, bridge.value),
        cycle_id="amb-nan",
    )
    assert second.outcome == "AMBIGUOUS"
    assert second.next_rsi == 1.0

    band: dict[str, object] = dict(predicted.as_dict())
    band["x"] = float(predicted.x) + ((EPS_VER + EPS_AMB) / 2.0)
    seed_outcome, max_diff, _diffs = classify_seed_observation(predicted, band)
    assert seed_outcome == "AMBIGUOUS"
    assert max_diff is not None
    assert EPS_VER < max_diff <= EPS_AMB
    third = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=band,
        observed_oab=(observer.value, actor.value, bridge.value),
        cycle_id="amb-band",
    )
    assert third.outcome == "AMBIGUOUS"
    assert third.next_rsi == 1.0
    assert runner.seed.rsi == 1.0
    assert len(runner.echo) == 0
    for cycle_id in ("amb-missing", "amb-nan", "amb-band"):
        records = runner.filer.replay(cycle_id)
        verify = next(record for record in records if record["stage"] == "VERIFY")
        assert verify["status"] == "AMBIGUOUS"
        assert records[-1]["status"] == "held"


def test_09_evidence_and_echo_memory_separation(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    observer, actor, bridge = _oab()
    predicted_ok, observed_oab = _matching_post(runner, observer, actor, bridge)
    verified = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=predicted_ok,
        observed_oab=observed_oab,
        cycle_id="mix-ok",
    )
    assert verified.outcome == "VERIFIED"
    predicted = predict_next(runner.seed.state, "identity", 1.0)
    failed_obs: dict[str, object] = dict(predicted.as_dict())
    failed_obs["f"] = float(predicted.f) + 2.0
    failed = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=failed_obs,
        observed_oab=(observer.value, actor.value, bridge.value),
        cycle_id="mix-fail",
    )
    missing: dict[str, object] = dict(predicted.as_dict())
    missing["t"] = math.inf
    ambiguous = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        observation=missing,
        observed_oab=(observer.value, actor.value, bridge.value),
        cycle_id="mix-amb",
    )
    assert failed.outcome == "FAILED"
    assert ambiguous.outcome == "AMBIGUOUS"
    ledger_cycles = {
        "mix-ok": runner.filer.replay("mix-ok"),
        "mix-fail": runner.filer.replay("mix-fail"),
        "mix-amb": runner.filer.replay("mix-amb"),
    }
    assert all(len(records) == 7 for records in ledger_cycles.values())
    assert ledger_cycles["mix-ok"][-1]["status"] == "accepted"
    assert ledger_cycles["mix-fail"][-1]["status"] == "held"
    assert ledger_cycles["mix-amb"][-1]["status"] == "held"
    echoes = runner.echo.verified_learn_records()
    assert len(echoes) == 1
    assert echoes[0].payload["cycle_id"] == "mix-ok"
    assert echoes[0].independent_evidence is False

    coherence = lattice_law(observer, actor, bridge)
    left = SeedState(x=0.0, f=1.0, theta=0.0, E=1.0, t=0.0, n=0)
    right = SeedState(x=0.0, f=1.0, theta=1.0, E=1.0, t=0.0, n=0)
    assert lattice_c(observer.value, actor.value, bridge.value) == coherence
    assert left != right
    assert left.theta != right.theta
    next_left = predict_next(left, "identity", 1.0, 0.0)
    next_right = predict_next(right, "identity", 1.0, 0.0)
    assert next_left.theta != next_right.theta
    assert next_left != next_right


def test_10_deterministic_replay_of_recorded_heartbeat(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    observer, actor, bridge = _oab()
    predicted, observed_oab = _matching_post(
        runner, observer, actor, bridge, dtheta=0.3
    )
    result = runner.run_heartbeat(
        observer=observer,
        actor=actor,
        bridge=bridge,
        dt=1.0,
        dtheta=0.3,
        observation=predicted,
        observed_oab=observed_oab,
        cycle_id="replay-1",
    )
    assert result.outcome == "VERIFIED"
    first = replay_recorded_heartbeat(runner.filer, "replay-1", previous_rsi=1.0)
    second = replay_recorded_heartbeat(
        EpisodeFiler(tmp_path / "episodes"),
        "replay-1",
        previous_rsi=1.0,
    )
    assert first["predicted_state"] == result.predicted.as_dict()
    assert second["predicted_state"] == first["predicted_state"]
    assert first["coherence"] == result.coherence
    assert second["coherence"] == first["coherence"]
    assert first["next_state"] == result.next_rsi
    assert second["next_state"] == first["next_state"]
    assert first["witness_hashes"] == second["witness_hashes"]
    assert first["chain_intact"] is True
    runner.filer.validate_chain("replay-1")

    predict_path = tmp_path / "episodes" / "replay-1" / "PREDICT.jsonl"
    original = predict_path.read_text(encoding="utf-8")
    assert result.coherence is not None
    tampered = original.replace(str(result.coherence), str(float(result.coherence) + 1.0), 1)
    assert tampered != original
    predict_path.write_text(tampered, encoding="utf-8")
    held = replay_recorded_heartbeat(
        EpisodeFiler(tmp_path / "episodes"),
        "replay-1",
        previous_rsi=1.0,
    )
    assert held["updated"] is False
    assert held["next_state"] == 1.0
    witness = freeze_math(1.0, {"observer": observer, "actor": actor, "bridge": bridge})
    broken = dict(witness)
    broken["previous"] = 2.0
    math_hold = replay_math(1.0, broken, True, outcome="VERIFIED")
    assert math_hold["updated"] is False
    assert math_hold["next_state"] == 1.0
