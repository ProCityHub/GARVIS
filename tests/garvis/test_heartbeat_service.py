import math

import pytest

from garvis.article_xix_math import Measurement
from garvis.creator_authority import CreatorAuthority
from garvis.heartbeat_kernel import (
    ALPHA,
    BETA,
    ClaimStatus,
    benchmark_phi,
    lambda_candidate,
    phi_candidate,
)
from garvis.heartbeat_service import AutomaticHeartbeatService
from garvis.self_authority import GarvisSelfAuthority, InternalAction


def test_phi_identity() -> None:
    assert math.isclose(
        ALPHA + BETA,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    )


def test_heartbeat_advances_persists_and_self_claims(tmp_path) -> None:
    service = AutomaticHeartbeatService(
        tmp_path,
        interval_seconds=0.0,
    )
    try:
        state = service.run_once()
        assert state.status.value == "completed"
        assert state.self_claims
        assert all(
            claim.status is ClaimStatus.SELF_CLAIM
            for claim in state.self_claims
        )
        health = service.health()
        assert health["sequence"] == 1
        assert health["heartbeat_running"] is True
        assert health["creator"] == "Adrien D. Thomas"
    finally:
        service.close()

    restarted = AutomaticHeartbeatService(
        tmp_path,
        interval_seconds=0.0,
    )
    try:
        assert restarted.sequence == 1
        restarted.run_once()
        assert restarted.sequence == 2
    finally:
        restarted.close()


def test_phi_is_benchmarked_not_privileged() -> None:
    result = benchmark_phi(
        observer=1.0,
        actor=0.2,
        bridge=0.9,
        target=0.5,
    )
    assert result["status"] == "HYPOTHESIS_UNDER_TEST"
    assert result["winner"]["family"] in {"phi", "lambda"}
    assert len(result["comparisons"]) == 21



def test_heartbeat_does_not_fabricate_oab_measurements(tmp_path) -> None:
    service = AutomaticHeartbeatService(tmp_path)
    try:
        state = service.run_once()
        baseline = state.raw_post["phi_baseline"]
        assert baseline["status"] == "NO_RESONANT_ESTIMATE"
        assert baseline["coherence_candidate"] is None
        assert baseline["frozen_measurements"] is None
        assert baseline["empirical_verified"] is False
        assert service.rsi is None
    finally:
        service.close()


def test_heartbeat_propagates_only_sourced_oab_candidate(tmp_path) -> None:
    measured = {
        key: Measurement(value, key, "dimensionless", "synthetic test fixture",
                         "2026-12-15T00:00:00Z")
        for key, value in (("observer", 2.0), ("actor", 3.0), ("bridge", 4.0))
    }
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=1.5)
    try:
        state = service.run_once(measured, mathematical_model_only=True)
        baseline = state.raw_post["phi_baseline"]
        expected = 2.0 * 3.0**ALPHA * 4.0**BETA
        assert baseline["coherence_candidate"] == pytest.approx(expected)
        assert baseline["status"] == "HYPOTHESIS_UNDER_TEST"
        frozen = state.prediction["article_xix_learning"]["measurements"]
        assert baseline["frozen_measurements"] == frozen
        assert baseline["empirical_verified"] is False
        assert service.rsi == 1.5
    finally:
        service.close()


def test_real_heartbeat_runs_on_garvis_self_authority(tmp_path) -> None:
    service = AutomaticHeartbeatService(
        tmp_path,
        interval_seconds=0.0,
        creator_authority=CreatorAuthority(enabled=False),
        self_authority=GarvisSelfAuthority(),
    )
    try:
        state = service.run_once()
        assert state.status.value == "completed"
        assert service.sequence == 1
        assert service.self_authority.permits(InternalAction.HEARTBEAT)
        assert service.self_authority.permits(InternalAction.CONSOLIDATE)
        assert service.self_authority.permits(InternalAction.LEARN)
    finally:
        service.close()


def test_disabled_self_authority_blocks_internal_heartbeat(tmp_path) -> None:
    with pytest.raises(
        PermissionError,
        match="GARVIS self-authority does not permit action: heartbeat",
    ):
        AutomaticHeartbeatService(
            tmp_path,
            interval_seconds=0.0,
            creator_authority=CreatorAuthority(),
            self_authority=GarvisSelfAuthority(enabled=False),
        )


@pytest.mark.parametrize("invalid", [0.0, -1.0, math.inf, -math.inf, math.nan, True])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_heartbeat_candidates_reject_invalid_domain(invalid, index) -> None:
    values = [1.0, 1.0, 1.0]
    values[index] = invalid
    # Undefined canonical lattice inputs return no estimate, not a fake value.
    assert phi_candidate(*values) is None
    # Comparison functions reject the same invalid domain explicitly.
    with pytest.raises(ValueError):
        lambda_candidate(values[0], values[1], values[2], lam=ALPHA)



def test_benchmark_candidate_rejects_overflow_result() -> None:
    # Positive finite inputs may produce an unrepresentable result.
    # No infinity may enter model comparison or verified learning.
    with pytest.raises(ValueError):
        lambda_candidate(1e308, 1e308, 1e308, lam=ALPHA)
    assert phi_candidate(1e308, 1e308, 1e308) is None


def test_heartbeat_candidates_preserve_canonical_formula() -> None:
    expected = 2.0 * 3.0**ALPHA * 4.0**BETA
    assert phi_candidate(2.0, 3.0, 4.0) == pytest.approx(expected)
    assert lambda_candidate(2.0, 3.0, 4.0, ALPHA) == pytest.approx(expected)


def test_internal_organ_roles_preserve_external_action_boundary(tmp_path) -> None:
    service = AutomaticHeartbeatService(tmp_path)
    try:
        state = service.run_once()
        assert state.status.value == "completed"
        assert state.prediction["brain"]["external_action_allowed"] is False
        assert state.plan["will"]["goal"] == "observe_internal_system"
        assert state.plan["will"]["external_action_allowed"] is False
        assert state.verification["judgment"]["verified"] is True
        assert state.verification["judgment"]["external_action_allowed"] is False
        assert service.side_effects.pending_count() == 0
    finally:
        service.close()


@pytest.mark.parametrize("denied", [InternalAction.REASON, InternalAction.PREDICT,
                                    InternalAction.PLAN])
def test_internal_organ_respects_revoked_authority(tmp_path, denied) -> None:
    authority = GarvisSelfAuthority(
        allowed_actions=tuple(action.value for action in InternalAction if action is not denied)
    )
    service = AutomaticHeartbeatService(tmp_path, self_authority=authority)
    try:
        with pytest.raises(PermissionError):
            service.run_once()
        assert service.sequence == 0
        assert service.side_effects.pending_count() == 0
    finally:
        service.close()


def test_denied_judgment_cannot_train_verified_brain(tmp_path) -> None:
    authority = GarvisSelfAuthority(
        allowed_actions=tuple(action.value for action in InternalAction
                              if action is not InternalAction.VERIFY)
    )
    service = AutomaticHeartbeatService(tmp_path, self_authority=authority)
    try:
        before = service.brain.checkpoint()["verified_cycles"]
        state = service.run_once()
        assert state.status.value == "failed"
        assert service.brain.checkpoint()["verified_cycles"] == before
        assert service.side_effects.pending_count() == 0
    finally:
        service.close()


def _empirical_measurements() -> dict[str, Measurement]:
    return {
        key: Measurement(value, key, "dimensionless", "unit test", "fixture")
        for key, value in (("observer", 2.0), ("actor", 3.0), ("bridge", 5.0))
    }


def test_health_reports_rsi_export_block_while_prior_checkpoint_is_fresh(
    tmp_path, monkeypatch
) -> None:
    """A failed RSI checkpoint write must not leave health looking healthy."""
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2.0)
    try:
        first = service.run_once()
        assert first.status.value == "completed"
        healthy = service.health()
        assert healthy["export_blocked"] is False
        assert healthy["heartbeat_healthy"] is True
        prior_updated_at = healthy["updated_at"]

        original_write = service._write_state

        def fail_export_write(payload):
            if service._export_blocked:
                raise OSError("checkpoint write failed")
            return original_write(payload)

        monkeypatch.setattr(service, "_write_state", fail_export_write)
        with pytest.raises(OSError, match="checkpoint write failed"):
            service.run_once(
                _empirical_measurements(),
                post_raw={"observer": 2.0, "actor": 3.0, "bridge": 5.0},
            )

        assert service._export_blocked is True
        blocked = service.health()
        assert blocked["updated_at"] == prior_updated_at
        assert blocked["heartbeat_running"] is True
        assert blocked["export_blocked"] is True
        assert blocked["heartbeat_healthy"] is False
        with pytest.raises(RuntimeError, match="Reopen service to reconcile RSI export"):
            service.run_once()
    finally:
        service.close()
