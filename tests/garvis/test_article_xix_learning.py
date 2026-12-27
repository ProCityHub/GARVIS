""""Synthetic fixtures test persistence; not empirical evidence."""

import pytest

from garvis.article_xix_math import ALPHA, BETA, Measurement
from garvis.heartbeat_service import AutomaticHeartbeatService


def inputs():
    return {
        key: Measurement(value, key, "dimensionless", "test fixture", "fixture")
        for key, value in (("observer", 2), ("actor", 3), ("bridge", 5))
    }


def test_persistent_rsi(tmp_path):
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    expected = 2**BETA * (2 * 3**ALPHA * 5**BETA) ** ALPHA
    try:
        state = service.run_once(inputs(), mathematical_model_only=True)
        assert state.prediction["article_xix_learning"]["previous"] == 2
        assert state.verification["article_xix_measurements_verified"] is False
        assert service.rsi == 2
        assert service.shadow_rsi == pytest.approx(expected)
        service.run_once(inputs(), measurements_verified=True)
        assert service.rsi == 2
        assert service.shadow_rsi == pytest.approx(expected)
        service.run_once()
        assert service.rsi == 2
        assert service.shadow_rsi == pytest.approx(expected)
    finally:
        service.close()
    restored = AutomaticHeartbeatService(tmp_path)
    try:
        assert restored.rsi == 2
        assert restored.shadow_rsi == pytest.approx(expected)
        saved = (tmp_path / "heartbeat_state.json").read_text(encoding="utf-8")
        assert "article_xix_shadow_rsi" not in saved
    finally:
        restored.close()


def test_no_invented_initial_state(tmp_path):
    service = AutomaticHeartbeatService(tmp_path)
    try:
        service.run_once(inputs(), measurements_verified=True)
        assert service.rsi is None
    finally:
        service.close()


def test_untrusted_flag_holds_state(tmp_path):
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    try:
        state = service.run_once(inputs(), measurements_verified=True)
        assert state.verification["article_xix_measurements_verified"] is False
        assert state.verification["article_xix_caller_claimed_verified"] is True
        assert service.rsi == 2
        assert service.shadow_rsi is None
    finally:
        service.close()
    restored = AutomaticHeartbeatService(tmp_path)
    try:
        assert restored.rsi == 2
    finally:
        restored.close()


def test_contradiction_holds_rsi_despite_caller_verified_claim(tmp_path, monkeypatch):
    """A contradictory heartbeat cannot advance RSI on a caller-supplied claim."""
    import garvis.heartbeat_service as module

    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    monkeypatch.setattr(module, "oab_wrap_phase_index", lambda _: 1)
    try:
        state = service.run_once(inputs(), measurements_verified=True)
        assert state.contradictions
        assert state.verification["article_xix_caller_claimed_verified"] is True
        assert state.verification["article_xix_measurements_verified"] is False
        assert service.rsi == 2
        assert service.rsi_record is None
    finally:
        service.close()
