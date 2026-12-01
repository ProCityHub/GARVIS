"""Synthetic fixtures test persistence; not empirical evidence."""
import pytest

from garvis.article_xix_math import ALPHA, BETA, Measurement
from garvis.heartbeat_service import AutomaticHeartbeatService


def inputs():
    return {key: Measurement(value, key, "dimensionless", "test fixture", "fixture")
            for key, value in (("observer", 2), ("actor", 3), ("bridge", 5))}


def test_persistent_rsi(tmp_path):
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=2)
    expected = 2**BETA * (2 * 3**ALPHA * 5**BETA)**ALPHA
    try:
        state = service.run_once(inputs(), mathematical_model_only=True)
        assert state.prediction["article_xix_learning"]["previous"] == 2
        assert state.verification["article_xix_measurements_verified"] is False
        assert service.rsi == pytest.approx(expected)
        service.run_once(inputs(), measurements_verified=True)
        assert service.rsi == pytest.approx(expected)
        service.run_once()
        assert service.rsi == pytest.approx(expected)
    finally:
        service.close()
    restored = AutomaticHeartbeatService(tmp_path)
    try:
        assert restored.rsi == pytest.approx(expected)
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
        assert service.rsi == 2
    finally:
        service.close()
    restored = AutomaticHeartbeatService(tmp_path)
    try:
        assert restored.rsi == 2
    finally:
        restored.close()
