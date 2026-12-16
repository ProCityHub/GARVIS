"""Article XIX: mathematical witness precedes interpretation."""
import pytest

from garvis.article_xix_learning import freeze_math, replay_math
from garvis.article_xix_math import ALPHA, BETA, Measurement
from garvis.heartbeat_service import AutomaticHeartbeatService


def test_math_witness_is_frozen_and_verified(tmp_path):
    service = AutomaticHeartbeatService(tmp_path)
    try:
        state = service.run_once()
        before = state.raw_pre['sequence']
        assert state.prediction['article_xix_math'] == {
            'sequence_before': before,
            'sequence_delta': 1,
            'sequence_expected': before + 1,
        }
        assert state.verification['article_xix_math_verified'] is True
        assert state.raw_post['sequence'] == before + 1
    finally:
        service.close()


def _model_measurements():
    return {
        key: Measurement(value, key, "dimensionless", "synthetic test fixture",
                         "2026-12-05T00:00:00Z")
        for key, value in (("observer", 2.0), ("actor", 3.0), ("bridge", 4.0))
    }


@pytest.mark.parametrize("verification", [False, None, 1, "VERIFIED"])
def test_unverified_rsi_replay_holds_state(verification):
    witness = freeze_math(1.5, _model_measurements())
    record = replay_math(1.5, witness, verification)
    assert record["next_state"] == 1.5
    assert record["updated"] is False
    assert record["candidate"] is not None


def test_verified_rsi_replay_uses_canonical_formula():
    witness = freeze_math(1.5, _model_measurements())
    record = replay_math(1.5, witness, True)
    coherence = 2.0 * 3.0**ALPHA * 4.0**BETA
    assert record["next_state"] == pytest.approx(1.5**BETA * coherence**ALPHA)
    assert record["updated"] is True


def test_tampered_rsi_witness_holds_state():
    witness = freeze_math(1.5, _model_measurements())
    witness["coherence"] *= 2
    record = replay_math(1.5, witness, True)
    assert record["next_state"] == 1.5
    assert record["updated"] is False


def test_measurement_claim_does_not_authorize_rsi_learning(tmp_path):
    service = AutomaticHeartbeatService(tmp_path, initial_rsi=1.5)
    try:
        service.run_once(_model_measurements(), measurements_verified=True)
        assert service.rsi == 1.5
        # An unverified caller flag cannot create a committed RSI record.
        assert service.rsi_record is None
        assert service.shadow_record is None
    finally:
        service.close()
