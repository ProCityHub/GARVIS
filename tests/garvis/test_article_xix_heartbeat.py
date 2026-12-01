"""Article XIX: mathematical witness precedes interpretation."""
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
