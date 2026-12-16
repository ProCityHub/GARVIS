import math

import pytest

from garvis.heartbeat_kernel import benchmark_phi, lambda_candidate


@pytest.mark.parametrize('target', [float('nan'), float('inf'), True, None])
def test_benchmark_rejects_undefined_target(target):
    with pytest.raises(ValueError, match='target'):
        benchmark_phi(1, 2, 3, target)


def test_comparison_preserves_representable_product():
    result = lambda_candidate(1e300, 1e100, 1e-300, 0.5)
    assert math.isfinite(result)
    assert result == pytest.approx(1e200)


def test_comparison_rejects_unrepresentable_product():
    with pytest.raises(ValueError):
        lambda_candidate(1e300, 1e300, 1e300, 0.5)
