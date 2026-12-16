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


def test_finite_inputs_cannot_produce_infinite_benchmark_evidence():
    with pytest.raises(ValueError, match='residual'):
        benchmark_phi(1e308, 1, 1, -1e308)


def test_unrepresentable_integer_has_explicit_domain_error():
    from garvis.article_xix_math import Measurement, lattice_c

    with pytest.raises(ValueError, match='finite float range'):
        lattice_c(10**10000, 1, 1)
    with pytest.raises(ValueError, match='finite float range'):
        Measurement(10**10000, 'fixture', 'dimensionless', 'test', 'fixture')
