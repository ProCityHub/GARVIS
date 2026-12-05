"""Synthetic arithmetic regressions, not evidence of cognitive performance."""
import math
from decimal import Decimal, localcontext

import pytest

from garvis.article_xix_math import ALPHA, BETA, Measurement, lattice_law, rsi_transition


def measurement(value: float) -> Measurement:
    return Measurement(value, "synthetic fixture", "dimensionless", "unit test", "fixture")


def test_golden_weights_and_diagonal():
    assert ALPHA + BETA == pytest.approx(1)
    for k in (0.1, 0.5, 1.0, 2.0):
        assert lattice_law(measurement(k), measurement(k), measurement(k)) == pytest.approx(k*k)


def test_asymmetric_lattice():
    assert lattice_law(measurement(2), measurement(3), measurement(5)) == pytest.approx(
        2 * 3**ALPHA * 5**BETA
    )


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, True])
def test_invalid_measurement(value):
    with pytest.raises(ValueError):
        measurement(value)


def test_missing_provenance():
    with pytest.raises(ValueError):
        Measurement(1, "observer", "dimensionless", "", "fixture")


def test_rsi_verified_and_fixed_point():
    result = rsi_transition(2, 3, "VERIFIED")
    assert result.updated
    assert result.next_state == pytest.approx(2**BETA * 3**ALPHA)
    assert rsi_transition(4, 4, "VERIFIED").next_state == pytest.approx(4)


@pytest.mark.parametrize("status", ["FAILED", "AMBIGUOUS"])
def test_rsi_hold(status):
    result = rsi_transition(2, 3, status)
    assert not result.updated
    assert result.next_state == 2
    assert result.candidate == pytest.approx(2**BETA * 3**ALPHA)


def test_missing_coherence_and_invalid_status():
    result = rsi_transition(2, None, "VERIFIED")
    assert not result.updated
    assert result.next_state == 2
    assert result.candidate is None
    with pytest.raises(ValueError):
        rsi_transition(2, 3, "unknown")


@pytest.mark.parametrize("direction", [1, -1])
def test_lattice_representable_after_extreme_factors_cancel(direction):
    o, a, b = (10.0 ** (power * direction) for power in (240, 200, -280))
    with localcontext() as context:
        context.prec = 80
        phi = (1 + Decimal(5).sqrt()) / 2
        expected = Decimal(o) * Decimal(a) ** (1 / phi) * Decimal(b) ** (1 / phi**2)
    actual = lattice_law(measurement(o), measurement(a), measurement(b))
    assert math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=0.0)
