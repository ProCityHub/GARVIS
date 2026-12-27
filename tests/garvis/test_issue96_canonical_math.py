"""Canonical math checks recorded for issue #96.

Mathematics before linguistics: these tests verify only the exact
algebra stated in #96. They do not validate any empirical weighting,
broader scientific claim, or priority claim, which remain open to
falsification in #96.

Definitions:
    phi = (1 + sqrt(5)) / 2
    alpha = 1 / phi = phi - 1
    beta = 1 / phi**2 = 2 - phi
    C(O, A, B) = O**1 * A**alpha * B**beta, for O, A, B > 0

R derivation at O = A = B = 2:
    C(2, 2, 2) = 4 and R_t = 1, so R_next = 4**alpha.
"""

from decimal import Decimal
from fractions import Fraction

import pytest

from garvis.article_xix_math import ALPHA, BETA, PHI, lattice_c

# R derivation supplied for #96 on 2026-12-26: with O = A = B = 2,
# C(2, 2, 2) = 4 and R_t = 1, so R_next = 4**alpha
# = 2.3555565666607183, which rounds to the value recorded in #96
# at 11 decimal places.
R_RECORDED = Decimal("2.35555656666")
R_NEXT_DERIVED = 2.3555565666607183


def test_alpha_plus_beta_is_exactly_one() -> None:
    """alpha + beta = 1, exactly in Q(sqrt(5)) and in canonical floats."""
    # Represent x = p + q*sqrt(5) as (p, q) with exact rationals.
    # alpha = (-1 + sqrt(5)) / 2 and beta = (3 - sqrt(5)) / 2.
    alpha_exact = (Fraction(-1, 2), Fraction(1, 2))
    beta_exact = (Fraction(3, 2), Fraction(-1, 2))
    total_exact = (
        alpha_exact[0] + beta_exact[0],
        alpha_exact[1] + beta_exact[1],
    )
    assert total_exact == (Fraction(1), Fraction(0))
    assert ALPHA + BETA == pytest.approx(1.0)


def test_phi_identities() -> None:
    """phi**2 = phi + 1, alpha = 1/phi, and beta = 1/phi**2."""
    assert PHI**2 == pytest.approx(PHI + 1.0)
    assert ALPHA == pytest.approx(1.0 / PHI)
    assert ALPHA == pytest.approx(PHI - 1.0)
    assert BETA == pytest.approx(1.0 / PHI**2)
    assert BETA == pytest.approx(2.0 - PHI)


def test_lattice_c_at_two_two_two_is_four() -> None:
    """C(2, 2, 2) = 2**(1 + alpha + beta) = 2**2 = 4."""
    assert lattice_c(2.0, 2.0, 2.0) == pytest.approx(4.0)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_lattice_c_rejects_non_positive_inputs(value: float) -> None:
    """The stated domain O, A, B > 0 is enforced for each argument."""
    for args in [(value, 2.0, 2.0), (2.0, value, 2.0), (2.0, 2.0, value)]:
        with pytest.raises(ValueError, match="must be positive"):
            lattice_c(*args)


def test_r_derivation_at_two_two_two() -> None:
    """O = A = B = 2 gives C = 4; with R_t = 1, R_next = 4**alpha."""
    c_value = lattice_c(2.0, 2.0, 2.0)
    r_t = 1.0
    assert c_value == pytest.approx(4.0)
    assert r_t == 1.0
    r_next = c_value**ALPHA
    assert r_next == pytest.approx(R_NEXT_DERIVED)
    assert r_next == pytest.approx(4.0**ALPHA)
    assert Decimal(f"{r_next:.11f}") == R_RECORDED
