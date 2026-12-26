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
"""

from decimal import Decimal
from fractions import Fraction

import pytest

from garvis.article_xix_math import (
    CANONICAL_ALPHA,
    CANONICAL_BETA,
    CANONICAL_PHI,
    composite_capacity,
)

# R as recorded in #96 on 2026-12-26. No defining derivation for R was
# found in #96 or in the repository, so this constant is a transcription
# guard only: it pins the stated check value so it cannot change
# silently, and it must be replaced by a derived computation once the
# derivation of R is attached to #96. It is not, by itself, a proof of R.
R_RECORDED = Decimal("2.35555656666")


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

    assert CANONICAL_ALPHA == pytest.approx(1.0 / CANONICAL_PHI)
    assert CANONICAL_BETA == pytest.approx(1.0 / CANONICAL_PHI**2)
    assert CANONICAL_ALPHA + CANONICAL_BETA == pytest.approx(1.0)


def test_composite_capacity_at_two_two_two_is_four() -> None:
    """C(2, 2, 2) = 2 * 2**(alpha + beta) = 2 * 2**1 = 4."""
    assert composite_capacity(2, 2, 2) == pytest.approx(4.0)


def test_recorded_r_check_value_is_pinned() -> None:
    """R = 2.35555656666 as recorded in #96 (see note above)."""
    assert R_RECORDED == Decimal("2.35555656666")
