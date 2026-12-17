"""Canonical regression vectors — Adrien D. Thomas / ProCityHub."""
import math

import pytest

from garvis.article_xix_math import ALPHA, BETA, lattice_c, rsi_transition


def test_exponents():
    assert math.isclose(ALPHA + BETA, 1.0, rel_tol=0, abs_tol=1e-15)


@pytest.mark.parametrize("o,a,b,expected", [(1, 1, 1, 1), (2, 2, 2, 4), (3, 2, 2, 6)])
def test_equal_actor_bridge(o, a, b, expected):
    assert math.isclose(lattice_c(o, a, b), expected)


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True])
def test_invalid_observer(bad):
    with pytest.raises(ValueError):
        lattice_c(bad, 1, 1)


@pytest.mark.parametrize("status", ["FAILED", "AMBIGUOUS"])
def test_unverified_state_is_preserved(status):
    result = rsi_transition(2, 4, status)
    assert result.next_state == 2
    assert not result.updated


def test_verified_equilibrium():
    result = rsi_transition(4, 4, "VERIFIED")
    assert math.isclose(result.next_state, 4)
    assert result.updated


def test_unequal_paths_distinguish_actor_and_bridge():
    phi = (1 + math.sqrt(5)) / 2
    expected = 2 * 3 ** (1 / phi) * 5 ** (1 / phi**2)
    assert math.isclose(lattice_c(2, 3, 5), expected, rel_tol=1e-14)
    assert not math.isclose(lattice_c(2, 5, 3), expected)


def test_unequal_rsi_candidate_and_acceptance():
    phi = (1 + math.sqrt(5)) / 2
    expected = 2 ** (1 / phi**2) * 8 ** (1 / phi)
    for status in ("VERIFIED", "FAILED", "AMBIGUOUS"):
        result = rsi_transition(2, 8, status)
        assert result.candidate is not None
        assert math.isclose(result.candidate, expected, rel_tol=1e-14)
        assert result.updated is (status == "VERIFIED")
        if result.updated:
            assert result.next_state == result.candidate
        else:
            assert result.next_state == 2
