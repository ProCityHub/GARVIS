"""Regression tests for Adrien D. Thomas propagation invariants."""
import math

import pytest

from garvis.lattice_cognition.propagation_invariants import (
    epoch_roundtrip,
    exponent_sum,
    phase_roundtrip,
    rsi_log_deviation,
)


def test_phase_roundtrip():
    assert phase_roundtrip()


@pytest.mark.parametrize("epoch", [0, 1, 10])
def test_epoch_roundtrip(epoch):
    assert epoch_roundtrip(epoch)


def test_rsi_deviation():
    assert math.isclose(exponent_sum(), 1.0)
    assert math.isclose(rsi_log_deviation(2, 1, 0), math.log(2))
    assert abs(rsi_log_deviation(2, 1, 10)) < abs(rsi_log_deviation(2, 1, 1))
    assert rsi_log_deviation(1, 1, 10) == 0


@pytest.mark.parametrize("value", [True, -1, 1.5])
def test_invalid_count(value):
    with pytest.raises(ValueError):
        rsi_log_deviation(1, 1, value)
