"""Finite-float scoring must not discard out-of-range integer evidence."""

import json

import pytest

from garvis.raw_observation import raw_observation


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_large_integer_is_preserved_with_undefined_score(axis, value):
    inputs = [1, 1, 1]
    inputs[axis] = value
    result = raw_observation(
        *inputs, source="synthetic regression", source_time="2026-12-17"
    )
    recovered = json.loads(json.dumps(result, allow_nan=False))
    assert recovered[("raw_o", "raw_a", "raw_b")[axis]] == value
    assert recovered["positive_domain_c"] is None
    assert recovered["positive_domain_c_status"] == "undefined"


def test_large_integer_phase_does_not_change_c():
    result = raw_observation(
        2, 2, 2, phase=10**400, source="synthetic regression", source_time=None
    )
    assert result["phase"] == 10**400
    assert result["positive_domain_c"] == pytest.approx(4)
