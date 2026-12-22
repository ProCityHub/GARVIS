import math

import pytest

from garvis.lattice_cognition.native_propagation import (
    ALPHA,
    BETA,
    oab,
    observe,
    predict,
    propagate,
    rsi_candidate,
)


def test_golden_identity():
    assert math.isclose(ALPHA + BETA, 1.0)


def test_unity():
    assert oab(1, 1, 1) == 1


def test_symmetric_oab():
    assert math.isclose(oab(1, .85, .85), .85)


def test_rsi_equilibrium():
    assert math.isclose(rsi_candidate(.85, .85), .85)


def test_continuous_candidates():
    records = list(propagate(1, [(1, .85, .85)] * 144))
    assert len(records) == 144
    assert math.isclose(records[-1].candidate_rsi, .85)
    for previous, current in zip(records, records[1:]):
        assert previous.candidate_rsi == current.previous_rsi


def test_changing_inputs():
    records = list(propagate(
        1, [(1, .85, .85)] * 144 +
           [(1, .4, .4)] * 144
    ))
    assert math.isclose(records[143].candidate_rsi, .85)
    assert math.isclose(records[-1].candidate_rsi, .4)


def test_prediction_preserved():
    seed = predict(1, 1, 1, .85, .85)
    original = seed.candidate_rsi
    result = observe(seed, .7)
    assert seed.candidate_rsi == original
    assert result["difference"] == .7 - original


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_domain(value):
    with pytest.raises(ValueError):
        oab(value, 1, 1)


@pytest.mark.parametrize("value", [True, False])
def test_boolean_measurements_rejected(value):
    seed = predict(1, 1, 1, 1, 1)
    for inputs in [(value, 1, 1), (1, value, 1), (1, 1, value)]:
        with pytest.raises(ValueError):
            oab(*inputs)
    with pytest.raises(ValueError):
        rsi_candidate(value, 1)
    with pytest.raises(ValueError):
        rsi_candidate(1, value)
    with pytest.raises(ValueError):
        observe(seed, value)


@pytest.mark.parametrize("sign", [1, -1])
def test_scaled_product(sign):
    expected = 10.0 ** (sign * (300 + 100 * ALPHA - 300 * BETA))
    actual = oab(10.0 ** (sign * 300), 10.0 ** (sign * 100), 10.0 ** (-sign * 300))
    assert math.isclose(actual, expected, rel_tol=1e-12)
