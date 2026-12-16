import math

import pytest

from garvis.article_xix_math import ALPHA, BETA, Measurement
from garvis.body_brain_evaluator import evaluate_visibility


def inputs(o=0.8, a=2.0, b=3.0):
    return tuple(Measurement(v, k, "dimensionless", "synthetic fixture", "2026-12-05T00:00:00Z")
                 for k, v in zip(("observer", "actor", "bridge"), (o, a, b)))


def test_canonical_models():
    result = evaluate_visibility(*inputs())
    assert ALPHA + BETA == pytest.approx(1)
    assert result["coherence"] == pytest.approx(0.8 * 2**ALPHA * 3**BETA)
    assert result["qm_visibility"] == pytest.approx(1.6 * math.sqrt(6) / 5)
    assert result["phi_visibility"] == pytest.approx(
        0.8 * (2**ALPHA * 3**BETA + 2**BETA * 3**ALPHA) / 5
    )
    assert result["external_action_allowed"] is False
    assert result["rsi_updated"] is False
    assert result["empirical_status"] == "NOT_EVALUATED"


def test_symmetric():
    result = evaluate_visibility(*inputs(a=2, b=2))
    assert result["qm_visibility"] == pytest.approx(0.8)
    assert result["phi_visibility"] == pytest.approx(0.8)


@pytest.mark.parametrize("a,b", [(1e-300, 1e300), (1e300, 1e-300)])
def test_extreme_asymmetry(a, b):
    result = evaluate_visibility(*inputs(a=a, b=b))
    assert 0 <= result["qm_visibility"] < result["phi_visibility"] < 1e-100


@pytest.mark.parametrize("o", [0, -1, math.inf, math.nan, True, 1.1])
def test_invalid_observer(o):
    with pytest.raises(ValueError):
        evaluate_visibility(*inputs(o=o))


def test_no_implicit_measurements():
    with pytest.raises(ValueError):
        evaluate_visibility(1, 2, 3)  # type: ignore[arg-type]


def test_scale_mismatch():
    o, a, b = inputs()
    b = Measurement(b.value, b.definition, "different", b.source, b.observed_at)
    with pytest.raises(ValueError):
        evaluate_visibility(o, a, b)
