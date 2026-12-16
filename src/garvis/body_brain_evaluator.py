"""Offline model-only evaluator. Architect: Adrien D. Thomas / ProCityHub."""
from __future__ import annotations

from math import exp, log

from .article_xix_math import ALPHA, BETA, Measurement, lattice_law


def evaluate_visibility(
    observer: Measurement, actor: Measurement, bridge: Measurement
) -> dict:
    """Evaluate the canonical models without learning or external effects."""
    if not all(isinstance(item, Measurement) for item in (observer, actor, bridge)):
        raise ValueError("explicit Measurement inputs required")
    if actor.scale != bridge.scale:
        raise ValueError("path intensities must share a scale")
    if observer.scale != "dimensionless" or observer.value > 1:
        raise ValueError("visibility observer must be dimensionless and at most one")
    coherence = lattice_law(observer, actor, bridge)
    # Normalize by the larger path using logs to avoid overflow in A+B.
    d = abs(log(actor.value) - log(bridge.value))
    denominator = 1 + exp(-d)
    qm = observer.value * (2 * exp(-d / 2)) / denominator
    phi = observer.value * (exp(-ALPHA * d) + exp(-BETA * d)) / denominator
    return {
        "qm_visibility": qm,
        "phi_visibility": phi,
        "coherence": coherence,
        "math_status": "HYPOTHESIS_UNDER_TEST",
        "empirical_status": "NOT_EVALUATED",
        "external_action_allowed": False,
        "rsi_updated": False,
    }
