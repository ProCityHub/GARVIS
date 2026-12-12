"""Predictors for the Chapter 17 golden-weighting benchmark.

Golden weighting is ``garvis.article_xix_math.lattice_c``. The golden
exponents are the ``ALPHA`` and ``BETA`` objects from that module. This
file does not restate the golden formula and does not recompute phi.

Every other weighting is a positive power product

    exp(log O + alpha * log A + beta * log B)

and is undefined (``None``) when any input is missing, non-positive, or
non-finite. ``None`` is a hold. It is never replaced with 0.0.

This module is research-only. Nothing under src/ may import it.
"""

from __future__ import annotations

import math
import random

from garvis.article_xix_math import ALPHA as ALPHA, BETA as BETA, lattice_c as lattice_c

EQUAL_ALPHA = 0.5
EQUAL_BETA = 0.5
A_ONLY = (1.0, 0.0)
B_ONLY = (0.0, 1.0)
O_ONLY = (0.0, 0.0)


def _as_positive(value: float | None) -> float | None:
    """Return a positive finite float, or None when C is undefined."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value <= 0.0:
        return None
    return float(value)


def power_product(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
    alpha: float,
    beta: float,
) -> float | None:
    """Positive power product. Undefined inputs and non-finite results are None."""

    observed = _as_positive(observer)
    acted = _as_positive(actor)
    linked = _as_positive(bridge)
    if observed is None or acted is None or linked is None:
        return None
    if isinstance(alpha, bool) or isinstance(beta, bool):
        return None
    if not isinstance(alpha, (int, float)) or not isinstance(beta, (int, float)):
        return None
    if not math.isfinite(alpha) or not math.isfinite(beta):
        return None
    try:
        value = math.exp(math.log(observed) + alpha * math.log(acted) + beta * math.log(linked))
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def golden(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
) -> float | None:
    """Golden weighting via ``lattice_c``.

    The call is the canonical product. A missing, non-positive, or
    non-finite input returns None. The value 0.0 is not used as a fill.
    """

    observed = _as_positive(observer)
    acted = _as_positive(actor)
    linked = _as_positive(bridge)
    if observed is None or acted is None or linked is None:
        return None
    try:
        return lattice_c(observed, acted, linked)
    except (TypeError, ValueError, OverflowError):
        return None


def predict_exponents(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
    alpha: float,
    beta: float,
) -> float | None:
    """Route the canonical golden pair through ``lattice_c``; otherwise the power product."""

    if alpha == ALPHA and beta == BETA:
        return golden(observer, actor, bridge)
    return power_product(observer, actor, bridge, alpha, beta)


def equal(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
) -> float | None:
    """Equal control, exponents (1/2, 1/2)."""

    return power_product(observer, actor, bridge, EQUAL_ALPHA, EQUAL_BETA)


def reversed_golden(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
) -> float | None:
    """Reversed golden control, exponents (BETA, ALPHA) = (1/phi^2, 1/phi).

    The two exponents are the imported canonical constants, swapped.
    This is not a second copy of the golden product.
    """

    return power_product(observer, actor, bridge, BETA, ALPHA)


def a_only(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
) -> float | None:
    """Single-channel actor control. Bridge must still be a positive finite input."""

    return power_product(observer, actor, bridge, A_ONLY[0], A_ONLY[1])


def b_only(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
) -> float | None:
    """Single-channel bridge control. Actor must still be a positive finite input."""

    return power_product(observer, actor, bridge, B_ONLY[0], B_ONLY[1])


def o_only(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
) -> float | None:
    """Observer-only control. Actor and bridge must still be positive finite inputs."""

    return power_product(observer, actor, bridge, O_ONLY[0], O_ONLY[1])


def oracle(
    observer: float | None,
    actor: float | None,
    bridge: float | None,
    alpha: float,
    beta: float,
) -> float | None:
    """Lower bound: the environment's true exponents.

    When those exponents are the canonical golden pair, the prediction is
    ``lattice_c``, the same call golden weighting uses.
    """

    return predict_exponents(observer, actor, bridge, alpha, beta)


class OnlineLogLeastSquares:
    """Online least squares in log space for the adaptive comparator.

    The fitted equation, for a positive target, is

        log(y) - log(O) = alpha * log(A) + beta * log(B) + error.

    Coefficients start at the equal control because the ridge pseudo-observation
    is (1/2, 1/2). Each call predicts with the coefficients already in hand,
    then ``update`` may fold in the new target. A non-positive or non-finite
    target is not an update and is not filled with 0. Forgetting multiplies
    the normal equations before the new outer product is added.
    """

    def __init__(self, forgetting: float, ridge: float) -> None:
        if not math.isfinite(forgetting) or forgetting <= 0.0 or forgetting > 1.0:
            raise ValueError("forgetting must lie in (0, 1]")
        if not math.isfinite(ridge) or ridge <= 0.0:
            raise ValueError("ridge must be positive and finite")
        self.forgetting = float(forgetting)
        self._n11 = float(ridge)
        self._n22 = float(ridge)
        self._n12 = 0.0
        self._r1 = float(ridge) * EQUAL_ALPHA
        self._r2 = float(ridge) * EQUAL_BETA

    def coefficients(self) -> tuple[float, float] | None:
        determinant = self._n11 * self._n22 - self._n12 * self._n12
        if determinant == 0.0 or not math.isfinite(determinant):
            return None
        alpha = (self._r1 * self._n22 - self._r2 * self._n12) / determinant
        beta = (self._r2 * self._n11 - self._r1 * self._n12) / determinant
        if not math.isfinite(alpha) or not math.isfinite(beta):
            return None
        return alpha, beta

    def predict(
        self,
        observer: float | None,
        actor: float | None,
        bridge: float | None,
    ) -> float | None:
        fitted = self.coefficients()
        if fitted is None:
            return None
        return power_product(observer, actor, bridge, fitted[0], fitted[1])

    def update(
        self,
        observer: float | None,
        actor: float | None,
        bridge: float | None,
        target: float | None,
    ) -> None:
        observed = _as_positive(observer)
        acted = _as_positive(actor)
        linked = _as_positive(bridge)
        actual = _as_positive(target)
        if observed is None or acted is None or linked is None or actual is None:
            return
        log_actor = math.log(acted)
        log_bridge = math.log(linked)
        residual_target = math.log(actual) - math.log(observed)
        if not math.isfinite(residual_target):
            return
        retain = self.forgetting
        self._n11 = retain * self._n11 + log_actor * log_actor
        self._n22 = retain * self._n22 + log_bridge * log_bridge
        self._n12 = retain * self._n12 + log_actor * log_bridge
        self._r1 = retain * self._r1 + log_actor * residual_target
        self._r2 = retain * self._r2 + log_bridge * residual_target


def null_exponent_pairs(count: int, scale: float, seed: int) -> list[tuple[float, float]]:
    """Seeded Dirichlet(1, 1) pairs, multiplied by ``scale``.

    In two dimensions Dirichlet(1, 1) is uniform on alpha + beta = 1,
    alpha >= 0, beta >= 0. ``Random.random`` supplies the uniform split.
    ``scale`` multiplies both components. The preregistered scale is 1,
    so the pairs stay on the same simplex as golden and equal.
    """

    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("scale must be a real number")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be positive and finite")
    generator = random.Random(seed)
    pairs: list[tuple[float, float]] = []
    for _ in range(count):
        draw = generator.random()
        pairs.append((scale * draw, scale * (1.0 - draw)))
    return pairs
