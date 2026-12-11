"""Pure estimators for the Chapter 32 strategy-reliability benchmark.

The Laplace estimator is the rule of succession,

    P = (s + 1) / (n + 2),

including the empty history (0 + 1) / (0 + 2) = 0.5.

The maximum-likelihood estimator s / n is undefined at n = 0, including the
indeterminate ratio 0 / 0. That case returns None. It is never replaced with 0.0.
A defined value of 0.0 occurs only when n > 0 and s = 0.

This module is research-only. Nothing under src/ may import it.
"""

from __future__ import annotations

import random
from collections.abc import Sequence


def _require_nonnegative_counts(successes: int, trials: int) -> None:
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise TypeError("successes and trials must be integers, not booleans")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials")


def _require_unit_interval(probability: float, name: str) -> None:
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if probability < 0.0 or probability > 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")


def _require_count(count: int) -> None:
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must be >= 0")


def clamp_unit_interval(value: float) -> float:
    """Clamp a probability to [0, 1].

    Injected miscalibration uses this clamp. A result of exactly 0 or 1 is a
    defined forecast. It is not a stand-in for an undefined estimator.
    """

    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def shifted_probability(true_p: float, delta: float) -> float:
    """Return true_p + delta, rounded to 10 decimals, then clamped to [0, 1].

    Rounding removes binary dust such as 0.7 + 0.1 before the clamp. The clamp
    is part of the preregistered control: shifts that leave [0, 1] become the
    nearest endpoint rather than an invalid probability.
    """

    _require_unit_interval(true_p, "true_p")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise TypeError("delta must be a real number")
    return clamp_unit_interval(round(float(true_p) + float(delta), 10))


def laplace(successes: int, trials: int) -> float:
    """Laplace rule of succession, (s + 1) / (n + 2).

    Defined for every valid pair, including s = 0, n = 0, which equals 0.5.
    """

    _require_nonnegative_counts(successes, trials)
    return (successes + 1) / (trials + 2)


def mle(successes: int, trials: int) -> float | None:
    """Maximum-likelihood estimator s / n.

    Returns None when trials == 0. The undefined ratio is excluded from scores
    and counted. It is never coerced to 0.0.
    """

    _require_nonnegative_counts(successes, trials)
    if trials == 0:
        return None
    return successes / trials


def jeffreys(successes: int, trials: int) -> float:
    """Jeffreys prior mean, (s + 0.5) / (n + 1).

    Defined at n = 0: (0 + 0.5) / (0 + 1) = 0.5.
    """

    _require_nonnegative_counts(successes, trials)
    return (successes + 0.5) / (trials + 1)


def constant_half(count: int) -> list[float]:
    """Negative control: the constant forecast 0.5."""

    _require_count(count)
    return [0.5] * count


def base_rate(outcomes: Sequence[int]) -> float | None:
    """Empirical outcome mean.

    An empty outcome list has an undefined mean (no 0/0 default). The caller
    must exclude that case rather than substitute 0.0.
    """

    if len(outcomes) == 0:
        return None
    total = 0
    for outcome in outcomes:
        if outcome not in (0, 1):
            raise ValueError("outcomes must be 0 or 1")
        total += int(outcome)
    return total / len(outcomes)


def constant_base_rate(outcomes: Sequence[int]) -> list[float] | None:
    """Negative control: the constant forecast equal to the outcome base rate.

    Returns None when the base rate is undefined.
    """

    rate = base_rate(outcomes)
    if rate is None:
        return None
    return [rate] * len(outcomes)


def shuffled_label_predictor(forecasts: Sequence[float], seed: int) -> list[float]:
    """Negative control: the same forecast multiset with the pairing destroyed.

    Shuffling forecasts against fixed outcomes is the shuffled-label control.
    The marginal distribution of forecasts is unchanged and the association
    with outcomes is not. An empty input returns an empty list, which is a
    defined empty vector; scores of an empty vector stay undefined upstream.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    copied = []
    for forecast in forecasts:
        if isinstance(forecast, bool) or not isinstance(forecast, (int, float)):
            raise TypeError("forecasts must be real numbers")
        copied.append(float(forecast))
    random.Random(seed).shuffle(copied)
    return copied


def oracle_predictor(true_p: float, count: int) -> list[float]:
    """Positive control: the constant forecast equal to the known Bernoulli p."""

    _require_unit_interval(true_p, "true_p")
    _require_count(count)
    return [float(true_p)] * count


def injected_miscalibration(true_p: float, delta: float, count: int) -> list[float]:
    """Control that forecasts clamp(true_p + delta) on every row.

    The preregistered shifts are +0.10 and -0.10. Values outside [0, 1] are
    clamped to the endpoint and remain defined forecasts.
    """

    _require_count(count)
    value = shifted_probability(true_p, delta)
    return [value] * count
