"""Relationship families for the Chapter 34 transfer experiment.

Memory families are reciprocal, power/Fibonacci-scalar, inverse-sqrt,
linear, and log. The exhaustive library adds quadratic, cubic, and one
harmonic. Damped-sinusoid and logistic are negative controls and are not
in either search library. Powers of phi on the exponent grid are a
parameter menu. They are not a claim that those exponents are superior.

Fits use the training rows only. Gate and test predictions are produced
from the fitted parameters. No function here reads a sealed label.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

PHI = (1.0 + math.sqrt(5.0)) / 2.0
POWER_EXPONENTS: tuple[float, ...] = (
    1.0 / (PHI * PHI),
    1.0 / PHI,
    1.0,
    PHI,
    PHI * PHI,
    3.0,
)

MEMORY_FAMILIES: tuple[str, ...] = (
    "reciprocal",
    "inverse_sqrt",
    "power",
    "linear",
    "log",
)
EXTENDED_FAMILIES: tuple[str, ...] = ("quadratic", "cubic", "harmonic")
LIBRARY_FAMILIES: tuple[str, ...] = MEMORY_FAMILIES + EXTENDED_FAMILIES
NEGATIVE_CONTROLS: tuple[str, ...] = ("damped_sinusoid", "logistic")
LIMITED_FAMILIES: tuple[str, ...] = ("linear", "reciprocal", "power", "log")

DAMPED_DECAY = 1.5
DAMPED_MODULATION = 0.75
DAMPED_CYCLES = 2.0
LOGISTIC_RATE = 6.0
LOGISTIC_MIDPOINT = 0.5
HARMONIC_CYCLES = 2.0
REL_FLOOR = 1e-8
_PIVOT_FLOOR = 1e-14


class VisibleTask(NamedTuple):
    """Arrays an arm may read. Test responses are not included."""

    x_train: tuple[float, ...]
    y_train: tuple[float, ...]
    x_gate: tuple[float, ...]
    y_gate: tuple[float, ...]
    x_test: tuple[float, ...]
    window_lo: float
    window_hi: float


class Fit(NamedTuple):
    """One fitted candidate. ``params`` is the canonical parameter vector."""

    family: str
    params: tuple[float, ...]
    gate_error: float
    test_prediction: tuple[float, ...]


def unit_interval(x: float, lo: float, hi: float) -> float:
    """Map ``x`` into the declared measurement window."""

    span = hi - lo
    if span <= 0.0:
        raise ValueError("window must have positive width")
    return (x - lo) / span


def mean_relative_error(predicted: Sequence[float], reference: Sequence[float]) -> float:
    """Mean of ``|pred - ref| / max(|ref|, floor)``. Empty input is undefined."""

    count = len(predicted)
    if count == 0 or len(reference) != count:
        raise ValueError("predicted and reference lengths must match and be non-empty")
    total = 0.0
    for pred, truth in zip(predicted, reference, strict=True):
        if not math.isfinite(pred) or not math.isfinite(truth):
            return math.inf
        denom = abs(truth)
        if denom < REL_FLOOR:
            denom = REL_FLOOR
        total += abs(pred - truth) / denom
    return total / count


def predict_one(
    family: str,
    params: Sequence[float],
    x: float,
    window_lo: float,
    window_hi: float,
) -> float:
    """Evaluate one family at one abscissa."""

    if family == "reciprocal":
        return params[0] / x
    if family == "inverse_sqrt":
        return params[0] / math.sqrt(x)
    if family == "power":
        return params[1] * math.pow(x, params[0])
    if family == "linear":
        return params[0] + params[1] * x
    if family == "log":
        return params[0] + params[1] * math.log(x)
    unit = unit_interval(x, window_lo, window_hi)
    if family == "quadratic":
        return params[0] + unit * (params[1] + unit * params[2])
    if family == "cubic":
        return params[0] + unit * (params[1] + unit * (params[2] + unit * params[3]))
    if family == "harmonic":
        angle = 2.0 * math.pi * HARMONIC_CYCLES * unit
        return params[0] + params[1] * math.sin(angle) + params[2] * math.cos(angle)
    if family == "damped_sinusoid":
        angle = 2.0 * math.pi * DAMPED_CYCLES * unit
        shape = math.exp(-DAMPED_DECAY * unit) * (1.0 + DAMPED_MODULATION * math.sin(angle))
        return params[0] * shape
    if family == "logistic":
        return params[0] / (1.0 + math.exp(-LOGISTIC_RATE * (unit - LOGISTIC_MIDPOINT)))
    raise ValueError(f"unknown family: {family}")


def predict(
    family: str,
    params: Sequence[float],
    xs: Sequence[float],
    window_lo: float,
    window_hi: float,
) -> tuple[float, ...]:
    """Evaluate one family on a sequence of abscissae."""

    return tuple(predict_one(family, params, x, window_lo, window_hi) for x in xs)


def solve_linear_system(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> tuple[float, ...] | None:
    """Solve a square system by partial-pivot elimination. Singular returns None."""

    size = len(rhs)
    if size == 0 or len(matrix) != size:
        raise ValueError("system must be square and non-empty")
    augmented = [list(row) + [rhs[index]] for index, row in enumerate(matrix)]
    if any(len(row) != size + 1 for row in augmented):
        raise ValueError("matrix rows must match the right-hand side")
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < _PIVOT_FLOOR:
            return None
        if pivot != col:
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        for column in range(col, size + 1):
            augmented[col][column] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0.0:
                continue
            for column in range(col, size + 1):
                augmented[row][column] -= factor * augmented[col][column]
    return tuple(augmented[row][size] for row in range(size))


def _ols_slope_intercept(
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> tuple[float, float] | None:
    """Centered simple regression. Returns ``(intercept, slope)`` on the raw axis."""

    count = len(x_values)
    if count == 0 or len(y_values) != count:
        raise ValueError("regression inputs must be non-empty and aligned")
    mean_x = math.fsum(x_values) / count
    mean_y = math.fsum(y_values) / count
    sxx = 0.0
    sxy = 0.0
    for x_value, y_value in zip(x_values, y_values, strict=True):
        dx = x_value - mean_x
        sxx += dx * dx
        sxy += dx * (y_value - mean_y)
    if sxx <= 0.0:
        return None
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    if not math.isfinite(intercept) or not math.isfinite(slope):
        return None
    return intercept, slope


def _ols_origin(features: Sequence[float], y_values: Sequence[float]) -> float | None:
    """Scale a single feature through the origin."""

    numer = 0.0
    denom = 0.0
    for feature, y_value in zip(features, y_values, strict=True):
        numer += y_value * feature
        denom += feature * feature
    if denom <= 0.0:
        return None
    scale = numer / denom
    if not math.isfinite(scale):
        return None
    return scale


def _polynomial(task: VisibleTask, degree: int) -> tuple[float, ...] | None:
    """Least squares of ``y`` on powers of the unit-interval abscissa."""

    columns = range(degree + 1)
    features = [
        [unit_interval(x_value, task.window_lo, task.window_hi) ** power for power in columns]
        for x_value in task.x_train
    ]
    gram = [[0.0 for _ in columns] for _ in columns]
    rhs = [0.0 for _ in columns]
    for row, y_value in zip(features, task.y_train, strict=True):
        for left in columns:
            rhs[left] += row[left] * y_value
            for right in columns:
                gram[left][right] += row[left] * row[right]
    return solve_linear_system(gram, rhs)


def _harmonic(task: VisibleTask) -> tuple[float, ...] | None:
    """Least squares ``a + b sin + c cos`` at the frozen harmonic frequency."""

    rows: list[tuple[float, float, float]] = []
    for x_value in task.x_train:
        unit = unit_interval(x_value, task.window_lo, task.window_hi)
        angle = 2.0 * math.pi * HARMONIC_CYCLES * unit
        rows.append((1.0, math.sin(angle), math.cos(angle)))
    gram = [[0.0, 0.0, 0.0] for _ in range(3)]
    rhs = [0.0, 0.0, 0.0]
    for row, y_value in zip(rows, task.y_train, strict=True):
        for left in range(3):
            rhs[left] += row[left] * y_value
            for right in range(3):
                gram[left][right] += row[left] * row[right]
    return solve_linear_system(gram, rhs)


def _shape_scale(task: VisibleTask, family: str) -> float | None:
    """Origin scale for a negative-control shape with one free amplitude."""

    features = [
        predict_one(family, (1.0,), x_value, task.window_lo, task.window_hi)
        for x_value in task.x_train
    ]
    return _ols_origin(features, task.y_train)


def _fit_params(
    family: str,
    task: VisibleTask,
    exponent: float | None = None,
) -> tuple[float, ...] | None:
    """Train-only parameter estimate. ``None`` when the design is singular."""

    if family == "reciprocal":
        scale = _ols_origin([1.0 / x_value for x_value in task.x_train], task.y_train)
        return None if scale is None else (scale,)
    if family == "inverse_sqrt":
        scale = _ols_origin([1.0 / math.sqrt(x_value) for x_value in task.x_train], task.y_train)
        return None if scale is None else (scale,)
    if family == "power":
        if exponent is None:
            raise ValueError("power fits require an exponent")
        features = [math.pow(x_value, exponent) for x_value in task.x_train]
        scale = _ols_origin(features, task.y_train)
        return None if scale is None else (exponent, scale)
    if family == "linear":
        fitted = _ols_slope_intercept(task.x_train, task.y_train)
        return None if fitted is None else fitted
    if family == "log":
        fitted = _ols_slope_intercept(
            [math.log(x_value) for x_value in task.x_train],
            task.y_train,
        )
        return None if fitted is None else fitted
    if family == "quadratic":
        return _polynomial(task, 2)
    if family == "cubic":
        return _polynomial(task, 3)
    if family == "harmonic":
        return _harmonic(task)
    if family in NEGATIVE_CONTROLS:
        scale = _shape_scale(task, family)
        return None if scale is None else (scale,)
    raise ValueError(f"unknown family: {family}")


def _package(family: str, params: tuple[float, ...], task: VisibleTask) -> Fit:
    gate_prediction = predict(family, params, task.x_gate, task.window_lo, task.window_hi)
    test_prediction = predict(family, params, task.x_test, task.window_lo, task.window_hi)
    return Fit(
        family=family,
        params=params,
        gate_error=mean_relative_error(gate_prediction, task.y_gate),
        test_prediction=test_prediction,
    )


def fit_family(family: str, task: VisibleTask) -> tuple[Fit, ...]:
    """Candidates of one family, in frozen within-family order.

    A singular design is returned with a non-finite gate error so the search
    still spends the candidate and cannot accept it.
    """

    exponents: tuple[float | None, ...]
    if family == "power":
        exponents = POWER_EXPONENTS
    else:
        exponents = (None,)
    fits: list[Fit] = []
    for exponent in exponents:
        params = _fit_params(family, task, exponent)
        if params is None:
            fits.append(Fit(family, (), math.inf, ()))
            continue
        fits.append(_package(family, params, task))
    return tuple(fits)
