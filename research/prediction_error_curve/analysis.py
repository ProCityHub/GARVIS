"""Pure statistics for the prediction-error curve.

Undefined residuals stay ``None``. They are counted and omitted from every
mean. They are never replaced with ``0.0``. An empty defined set yields a
null score, not ``0.0``.

Theil-Sen slope is the median of pairwise slopes. When the number of slopes
is even, the two central slopes are averaged. The one-sided permutation
p-value is ``(b + 1) / (n_perm + 1)``, where ``b`` counts shuffles whose
slope is less than or equal to the observed slope. Bootstrap intervals are
Hyndman-Fan type 7 percentile intervals.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

AXES: tuple[str, ...] = ("C", "O", "A", "B")
AXIS_CODE: dict[str, int] = {"C": 1, "O": 2, "A": 3, "B": 4}
BASELINES: tuple[str, ...] = ("persistence", "running_mean", "constant")
BASELINE_CODE: dict[str, int] = {"persistence": 1, "running_mean": 2, "constant": 3}
EXCLUSION_REASONS: tuple[str, ...] = (
    "undefined_c",
    "broken_chain",
    "replayed",
    "stale",
    "missing_frozen_predict",
    "incomplete",
    "unbound_predict",
)

N_PERMUTATIONS = 10_000
N_BOOTSTRAP = 10_000
ALPHA = 0.05
POWER_TARGET = 0.80
POWER_REPLICATES = 20
FPR_REPLICATES = 100
BENCHMARK_N = 80
N_GRID: tuple[int, ...] = tuple(range(40, 81, 4))
LEAKAGE_TOLERANCE = 1e-9
MINIMUM_LAST_THIRD = 2

LEARNING_STREAM_SEED = 26_121_301
NONLEARNING_STREAM_SEED = 26_121_302
PERMUTATION_SEED = 26_121_303
BOOTSTRAP_SEED = 26_121_304
POWER_SEED = 26_121_305
FALSE_POSITIVE_SEED = 26_121_306
LEAKAGE_SEED = 26_121_307

OUTCOME_AFFIRMED = "SUPPORTED"
OUTCOME_NEGATIVE = "NOT_SUPPORTED"
OUTCOME_INSUFFICIENT = "INSUFFICIENT_N"

_PERM_CHUNK = 2_500
_BOOT_CHUNK = 2_000
_RESAMPLE_BUDGET_BYTES = 64 * 1024 * 1024


def stream_seed(base: int, n: int, replicate: int, *, learning: bool) -> int:
    """Mix the frozen base, sample size, replicate, and stream kind."""

    kind = 1 if learning else 2
    return base + kind * 1_000_000_000 + n * 1_000_000 + replicate


def permutation_seed(base: int, n: int, replicate: int, axis_code: int) -> int:
    """Fixed permutation seed for one axis of one replicate."""

    return base + n * 1_000_000 + replicate * 100 + axis_code


def bootstrap_seed(base: int, n: int, axis_code: int, contrast: int) -> int:
    """Fixed bootstrap seed for one axis and one contrast."""

    return base + n * 1_000_000 + axis_code * 100 + contrast


def finite_or_none(value: object) -> float | None:
    """Return a finite float, or ``None`` when the input cannot be scored."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def defined_numbers(values: Sequence[float | None]) -> list[float]:
    """Drop nulls. A null is not coerced to zero."""

    defined: list[float] = []
    for value in values:
        number = finite_or_none(value)
        if number is None:
            if value is not None:
                raise ValueError("residuals must be finite floats or None")
            continue
        defined.append(number)
    return defined


def count_undefined(values: Sequence[float | None]) -> int:
    """Count null residuals. Zero means every residual was defined."""

    return sum(1 for value in values if value is None)


def mae(absolute_errors: Sequence[float | None]) -> float | None:
    """Mean of defined absolute errors. ``None`` when none are defined."""

    defined = defined_numbers(absolute_errors)
    if not defined:
        return None
    return sum(defined) / len(defined)


def rmse(residuals: Sequence[float | None]) -> float | None:
    """Root mean square of defined signed residuals. Null when undefined.

    Residuals are scaled by the largest absolute value before squaring so a
    representable root does not overflow the intermediate sum of squares.
    An empty defined set stays null. An all-zero set returns ``0.0``.
    """

    defined = defined_numbers(residuals)
    if not defined:
        return None
    scale = max(abs(value) for value in defined)
    if scale == 0.0:
        return 0.0
    total = sum((value / scale) ** 2 for value in defined)
    return scale * math.sqrt(total / len(defined))


def skill_score(mae_model: float | None, mae_baseline: float | None) -> float | None:
    """``1 - MAE_model / MAE_baseline``. Null when either MAE is null or the baseline is 0."""

    if mae_model is None or mae_baseline is None:
        return None
    if mae_baseline == 0.0:
        return None
    return 1.0 - (mae_model / mae_baseline)


def absolute_error(measured: float | None, frozen: float | None) -> float | None:
    """``|measured - frozen|``, or ``None`` when either side is undefined."""

    left = finite_or_none(measured)
    right = finite_or_none(frozen)
    if left is None or right is None:
        return None
    return abs(left - right)


def signed_residual(measured: float | None, frozen: float | None) -> float | None:
    """``measured - frozen``, or ``None`` when either side is undefined."""

    left = finite_or_none(measured)
    right = finite_or_none(frozen)
    if left is None or right is None:
        return None
    return left - right


def _as_float_array(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("series must be finite")
    return array


def _pair_indices(count: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(count, k=1)


def theil_sen_slope(times: Sequence[float], values: Sequence[float]) -> float | None:
    """Median pairwise slope. ``None`` when fewer than two distinct times exist."""

    if len(times) != len(values):
        raise ValueError("times and values must have the same length")
    if len(times) < 2:
        return None
    x_values = _as_float_array(times)
    y_values = _as_float_array(values)
    left, right = _pair_indices(len(times))
    dx = x_values[right] - x_values[left]
    valid = dx != 0.0
    if not np.any(valid):
        return None
    dy = y_values[right] - y_values[left]
    return float(np.median(dy[valid] / dx[valid]))


def _percentile_type7(sorted_values: Sequence[float], quantile: float) -> float:
    count = len(sorted_values)
    if count == 0:
        raise ValueError("percentile of an empty sample is undefined")
    if count == 1:
        return float(sorted_values[0])
    position = quantile * (count - 1)
    lower = math.floor(position)
    upper = min(lower + 1, count - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _chunk_width(n_pairs: int, requested: int) -> int:
    """Fit a resample chunk to the slope-array budget.

    One row is ``n_pairs`` float64 slopes. If that row alone exceeds the
    budget, raise before any array is allocated. The registered draw count
    is unchanged; only the chunk width shrinks.
    """

    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
        raise ValueError("requested chunk width must be a positive integer")
    if n_pairs < 1:
        return requested
    row_bytes = n_pairs * 8
    if row_bytes > _RESAMPLE_BUDGET_BYTES:
        raise ValueError(
            f"one resample needs {row_bytes} bytes for {n_pairs} pair slopes; "
            f"the budget is {_RESAMPLE_BUDGET_BYTES} bytes"
        )
    fitted = _RESAMPLE_BUDGET_BYTES // row_bytes
    return min(requested, fitted)


def _extreme_limit(n_perm: int) -> int:
    """Largest ``b`` that still satisfies ``(b + 1) / (n_perm + 1) < alpha``."""

    return math.floor(ALPHA * (n_perm + 1) - 1.0 - 1e-12)


def negative_trend(
    times: Sequence[float],
    values: Sequence[float],
    *,
    n_perm: int = N_PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
    exact: bool = True,
) -> dict[str, Any]:
    """One-sided Theil-Sen test for a negative slope.

    ``exact=False`` stops once the affirmative label is impossible. The
    boolean decision matches the full shuffle. The numeric p-value is then
    null because the remaining shuffles were not drawn.
    """

    if isinstance(n_perm, bool) or not isinstance(n_perm, int) or n_perm <= 0:
        raise ValueError("n_perm must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    slope = theil_sen_slope(times, values)
    result: dict[str, Any] = {
        "n": len(values),
        "n_perm": n_perm,
        "seed": seed,
        "slope": slope,
        "p_value": None,
        "extreme": None,
        "rejects": False,
    }
    if slope is None:
        return result
    if not exact and not slope < 0.0:
        return result
    x_values = _as_float_array(times)
    y_values = _as_float_array(values)
    left, right = _pair_indices(len(y_values))
    dx = x_values[right] - x_values[left]
    valid = dx != 0.0
    dx_valid = dx[valid]
    left_valid = left[valid]
    right_valid = right[valid]
    limit = _extreme_limit(n_perm)
    generator = np.random.default_rng(seed)
    extreme = 0
    drawn = 0
    pair_count = int(dx_valid.size)
    while drawn < n_perm:
        width = min(_chunk_width(pair_count, _PERM_CHUNK), n_perm - drawn)
        keys = generator.random((width, y_values.size))
        order = np.argsort(keys, axis=1)
        shuffled = y_values[order]
        slopes = (shuffled[:, right_valid] - shuffled[:, left_valid]) / dx_valid
        medians = np.median(slopes, axis=1)
        extreme += int(np.count_nonzero(medians <= slope))
        drawn += width
        if not exact and extreme > limit:
            result["extreme"] = extreme
            result["rejects"] = False
            return result
    p_value = (extreme + 1) / (n_perm + 1)
    result["extreme"] = extreme
    result["p_value"] = float(p_value)
    result["rejects"] = bool(slope < 0.0 and p_value < ALPHA)
    return result


def bootstrap_slope_ci(
    times: Sequence[float],
    values: Sequence[float],
    *,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Percentile bootstrap interval for the Theil-Sen slope."""

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    empty: dict[str, Any] = {
        "n": len(values),
        "n_resamples": n_resamples,
        "n_defined": 0,
        "seed": seed,
        "slope": None,
        "ci_low": None,
        "ci_high": None,
        "excludes_zero": None,
    }
    slope = theil_sen_slope(times, values)
    if slope is None:
        return empty
    x_values = _as_float_array(times)
    y_values = _as_float_array(values)
    count = int(y_values.size)
    left, right = _pair_indices(count)
    generator = np.random.default_rng(seed)
    medians: list[float] = []
    drawn = 0
    pair_count = count * (count - 1) // 2
    while drawn < n_resamples:
        width = min(_chunk_width(pair_count, _BOOT_CHUNK), n_resamples - drawn)
        chosen = generator.integers(0, count, size=(width, count))
        xb = x_values[chosen]
        yb = y_values[chosen]
        dx = xb[:, right] - xb[:, left]
        dy = yb[:, right] - yb[:, left]
        slopes = np.divide(dy, dx, out=np.full(dy.shape, np.nan, dtype=np.float64), where=dx != 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            chunk = np.nanmedian(slopes, axis=1)
        medians.extend(float(value) for value in chunk if np.isfinite(value))
        drawn += width
    if not medians:
        empty["slope"] = slope
        return empty
    ordered = sorted(medians)
    low = _percentile_type7(ordered, 0.025)
    high = _percentile_type7(ordered, 0.975)
    return {
        "n": count,
        "n_resamples": n_resamples,
        "n_defined": len(ordered),
        "seed": seed,
        "slope": slope,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


def _ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor
        while end + 1 < len(indexed) and indexed[end + 1][1] == indexed[cursor][1]:
            end += 1
        average = 0.5 * ((cursor + 1) + (end + 1))
        for position in range(cursor, end + 1):
            ranks[indexed[position][0]] = average
        cursor = end + 1
    return ranks


def spearman_rho(times: Sequence[float], values: Sequence[float]) -> float | None:
    """Spearman correlation. Null when the length is under 2 or a rank has no variation."""

    if len(times) != len(values):
        raise ValueError("times and values must have the same length")
    if len(times) < 2:
        return None
    x_values = [float(value) for value in times]
    y_values = [float(value) for value in values]
    rx = _ranks(x_values)
    ry = _ranks(y_values)
    count = len(rx)
    mean_x = sum(rx) / count
    mean_y = sum(ry) / count
    covariance = sum((left - mean_x) * (right - mean_y) for left, right in zip(rx, ry, strict=True))
    scale_x = math.sqrt(sum((value - mean_x) ** 2 for value in rx))
    scale_y = math.sqrt(sum((value - mean_y) ** 2 for value in ry))
    if scale_x == 0.0 or scale_y == 0.0:
        return None
    return covariance / (scale_x * scale_y)


def baseline_predictions(measured: Sequence[float]) -> dict[str, list[float | None]]:
    """Persistence, running mean of the strict past, and the first measured value.

    Index 0 has no past, so persistence and the running mean are null there.
    """

    if not measured:
        return {name: [] for name in BASELINES}
    values = [float(value) for value in measured]
    constant = values[0]
    persistence: list[float | None] = [None]
    running: list[float | None] = [None]
    total = 0.0
    for index, value in enumerate(values):
        if index == 0:
            total = value
            continue
        persistence.append(values[index - 1])
        running.append(total / index)
        total += value
    return {
        "persistence": persistence,
        "running_mean": running,
        "constant": [constant for _ in values],
    }


def last_third_bounds(count: int) -> tuple[int, int] | None:
    """Return ``[start, stop)`` for the last ``count // 3`` rows, or null if that is under 2."""

    width = count // 3
    if width < MINIMUM_LAST_THIRD:
        return None
    return count - width, count


def paired_mae_difference_ci(
    model_absolute: Sequence[float],
    baseline_absolute: Sequence[float],
    *,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap CI for ``MAE_baseline - MAE_model`` on paired rows.

    A positive difference means the model absolute error is smaller.
    """

    if len(model_absolute) != len(baseline_absolute):
        raise ValueError("paired series must have the same length")
    empty = np.asarray([], dtype=np.float64)
    model = _as_float_array(model_absolute) if model_absolute else empty
    baseline = _as_float_array(baseline_absolute) if baseline_absolute else empty
    count = int(model.size)
    if count == 0:
        return {
            "n": 0,
            "n_resamples": n_resamples,
            "seed": seed,
            "mae_model": None,
            "mae_baseline": None,
            "difference": None,
            "ci_low": None,
            "ci_high": None,
            "excludes_zero": None,
            "model_lower": None,
        }
    mae_model = float(model.mean())
    mae_baseline = float(baseline.mean())
    difference = mae_baseline - mae_model
    generator = np.random.default_rng(seed)
    chosen = generator.integers(0, count, size=(n_resamples, count))
    diffs = baseline[chosen].mean(axis=1) - model[chosen].mean(axis=1)
    ordered = sorted(float(value) for value in diffs)
    low = _percentile_type7(ordered, 0.025)
    high = _percentile_type7(ordered, 0.975)
    return {
        "n": count,
        "n_resamples": n_resamples,
        "seed": seed,
        "mae_model": mae_model,
        "mae_baseline": mae_baseline,
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
        "model_lower": bool(low > 0.0),
    }


def leakage_check(
    absolute_errors: Sequence[float | None],
    *,
    saw_raw_post: bool,
    tolerance: float = LEAKAGE_TOLERANCE,
) -> dict[str, Any]:
    """Flag a predictor that was allowed to see the measured outcome.

    A copy of the measured values has absolute error at or under the
    tolerance and is marked leaky. A null MAE is not treated as zero and is
    not marked leaky.
    """

    score = mae(absolute_errors)
    leaky = bool(saw_raw_post and score is not None and score <= tolerance)
    return {
        "mae": score,
        "saw_raw_post": saw_raw_post,
        "tolerance": tolerance,
        "leaky": leaky,
        "undefined": count_undefined(absolute_errors),
    }


def h1_outcome(
    axis_tests: Mapping[str, Mapping[str, Any]],
    *,
    n_scored: int,
    minimum_n: int | None,
) -> str:
    """Affirm H1 only when every axis rejects, and only when ``n`` meets ``minimum_n``."""

    if minimum_n is None or n_scored < minimum_n:
        return OUTCOME_INSUFFICIENT
    for axis in AXES:
        test = axis_tests[axis]
        if test.get("rejects") is not True:
            return OUTCOME_NEGATIVE
    return OUTCOME_AFFIRMED


def h2_outcome(
    contrasts: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    n_scored: int,
    minimum_n: int | None,
) -> str:
    """Affirm H2 when persistence and the running mean lose on every axis."""

    if minimum_n is None or n_scored < minimum_n or last_third_bounds(n_scored) is None:
        return OUTCOME_INSUFFICIENT
    for baseline in ("persistence", "running_mean"):
        for axis in AXES:
            block = contrasts[baseline][axis]
            if block.get("model_lower") is not True:
                return OUTCOME_NEGATIVE
    return OUTCOME_AFFIRMED


def _column(rows: Sequence[Mapping[str, Any]], side: str, axis: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        block = row[side]
        if not isinstance(block, Mapping) or axis not in block:
            raise ValueError(f"row is missing {side}.{axis}")
        number = finite_or_none(block[axis])
        if number is None:
            raise ValueError(f"{side}.{axis} must be a finite float on a scored row")
        values.append(number)
    return values


def evaluate_scored_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum_n: int | None,
    n_perm: int = N_PERMUTATIONS,
    perm_base: int = PERMUTATION_SEED,
    n_boot: int = N_BOOTSTRAP,
    boot_base: int = BOOTSTRAP_SEED,
    replicate: int = 0,
    intervals: bool = True,
    exact: bool = True,
) -> dict[str, Any]:
    """Score one lane. Rows must already be the scored subset, in chain order."""

    ordered = sorted(rows, key=lambda row: int(row["t"]))
    n_scored = len(ordered)
    times = [float(row["t"]) for row in ordered]
    per_axis: dict[str, Any] = {}
    contrasts: dict[str, dict[str, Any]] = {name: {} for name in BASELINES}
    for axis in AXES:
        measured = _column(ordered, "measured", axis)
        frozen = _column(ordered, "frozen", axis)
        pairs = list(zip(measured, frozen, strict=True))
        residuals = [signed_residual(left, right) for left, right in pairs]
        absolutes = [absolute_error(left, right) for left, right in pairs]
        defined_abs = defined_numbers(absolutes)
        trend = negative_trend(
            times,
            defined_abs,
            n_perm=n_perm,
            seed=permutation_seed(perm_base, n_scored, replicate, AXIS_CODE[axis]),
            exact=exact,
        )
        trend["spearman_rho"] = spearman_rho(times, defined_abs)
        if intervals:
            trend["bootstrap"] = bootstrap_slope_ci(
                times,
                defined_abs,
                n_resamples=n_boot,
                seed=bootstrap_seed(boot_base, n_scored, AXIS_CODE[axis], 0),
            )
        else:
            trend["bootstrap"] = None
        forecasts = baseline_predictions(measured)
        window = last_third_bounds(n_scored)
        axis_contrasts: dict[str, Any] = {}
        for baseline in BASELINES:
            paired_model: list[float] = []
            paired_base: list[float] = []
            if window is not None:
                start, stop = window
                for index in range(start, stop):
                    forecast = forecasts[baseline][index]
                    if forecast is None:
                        continue
                    paired_model.append(abs(measured[index] - frozen[index]))
                    paired_base.append(abs(measured[index] - forecast))
            if intervals and paired_model:
                summary = paired_mae_difference_ci(
                    paired_model,
                    paired_base,
                    n_resamples=n_boot,
                    seed=bootstrap_seed(
                        boot_base,
                        n_scored,
                        AXIS_CODE[axis],
                        BASELINE_CODE[baseline],
                    ),
                )
            else:
                model_score = mae(paired_model)
                base_score = mae(paired_base)
                if model_score is None or base_score is None:
                    difference = None
                else:
                    difference = base_score - model_score
                summary = {
                    "n": len(paired_model),
                    "n_resamples": n_boot if intervals else 0,
                    "seed": bootstrap_seed(
                        boot_base, n_scored, AXIS_CODE[axis], BASELINE_CODE[baseline]
                    ),
                    "mae_model": model_score,
                    "mae_baseline": base_score,
                    "difference": difference,
                    "ci_low": None,
                    "ci_high": None,
                    "excludes_zero": None,
                    "model_lower": None,
                }
            summary["skill"] = skill_score(summary["mae_model"], summary["mae_baseline"])
            axis_contrasts[baseline] = summary
            contrasts[baseline][axis] = summary
        per_axis[axis] = {
            "mae": mae(absolutes),
            "rmse": rmse(residuals),
            "undefined": count_undefined(absolutes),
            "trend": trend,
            "baselines": axis_contrasts,
        }
    return {
        "n": n_scored,
        "pooled": False,
        "axes": per_axis,
        "h1": h1_outcome(
            {axis: per_axis[axis]["trend"] for axis in AXES},
            n_scored=n_scored,
            minimum_n=minimum_n,
        ),
        "h2": h2_outcome(contrasts, n_scored=n_scored, minimum_n=minimum_n),
    }


def joint_h1_rejects(
    times: Sequence[float],
    series: Mapping[str, Sequence[float]],
    *,
    n: int,
    replicate: int,
    n_perm: int = N_PERMUTATIONS,
    perm_base: int = PERMUTATION_SEED,
) -> bool:
    """Return whether C and every axis meet the H1 rule. Axes stop at the first miss."""

    for axis in AXES:
        test = negative_trend(
            times,
            series[axis],
            n_perm=n_perm,
            seed=permutation_seed(perm_base, n, replicate, AXIS_CODE[axis]),
            exact=False,
        )
        if test["rejects"] is not True:
            return False
    return True


def exclusion_counts(reasons: Sequence[str | None]) -> dict[str, int]:
    """Count exclusion reasons. Unknown reasons are kept. Null reasons are scored rows."""

    counts = {reason: 0 for reason in EXCLUSION_REASONS}
    for reason in reasons:
        if reason is None:
            continue
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def json_ready(value: Any) -> Any:
    """Convert NumPy scalars so the report is plain JSON."""

    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite numbers are not written into the report")
        return number
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite numbers are not written into the report")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported report value {type(value)!r}")
