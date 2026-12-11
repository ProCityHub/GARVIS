"""Pure calibration metrics for the strategy-reliability harness.

Definitions used here are fixed by the preregistration:

* Brier score is the mean squared error of a probability forecast. Rows whose
  forecast is None are excluded and counted. If every forecast is undefined,
  the score is None, not 0.0.
* Murphy decomposition is computed on 10 equal-mass bins (or fewer when the
  defined sample is smaller). For binary outcomes,

      Brier = reliability - resolution + uncertainty
              + within-bin forecast variance
              - 2 * within-bin covariance(forecast, outcome).

  The covariance term is zero when every forecast inside a bin is constant.
  ``uncertainty`` is the Bernoulli variance of the pooled outcome mean.
* ECE is the equal-mass expected calibration error on those same bins.
* Reliability slope and intercept come from the logistic recalibration
  logit(P(Y=1)) = a + b logit(forecast). The slope test is H0: b = 1.
* Bootstrap intervals are percentile intervals (Hyndman-Fan type 7) from
  10,000 resamples of the mean, at a fixed seed.
* The H2 instrument for a constant forecast is a two-sided ECE z-test at
  alpha = 0.05. Endpoint forecasts 0 and 1 have a null variance of 0, so
  the z statistic is undefined and an exact endpoint test is used instead.

Nothing in this module reads episodes or imports runtime lattice code.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 32_032_004
DEFAULT_ECE_BINS = 10
DEFAULT_ALPHA = 0.05
DEFAULT_POWER_TARGET = 0.80
PRIMARY_H2_TRUE_P = 0.70
PRIMARY_H2_FORECAST = 0.80
BOOK_ORACLE_FLOOR = 0.0353
_LOGIT_CLIP = 1e-6
_CONSTANT_TOLERANCE = 1e-12
_POWER_N_CAP = 20_000


def count_undefined(forecasts: Sequence[float | None]) -> int:
    """Count forecasts that are None. A count of zero is a real zero."""

    return sum(1 for forecast in forecasts if forecast is None)


def partition_defined(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
) -> tuple[list[float], list[int], int]:
    """Drop undefined forecasts and return (forecasts, outcomes, undefined count)."""

    if len(forecasts) != len(outcomes):
        raise ValueError("forecasts and outcomes must have the same length")
    defined_forecasts: list[float] = []
    defined_outcomes: list[int] = []
    undefined = 0
    for forecast, outcome in zip(forecasts, outcomes, strict=True):
        if outcome not in (0, 1):
            raise ValueError("outcomes must be 0 or 1")
        if forecast is None:
            undefined += 1
            continue
        if isinstance(forecast, bool) or not isinstance(forecast, (int, float)):
            raise TypeError("forecasts must be real numbers or None")
        numeric = float(forecast)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
            raise ValueError("defined forecasts must lie in [0, 1]")
        defined_forecasts.append(numeric)
        defined_outcomes.append(int(outcome))
    return defined_forecasts, defined_outcomes, undefined


def brier_score(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
) -> float | None:
    """Mean squared error on defined rows. None when no row is defined."""

    defined_forecasts, defined_outcomes, _undefined = partition_defined(forecasts, outcomes)
    if not defined_forecasts:
        return None
    total = 0.0
    for forecast, outcome in zip(defined_forecasts, defined_outcomes, strict=True):
        error = forecast - outcome
        total += error * error
    return total / len(defined_forecasts)


def _equal_mass_groups(count: int, n_bins: int) -> list[tuple[int, int]]:
    if count <= 0:
        return []
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    bins = min(n_bins, count)
    base, extra = divmod(count, bins)
    groups: list[tuple[int, int]] = []
    start = 0
    for index in range(bins):
        size = base + (1 if index < extra else 0)
        groups.append((start, start + size))
        start += size
    return groups


def _sorted_defined(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
) -> tuple[list[float], list[int], int]:
    defined_forecasts, defined_outcomes, undefined = partition_defined(forecasts, outcomes)
    order = sorted(
        range(len(defined_forecasts)),
        key=lambda index: (defined_forecasts[index], index),
    )
    sorted_forecasts = [defined_forecasts[index] for index in order]
    sorted_outcomes = [defined_outcomes[index] for index in order]
    return sorted_forecasts, sorted_outcomes, undefined


def expected_calibration_error(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
    n_bins: int = DEFAULT_ECE_BINS,
) -> float | None:
    """Equal-mass ECE. None when every forecast is undefined."""

    sorted_forecasts, sorted_outcomes, _undefined = _sorted_defined(forecasts, outcomes)
    count = len(sorted_forecasts)
    if count == 0:
        return None
    total = 0.0
    for start, stop in _equal_mass_groups(count, n_bins):
        width = stop - start
        mean_forecast = sum(sorted_forecasts[start:stop]) / width
        mean_outcome = sum(sorted_outcomes[start:stop]) / width
        total += (width / count) * abs(mean_outcome - mean_forecast)
    return total


def murphy_decomposition(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Murphy decomposition on equal-mass bins, plus the within-bin term.

    The identity

        brier = reliability - resolution + uncertainty
                + within_bin_forecast_variance
                - 2 * within_bin_covariance

    holds for binary outcomes when reliability uses the bin-mean forecast.
    ``within_bin_covariance`` is the average of
    ``(forecast - bin mean forecast) * (outcome - bin mean outcome)``.
    It is zero when forecasts do not vary inside a bin. When no forecast is
    defined, every component is None and the identity is not declared.
    """

    sorted_forecasts, sorted_outcomes, undefined = _sorted_defined(forecasts, outcomes)
    count = len(sorted_forecasts)
    empty: dict[str, Any] = {
        "brier": None,
        "reliability": None,
        "resolution": None,
        "uncertainty": None,
        "within_bin_forecast_variance": None,
        "within_bin_covariance": None,
        "n": 0,
        "n_bins": 0,
        "undefined_count": undefined,
        "identity_gap": None,
    }
    if count == 0:
        return empty

    outcome_mean = sum(sorted_outcomes) / count
    reliability = 0.0
    resolution = 0.0
    within = 0.0
    covariance = 0.0
    squared_error = 0.0
    used_bins = 0
    for start, stop in _equal_mass_groups(count, n_bins):
        used_bins += 1
        width = stop - start
        bin_forecasts = sorted_forecasts[start:stop]
        bin_outcomes = sorted_outcomes[start:stop]
        mean_forecast = sum(bin_forecasts) / width
        mean_outcome = sum(bin_outcomes) / width
        weight = width / count
        reliability += weight * (mean_forecast - mean_outcome) ** 2
        resolution += weight * (mean_outcome - outcome_mean) ** 2
        for forecast, outcome in zip(bin_forecasts, bin_outcomes, strict=True):
            forecast_dev = forecast - mean_forecast
            outcome_dev = outcome - mean_outcome
            within += (forecast_dev * forecast_dev) / count
            covariance += (forecast_dev * outcome_dev) / count
            error = forecast - outcome
            squared_error += (error * error) / count

    uncertainty = outcome_mean * (1.0 - outcome_mean)
    reconstructed = reliability - resolution + uncertainty + within - 2.0 * covariance
    return {
        "brier": squared_error,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "within_bin_forecast_variance": within,
        "within_bin_covariance": covariance,
        "n": count,
        "n_bins": used_bins,
        "undefined_count": undefined,
        "identity_gap": squared_error - reconstructed,
    }


def _logit(probability: float) -> float:
    clipped = min(1.0 - _LOGIT_CLIP, max(_LOGIT_CLIP, probability))
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(eta: float) -> float:
    if eta >= 0.0:
        return 1.0 / (1.0 + math.exp(-eta))
    exponential = math.exp(eta)
    return exponential / (1.0 + exponential)


def _standard_normal_cdf(z_stat: float) -> float:
    return 0.5 * (1.0 + math.erf(z_stat / math.sqrt(2.0)))


def _standard_normal_ppf(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie in (0, 1)")
    low = -12.0
    high = 12.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if _standard_normal_cdf(mid) < probability:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def reliability_slope_intercept(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
) -> dict[str, Any]:
    """Logistic recalibration intercept and slope.

    The fit is undefined when fewer than two defined rows are present, when
    the logit of the forecast has no variation, or when the weighted design
    matrix is singular. Undefined components are None, not 0.0.
    """

    defined_forecasts, defined_outcomes, undefined = partition_defined(forecasts, outcomes)
    blank: dict[str, Any] = {
        "intercept": None,
        "slope": None,
        "slope_standard_error": None,
        "slope_z": None,
        "slope_p_value": None,
        "n": len(defined_forecasts),
        "undefined_count": undefined,
        "converged": None,
    }
    if len(defined_forecasts) < 2:
        return blank

    covariates = [_logit(forecast) for forecast in defined_forecasts]
    covariate_mean = sum(covariates) / len(covariates)
    covariate_variance = sum((value - covariate_mean) ** 2 for value in covariates) / len(
        covariates
    )
    if covariate_variance <= _CONSTANT_TOLERANCE:
        return blank

    # Neutral start. A slope of 1 makes logit(0) and logit(1) saturate, and
    # the first Newton step from that point can be unbounded.
    intercept = 0.0
    slope = 0.0
    converged = False
    hessian_sum_w = 0.0
    hessian_det = 0.0
    for _ in range(80):
        sum_w = 0.0
        sum_wx = 0.0
        sum_wxx = 0.0
        grad_intercept = 0.0
        grad_slope = 0.0
        for covariate, outcome in zip(covariates, defined_outcomes, strict=True):
            eta = intercept + slope * covariate
            probability = min(1.0 - 1e-12, max(1e-12, _sigmoid(eta)))
            weight = probability * (1.0 - probability)
            sum_w += weight
            sum_wx += weight * covariate
            sum_wxx += weight * covariate * covariate
            residual = outcome - probability
            grad_intercept += residual
            grad_slope += residual * covariate
        hessian_det = sum_w * sum_wxx - sum_wx * sum_wx
        hessian_sum_w = sum_w
        if hessian_det <= 1e-14 or sum_w <= 0.0:
            return blank
        step_intercept = (grad_intercept * sum_wxx - grad_slope * sum_wx) / hessian_det
        step_slope = (sum_w * grad_slope - sum_wx * grad_intercept) / hessian_det
        largest = max(abs(step_intercept), abs(step_slope), 1.0)
        scale = 1.0 / largest
        intercept += scale * step_intercept
        slope += scale * step_slope
        if abs(intercept) > 20.0 or abs(slope) > 20.0:
            return blank
        if abs(scale * step_intercept) < 1e-12 and abs(scale * step_slope) < 1e-12:
            converged = True
            break
    if not converged:
        return blank

    slope_variance = hessian_sum_w / hessian_det
    if slope_variance <= 0.0:
        return blank
    slope_se = math.sqrt(slope_variance)
    slope_z = (slope - 1.0) / slope_se
    slope_p = min(1.0, 2.0 * (1.0 - _standard_normal_cdf(abs(slope_z))))
    return {
        "intercept": intercept,
        "slope": slope,
        "slope_standard_error": slope_se,
        "slope_z": slope_z,
        "slope_p_value": slope_p,
        "n": len(defined_forecasts),
        "undefined_count": undefined,
        "converged": converged,
    }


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


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Percentile bootstrap 95% CI for the mean.

    An empty sample leaves the mean and both limits None. ``excludes_zero``
    is then None rather than False, because no interval was formed.
    """

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    data = [float(value) for value in values]
    count = len(data)
    if count == 0:
        return {
            "n": 0,
            "n_resamples": n_resamples,
            "seed": seed,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "excludes_zero": None,
        }
    point = sum(data) / count
    generator = random.Random(seed)
    replicates = [sum(generator.choices(data, k=count)) / count for _ in range(n_resamples)]
    replicates.sort()
    low = _percentile_type7(replicates, 0.025)
    high = _percentile_type7(replicates, 0.975)
    return {
        "n": count,
        "n_resamples": n_resamples,
        "seed": seed,
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(high < 0.0 or low > 0.0),
    }


def _is_constant(values: Sequence[float]) -> bool:
    if not values:
        return True
    first = values[0]
    return all(
        math.isclose(value, first, rel_tol=0.0, abs_tol=_CONSTANT_TOLERANCE) for value in values
    )


def ece_z_rejects(
    successes: int, trials: int, forecast: float, alpha: float = DEFAULT_ALPHA
) -> bool:
    """Return whether the preregistered ECE test rejects at this aggregate.

    For a forecast strictly inside (0, 1) the test is the two-sided z-test of
    H0: E[Y] = forecast, using the null standard error. Rejection is strict:
    the statistic must exceed the normal critical value, matching p < alpha.

    For a forecast of exactly 0 or 1 the null variance is 0, so the z
    statistic is undefined. The exact endpoint rule rejects when any outcome
    disagrees with that endpoint.
    """

    if isinstance(trials, bool) or not isinstance(trials, int) or trials <= 0:
        raise ValueError("trials must be a positive integer")
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise TypeError("successes must be an integer")
    if successes < 0 or successes > trials:
        raise ValueError("successes must lie between 0 and trials")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if forecast == 0.0:
        return successes != 0
    if forecast == 1.0:
        return successes != trials
    if not 0.0 < forecast < 1.0:
        raise ValueError("forecast must lie in [0, 1]")
    standard_error = math.sqrt(forecast * (1.0 - forecast) / trials)
    z_stat = abs((successes / trials) - forecast) / standard_error
    return z_stat > _standard_normal_ppf(1.0 - alpha / 2.0)


def _ece_z_pvalue(
    successes: int, trials: int, forecast: float
) -> tuple[float | None, float | None]:
    """Return (z, p_value). z is None at the endpoints, where the SE is 0."""

    if forecast == 0.0 or forecast == 1.0:
        rejected = ece_z_rejects(successes, trials, forecast)
        return None, (0.0 if rejected else 1.0)
    standard_error = math.sqrt(forecast * (1.0 - forecast) / trials)
    z_stat = abs((successes / trials) - forecast) / standard_error
    p_value = min(1.0, 2.0 * (1.0 - _standard_normal_cdf(z_stat)))
    return z_stat, p_value


def h2_miscalibration_test(
    forecasts: Sequence[float | None],
    outcomes: Sequence[int],
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """H2 detection test at the given alpha.

    A constant forecast is judged by the ECE z-test (endpoint rule at 0 or 1).
    A forecast with variation is judged by the reliability-slope test of
    H0: slope = 1, because a single pooled ECE z-test is not the preregistered
    instrument once the forecast is no longer constant. ECE is still reported.

    When the chosen test is undefined, ``reject`` is None. It is not False.
    """

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    defined_forecasts, defined_outcomes, undefined = partition_defined(forecasts, outcomes)
    ece = expected_calibration_error(defined_forecasts, defined_outcomes)
    result: dict[str, Any] = {
        "method": None,
        "ece": ece,
        "p_value": None,
        "reject": None,
        "alpha": alpha,
        "z": None,
        "intercept": None,
        "slope": None,
        "n": len(defined_forecasts),
        "undefined_count": undefined,
    }
    if not defined_forecasts:
        return result

    if _is_constant(defined_forecasts):
        forecast = sum(defined_forecasts) / len(defined_forecasts)
        successes = sum(defined_outcomes)
        trials = len(defined_outcomes)
        z_stat, p_value = _ece_z_pvalue(successes, trials, forecast)
        result.update(
            {
                "method": "ece_z",
                "z": z_stat,
                "p_value": p_value,
                "reject": ece_z_rejects(successes, trials, forecast, alpha),
            }
        )
        return result

    slope_fit = reliability_slope_intercept(defined_forecasts, defined_outcomes)
    result["intercept"] = slope_fit["intercept"]
    result["slope"] = slope_fit["slope"]
    p_value = slope_fit["slope_p_value"]
    result["method"] = "reliability_slope"
    result["p_value"] = p_value
    result["z"] = slope_fit["slope_z"]
    if p_value is None:
        result["reject"] = None
    else:
        result["reject"] = bool(p_value < alpha)
    return result


def _log_binomial_pmf(trials: int, successes: int, probability: float) -> float:
    if probability == 0.0:
        return 0.0 if successes == 0 else -math.inf
    if probability == 1.0:
        return 0.0 if successes == trials else -math.inf
    return (
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        + successes * math.log(probability)
        + (trials - successes) * math.log(1.0 - probability)
    )


def h2_power(
    trials: int,
    true_p: float,
    forecast: float,
    alpha: float = DEFAULT_ALPHA,
) -> float | None:
    """Exact power of the ECE test when Y ~ Bernoulli(true_p) and the forecast is constant.

    Returns None when ``trials`` <= 0. Power is not defaulted to 0.0 for an
    empty sample. Endpoint forecasts use the exact endpoint rejection rule.
    """

    if isinstance(trials, bool) or not isinstance(trials, int):
        raise TypeError("trials must be an integer")
    if trials <= 0:
        return None
    if true_p < 0.0 or true_p > 1.0:
        raise ValueError("true_p must lie in [0, 1]")
    if forecast < 0.0 or forecast > 1.0:
        raise ValueError("forecast must lie in [0, 1]")
    if forecast == 1.0:
        return 1.0 - (true_p**trials)
    if forecast == 0.0:
        return 1.0 - ((1.0 - true_p) ** trials)

    log_weights = [_log_binomial_pmf(trials, k, true_p) for k in range(trials + 1)]
    finite = [weight for weight in log_weights if weight != -math.inf]
    if not finite:
        return None
    max_log = max(finite)
    total = 0.0
    rejected = 0.0
    for successes, log_weight in enumerate(log_weights):
        if log_weight == -math.inf:
            continue
        weight = math.exp(log_weight - max_log)
        total += weight
        if ece_z_rejects(successes, trials, forecast, alpha):
            rejected += weight
    if total == 0.0:
        return None
    return rejected / total


def minimum_n_for_power(
    true_p: float = PRIMARY_H2_TRUE_P,
    forecast: float = PRIMARY_H2_FORECAST,
    power_target: float = DEFAULT_POWER_TARGET,
    alpha: float = DEFAULT_ALPHA,
    n_cap: int = _POWER_N_CAP,
) -> int | None:
    """Smallest N whose ECE-test power is at least ``power_target``.

    Returns None when no such N exists at or below ``n_cap``, including the
    calibrated case forecast == true_p, where power stays at the type I error
    and does not grow to 0.80. None means undefined, not a sample size of 0.
    """

    if not 0.0 < power_target <= 1.0:
        raise ValueError("power_target must lie in (0, 1]")
    if forecast == true_p:
        return None
    if isinstance(n_cap, bool) or not isinstance(n_cap, int) or n_cap <= 0:
        raise ValueError("n_cap must be a positive integer")

    def reaches(sample_size: int) -> bool:
        power = h2_power(sample_size, true_p, forecast, alpha)
        return power is not None and power >= power_target

    if reaches(1):
        return 1
    upper = 1
    while upper < n_cap and not reaches(upper):
        upper = min(n_cap, upper * 2)
    # Discrete power is not monotone, so a miss at the cap does not mean
    # every smaller sample size missed. Scan the unchecked prefix.
    limit = upper if reaches(upper) else upper - 1
    for sample_size in range(1, limit + 1):
        if reaches(sample_size):
            return sample_size
    return None


def population_brier(forecast: float, true_p: float) -> float:
    """Expected Brier score of a constant forecast when Y ~ Bernoulli(true_p)."""

    if not 0.0 <= forecast <= 1.0 or not 0.0 <= true_p <= 1.0:
        raise ValueError("forecast and true_p must lie in [0, 1]")
    return (forecast - true_p) ** 2 + true_p * (1.0 - true_p)


def jensen_oracle_floor(true_p: float) -> float:
    """Irreducible Brier score p(1-p), the oracle's population score."""

    if not 0.0 <= true_p <= 1.0:
        raise ValueError("true_p must lie in [0, 1]")
    return true_p * (1.0 - true_p)


def book_oracle_floor_check(floor: float = BOOK_ORACLE_FLOOR) -> dict[str, Any]:
    """Check the Jensen identity at the manuscript floor, without calibrating 20/20.

    The population identity is E[(f - Y)^2] = (f - p)^2 + p(1 - p) >= p(1 - p).
    The constant 0.0353 is the preregistered floor attached to the book's
    20/20 illustration. Solving p(1-p) = 0.0353 gives the success probabilities
    whose oracle score equals that floor. The Laplace value 21/22 is not one
    of those probabilities, and this check does not mark the illustration
    calibrated. Its status stays HYPOTHESIS_UNDER_TEST.
    """

    if not 0.0 < floor < 0.25:
        raise ValueError("floor must lie in (0, 0.25)")
    discriminant = 1.0 - 4.0 * floor
    root = math.sqrt(discriminant)
    p_high = (1.0 + root) / 2.0
    p_low = (1.0 - root) / 2.0
    identity_holds = True
    for step in range(11):
        forecast = step / 10.0
        if population_brier(forecast, p_high) + 1e-12 < floor:
            identity_holds = False
        if population_brier(forecast, p_low) + 1e-12 < floor:
            identity_holds = False
    equality = abs(population_brier(p_high, p_high) - floor) <= 1e-12
    laplace_value = 21.0 / 22.0
    laplace_population = jensen_oracle_floor(laplace_value)
    return {
        "floor": floor,
        "p_high": p_high,
        "p_low": p_low,
        "identity_holds": identity_holds and equality,
        "laplace_20_of_20": laplace_value,
        "population_brier_if_laplace_value_were_true_p": laplace_population,
        "floor_matches_laplace_population_brier": abs(laplace_population - floor) <= 1e-12,
        "book_20_of_20_status": "HYPOTHESIS_UNDER_TEST",
        "check": "PASS" if identity_holds and equality else "FAIL",
    }
