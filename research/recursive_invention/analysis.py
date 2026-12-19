"""Preregistered summaries for the recursive invention experiment.

Undefined rates stay ``None``. They are never filled with zero. Candidate
evaluations and latency are costs. They are not converted into energy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.recursive_invention.tasks import FALSE_VERIFY_MAX, N_BOOTSTRAP

LABEL_VERIFIED = "VERIFIED"
LABEL_NOT_SUPPORTED = "NOT_SUPPORTED"
LABEL_NO_ESTIMATE = "NO_RESONANT_ESTIMATE"


class TrialRecord(NamedTuple):
    """One arm on one seeded task, after the prediction digest was fixed."""

    arm: str
    seed: int
    task_index: int
    task_id: str
    recovered: bool
    canonical: str
    coefficient: float | None
    train_mse: float | None
    held_out_nrmse: float | None
    evaluations: int
    evaluations_to_recovery: int
    prediction_hash: str
    verified_fit: bool
    false_verification: bool
    schedule: tuple[int, ...]
    hash_before_unseal: bool


def recovery_rate(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(1 for record in records if record.recovered) / len(records)


def false_verification_rate(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(1 for record in records if record.false_verification) / len(records)


def mean_nrmse(records: Sequence[TrialRecord]) -> float | None:
    defined = [record.held_out_nrmse for record in records if record.held_out_nrmse is not None]
    if not defined:
        return None
    return math.fsum(defined) / len(defined)


def median_evaluations_to_recovery(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    values = sorted(record.evaluations_to_recovery for record in records)
    mid = len(values) // 2
    if len(values) % 2:
        return float(values[mid])
    return 0.5 * (values[mid - 1] + values[mid])


def mean_evaluations(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(record.evaluations for record in records) / len(records)


def arm_summary(records: Sequence[TrialRecord]) -> dict[str, object]:
    defined = [record.held_out_nrmse for record in records if record.held_out_nrmse is not None]
    return {
        "n": len(records),
        "recovered": sum(1 for record in records if record.recovered),
        "recovery_rate": recovery_rate(records),
        "false_verification_rate": false_verification_rate(records),
        "mean_held_out_nrmse": mean_nrmse(records),
        "undefined_held_out_nrmse": len(records) - len(defined),
        "median_evaluations_to_recovery": median_evaluations_to_recovery(records),
        "mean_evaluations": mean_evaluations(records),
        "costs": {
            "candidate_evaluations": sum(record.evaluations for record in records),
        },
    }


def _aligned(left: TrialRecord, right: TrialRecord) -> None:
    if left.seed != right.seed or left.task_index != right.task_index:
        raise ValueError("paired records are not aligned")


def paired_recovery(left: Sequence[TrialRecord], right: Sequence[TrialRecord]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        _aligned(first, second)
        differences.append(float(first.recovered) - float(second.recovered))
    return differences


def paired_nrmse(left: Sequence[TrialRecord], right: Sequence[TrialRecord]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        _aligned(first, second)
        if first.held_out_nrmse is None or second.held_out_nrmse is None:
            continue
        differences.append(first.held_out_nrmse - second.held_out_nrmse)
    return differences


def paired_evals(left: Sequence[TrialRecord], right: Sequence[TrialRecord]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        _aligned(first, second)
        differences.append(
            float(first.evaluations_to_recovery) - float(second.evaluations_to_recovery)
        )
    return differences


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
    n_resamples: int = N_BOOTSTRAP,
    *,
    seed: int,
) -> dict[str, object]:
    """Percentile bootstrap 95% interval for the mean. Empty input stays null."""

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
    point = math.fsum(data) / count
    generator = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(count):
            total += data[generator.randrange(count)]
        replicates.append(total / count)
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


def _ready(interval: Mapping[str, object]) -> bool:
    return all(isinstance(interval.get(key), float) for key in ("mean", "ci_low", "ci_high"))


def _low(interval: Mapping[str, object]) -> float | None:
    value = interval.get("ci_low")
    if isinstance(value, float):
        return value
    return None


def _high(interval: Mapping[str, object]) -> float | None:
    value = interval.get("ci_high")
    if isinstance(value, float):
        return value
    return None


def outcome_h1(
    recovery: Mapping[str, object],
    nrmse: Mapping[str, object],
    evals: Mapping[str, object],
    recovery_s: Mapping[str, object],
) -> str:
    """Affirmative when reuse beats scratch and the shuffled library."""

    if not _ready(evals) or not _ready(recovery_s):
        return LABEL_NO_ESTIMATE
    recovery_ready = _ready(recovery)
    nrmse_ready = _ready(nrmse)
    if not recovery_ready and not nrmse_ready:
        return LABEL_NO_ESTIMATE
    recovery_low = _low(recovery)
    nrmse_high = _high(nrmse)
    recovery_win = recovery_ready and recovery_low is not None and recovery_low > 0.0
    nrmse_win = nrmse_ready and nrmse_high is not None and nrmse_high < 0.0
    eval_high = _high(evals)
    s_low = _low(recovery_s)
    if eval_high is None or s_low is None:
        return LABEL_NO_ESTIMATE
    if (recovery_win or nrmse_win) and eval_high < 0.0 and s_low > 0.0:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h2(
    c5_false_rate: float | None,
    c6_false_rate: float | None,
) -> str:
    if c5_false_rate is None or c6_false_rate is None:
        return LABEL_NO_ESTIMATE
    if c5_false_rate <= FALSE_VERIFY_MAX and c6_false_rate <= FALSE_VERIFY_MAX:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h3(
    recovery_intervals: Sequence[Mapping[str, object]],
    eval_intervals: Sequence[Mapping[str, object]],
) -> str:
    """Affirmative only when Fib beats every matched-cap control on both metrics."""

    if len(recovery_intervals) != 4 or len(eval_intervals) != 4:
        return LABEL_NO_ESTIMATE
    if not all(_ready(interval) for interval in (*recovery_intervals, *eval_intervals)):
        return LABEL_NO_ESTIMATE
    recovery_lows = [_low(interval) for interval in recovery_intervals]
    eval_highs = [_high(interval) for interval in eval_intervals]
    if any(value is None for value in recovery_lows + eval_highs):
        return LABEL_NO_ESTIMATE
    if all(value > 0.0 for value in recovery_lows if value is not None) and all(
        value < 0.0 for value in eval_highs if value is not None
    ):
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED
