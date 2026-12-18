"""Preregistered summaries for the dimensional symbolic study.

Undefined rates stay ``None``. They are never filled with zero. Candidate
evaluations and latency are costs. They are not converted into energy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.dimensional_symbolic.tasks import N_BOOTSTRAP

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
    evaluations_to_first_correct: int | None
    generated: int
    pruned: int
    prediction_hash: str
    retained: bool
    tie_count: int
    tie_nrmse_gap: float | None


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def recovery_rate(records: Sequence[TrialRecord]) -> float | None:
    """Exact recoveries over every trial. A miss is not dropped."""

    if not records:
        return None
    return sum(1 for record in records if record.recovered) / len(records)


def retention_rate(records: Sequence[TrialRecord]) -> float | None:
    """Stored predictions over trials. An empty arm is null, not zero."""

    if not records:
        return None
    return sum(1 for record in records if record.retained) / len(records)


def mean_nrmse(records: Sequence[TrialRecord]) -> float | None:
    defined = [record.held_out_nrmse for record in records if record.held_out_nrmse is not None]
    if not defined:
        return None
    return math.fsum(defined) / len(defined)


def mean_prune_fraction(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    total_pruned = sum(record.pruned for record in records)
    total_generated = sum(record.generated for record in records)
    return _rate(total_pruned, total_generated)


def arm_summary(records: Sequence[TrialRecord]) -> dict[str, object]:
    """Recovery, error, and cost for one arm."""

    defined = [record.held_out_nrmse for record in records if record.held_out_nrmse is not None]
    return {
        "n": len(records),
        "recovered": sum(1 for record in records if record.recovered),
        "recovery_rate": recovery_rate(records),
        "retention_rate": retention_rate(records),
        "mean_held_out_nrmse": mean_nrmse(records),
        "undefined_held_out_nrmse": len(records) - len(defined),
        "mean_evaluations": _rate(sum(record.evaluations for record in records), len(records)),
        "prune_fraction": mean_prune_fraction(records),
        "costs": {
            "candidate_evaluations": sum(record.evaluations for record in records),
            "trees_generated": sum(record.generated for record in records),
            "trees_pruned": sum(record.pruned for record in records),
        },
    }


def _aligned(left: TrialRecord, right: TrialRecord) -> None:
    if left.seed != right.seed or left.task_index != right.task_index:
        raise ValueError("paired records are not aligned")


def paired_recovery(left: Sequence[TrialRecord], right: Sequence[TrialRecord]) -> list[float]:
    """``left.recovered - right.recovered`` on trials aligned by seed and task."""

    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        _aligned(first, second)
        differences.append(float(first.recovered) - float(second.recovered))
    return differences


def paired_nrmse(left: Sequence[TrialRecord], right: Sequence[TrialRecord]) -> list[float]:
    """``left - right`` held-out NRMSE where both values are defined."""

    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        _aligned(first, second)
        if first.held_out_nrmse is None or second.held_out_nrmse is None:
            continue
        differences.append(first.held_out_nrmse - second.held_out_nrmse)
    return differences


def paired_evals_when_both_recovered(
    left: Sequence[TrialRecord],
    right: Sequence[TrialRecord],
) -> list[float]:
    """Evaluations-to-first-correct, only on trials both arms recovered."""

    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        _aligned(first, second)
        if not first.recovered or not second.recovered:
            continue
        if (
            first.evaluations_to_first_correct is None
            or second.evaluations_to_first_correct is None
        ):
            continue
        differences.append(
            float(first.evaluations_to_first_correct - second.evaluations_to_first_correct)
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
    resonance_d: float | None,
    resonance_u: float | None,
    rc_d: float | None,
    rc_u: float | None,
) -> str:
    """Affirmative when D beats U on rate and NRMSE, including resonance and RC."""

    if not _ready(recovery) or not _ready(nrmse):
        return LABEL_NO_ESTIMATE
    if resonance_d is None or resonance_u is None or rc_d is None or rc_u is None:
        return LABEL_NO_ESTIMATE
    low = _low(recovery)
    high = _high(nrmse)
    if low is None or high is None:
        return LABEL_NO_ESTIMATE
    if low > 0.0 and high < 0.0 and resonance_d > resonance_u and rc_d > rc_u:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h2(
    recovery_r: Mapping[str, object],
    recovery_s: Mapping[str, object],
    evals_r: Mapping[str, object],
    evals_s: Mapping[str, object],
) -> str:
    """Affirmative when D beats R and S on recovery and on evaluations-to-first-correct."""

    intervals = (recovery_r, recovery_s, evals_r, evals_s)
    if not all(_ready(interval) for interval in intervals):
        return LABEL_NO_ESTIMATE
    lows = (_low(recovery_r), _low(recovery_s))
    highs = (_high(evals_r), _high(evals_s))
    if any(value is None for value in lows + highs):
        return LABEL_NO_ESTIMATE
    if all(value > 0.0 for value in lows if value is not None) and all(
        value < 0.0 for value in highs if value is not None
    ):
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h3(
    recovery_d: float | None,
    recovery_u: float | None,
    retention_d: float | None,
    retention_u: float | None,
) -> str:
    """Affirmative when both arms miss every negative-control trial and keep every row."""

    if recovery_d is None or recovery_u is None or retention_d is None or retention_u is None:
        return LABEL_NO_ESTIMATE
    if recovery_d == 0.0 and recovery_u == 0.0 and retention_d == 1.0 and retention_u == 1.0:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h4(n_seeds: int, n_pass: int | None) -> str:
    """Affirmative when every held-out seed shows a dimensionally valid tie that splits."""

    if n_pass is None or n_seeds < 30:
        return LABEL_NO_ESTIMATE
    if n_pass < 0:
        raise ValueError("pass count must be non-negative")
    if n_pass == n_seeds:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED
