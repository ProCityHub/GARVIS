"""Preregistered summaries for the independent generalization study.

Undefined rates stay ``None``. They are never filled with zero. Candidate
evaluations and latency are costs. They are not converted into energy.
Primary inference is at the independent family level.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.independent_generalization.tasks import N_BOOTSTRAP, SELECTIVE_NRMSE

LABEL_PASS = "PASS"
LABEL_FAIL = "FAIL"
LABEL_TRANSFER_MISS = "NOT_SUPPORTED"
LABEL_NO_ESTIMATE = "NO_RESONANT_ESTIMATE"


class TrialRecord(NamedTuple):
    """One arm on one seeded locked family, after the prediction digest."""

    arm: str
    seed: int
    task_index: int
    task_id: str
    role: str
    monomial: bool
    abstained: bool
    selective: bool
    held_out_nrmse: float | None
    evaluations: int
    wall_clock_ms: float
    prediction_hash: str
    unsuccessful: bool


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def selective_accuracy(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(1 for record in records if record.selective) / len(records)


def coverage(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(1 for record in records if not record.abstained) / len(records)


def abstention_rate(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(1 for record in records if record.abstained) / len(records)


def false_prediction_rate(records: Sequence[TrialRecord]) -> float | None:
    return coverage(records)


def _percentile_type7(sorted_values: Sequence[float], quantile: float) -> float:
    count = len(sorted_values)
    if count == 0:
        raise ValueError("percentile of an empty sample is undefined")
    if count == 1:
        return sorted_values[0]
    position = quantile * (count - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    return _percentile_type7(sorted(values), quantile)


def error_distribution(records: Sequence[TrialRecord]) -> dict[str, float | None]:
    defined = [
        record.held_out_nrmse
        for record in records
        if (not record.abstained) and record.held_out_nrmse is not None
    ]
    if not defined:
        return {"n": 0, "median": None, "iqr": None, "p90": None, "max": None}
    ordered = sorted(defined)
    q1 = _percentile_type7(ordered, 0.25)
    q3 = _percentile_type7(ordered, 0.75)
    return {
        "n": len(ordered),
        "median": _percentile_type7(ordered, 0.50),
        "iqr": q3 - q1,
        "p90": _percentile_type7(ordered, 0.90),
        "max": ordered[-1],
    }


def latency_summary(records: Sequence[TrialRecord]) -> dict[str, float | None]:
    values = [record.wall_clock_ms for record in records]
    return {
        "median_wall_clock_ms": percentile(values, 0.50),
        "p90_wall_clock_ms": percentile(values, 0.90),
    }


def wasted_summary(records: Sequence[TrialRecord], budget: int) -> dict[str, float | None]:
    if not records:
        return {
            "wasted_evals": None,
            "wasted_wall_ms": None,
            "unsuccessful_budget_fraction": None,
        }
    wasted = [record for record in records if record.unsuccessful]
    wasted_evals = sum(record.evaluations for record in wasted)
    total_evals = sum(record.evaluations for record in records)
    return {
        "wasted_evals": float(wasted_evals),
        "wasted_wall_ms": math.fsum(record.wall_clock_ms for record in wasted),
        "unsuccessful_budget_fraction": _rate(wasted_evals, max(total_evals, 1)),
        "budget_cap": float(budget),
    }


def family_means(
    records: Sequence[TrialRecord],
    *,
    value: str,
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for record in records:
        if value == "selective":
            grouped.setdefault(record.task_id, []).append(1.0 if record.selective else 0.0)
        elif value == "wasted_evals":
            grouped.setdefault(record.task_id, []).append(
                float(record.evaluations if record.unsuccessful else 0)
            )
        else:
            raise ValueError(value)
    return {task_id: math.fsum(items) / len(items) for task_id, items in grouped.items()}


def paired_family_diffs(
    left: Sequence[TrialRecord],
    right: Sequence[TrialRecord],
    *,
    value: str,
) -> list[float]:
    left_means = family_means(left, value=value)
    right_means = family_means(right, value=value)
    keys = sorted(set(left_means) & set(right_means))
    return [left_means[key] - right_means[key] for key in keys]


def paired_trial_diffs(
    left: Sequence[TrialRecord],
    right: Sequence[TrialRecord],
    *,
    value: str,
) -> list[float]:
    if len(left) != len(right):
        raise ValueError("paired arms must contain the same trials")
    diffs: list[float] = []
    for first, second in zip(left, right, strict=True):
        if first.seed != second.seed or first.task_index != second.task_index:
            raise ValueError("paired records are not aligned")
        if value == "selective":
            diffs.append(float(first.selective) - float(second.selective))
        elif value == "wasted_evals":
            diffs.append(
                float(first.evaluations if first.unsuccessful else 0)
                - float(second.evaluations if second.unsuccessful else 0)
            )
        else:
            raise ValueError(value)
    return diffs


def bootstrap_mean_ci(values: Sequence[float], *, seed: int) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(N_BOOTSTRAP):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(math.fsum(sample) / n)
    means.sort()
    return {
        "mean": math.fsum(values) / n,
        "ci_low": _percentile_type7(means, 0.025),
        "ci_high": _percentile_type7(means, 0.975),
        "n": n,
    }


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict[str, float | int | None]:
    """Exact two-sided Wilcoxon signed-rank test on nonzero paired diffs."""

    nonzero = [value for value in diffs if value != 0.0]
    n = len(nonzero)
    if n == 0:
        return {"n": 0, "w_plus": None, "p_two_sided": None}
    order = sorted(range(n), key=lambda i: abs(nonzero[i]))
    ranks = [0.0] * n
    cursor = 0
    while cursor < n:
        end = cursor
        while end + 1 < n and abs(nonzero[order[end + 1]]) == abs(nonzero[order[cursor]]):
            end += 1
        average = (cursor + 1 + end + 1) / 2.0
        for index in range(cursor, end + 1):
            ranks[order[index]] = average
        cursor = end + 1
    w_plus = math.fsum(rank for rank, value in zip(ranks, nonzero, strict=True) if value > 0.0)
    total = n * (n + 1) / 2.0
    # Exact two-sided p by enumerating sign assignments when n is small.
    if n <= 16:
        observed = min(w_plus, total - w_plus)
        count = 0
        extreme = 0
        for mask in range(1 << n):
            stat = 0.0
            for index in range(n):
                if mask & (1 << index):
                    stat += ranks[index]
            count += 1
            if min(stat, total - stat) <= observed + 1e-12:
                extreme += 1
        p_value = extreme / count
    else:
        mean = total / 2.0
        variance = n * (n + 1) * (2 * n + 1) / 24.0
        z = (w_plus - mean) / math.sqrt(variance)
        p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return {"n": n, "w_plus": w_plus, "p_two_sided": p_value}


def contrast_block(
    left: Sequence[TrialRecord],
    right: Sequence[TrialRecord],
    *,
    value: str,
    cluster_seed: int,
    naive_seed: int,
) -> dict[str, object]:
    family = paired_family_diffs(left, right, value=value)
    trial = paired_trial_diffs(left, right, value=value)
    return {
        "cluster_adjusted": bootstrap_mean_ci(family, seed=cluster_seed),
        "naive_trial_level": bootstrap_mean_ci(trial, seed=naive_seed),
        "wilcoxon_family": wilcoxon_signed_rank(family),
        "n_families": len(family),
        "n_trials": len(trial),
    }


def outcome_h1(
    knn_cluster: Mapping[str, float | None],
    dim_nonmono: float | None,
    ridge_nonmono: float | None,
) -> str:
    low = knn_cluster.get("ci_low")
    if low is None or dim_nonmono is None or ridge_nonmono is None:
        return LABEL_NO_ESTIMATE
    if low > 0.0 and dim_nonmono >= ridge_nonmono:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h2(
    dim_abstain: float | None,
    ridge_abstain: float | None,
    dim_false: float | None,
    ridge_false: float | None,
    always_false: float | None,
) -> str:
    values = (dim_abstain, ridge_abstain, dim_false, ridge_false, always_false)
    if any(value is None for value in values):
        return LABEL_NO_ESTIMATE
    assert dim_abstain is not None
    assert ridge_abstain is not None
    assert dim_false is not None
    assert ridge_false is not None
    assert always_false is not None
    if (
        dim_abstain >= 0.90
        and ridge_abstain >= 0.90
        and dim_false < always_false
        and ridge_false < always_false
    ):
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h3(
    acc_cluster: Mapping[str, float | None],
    waste_cluster: Mapping[str, float | None],
) -> str:
    acc_low = acc_cluster.get("ci_low")
    waste_high = waste_cluster.get("ci_high")
    waste_mean = waste_cluster.get("mean")
    if acc_low is None or waste_high is None or waste_mean is None:
        return LABEL_NO_ESTIMATE
    improved = acc_low > 0.0
    increased_waste = waste_mean > 0.0
    if (not improved) or increased_waste:
        return LABEL_TRANSFER_MISS
    return LABEL_PASS


def selective_from_nrmse(abstained: bool, held_out: float | None) -> bool:
    if abstained or held_out is None:
        return False
    return held_out <= SELECTIVE_NRMSE
