"""Preregistered summaries for the cross-domain transfer experiment.

Undefined rates and undefined errors stay ``None``. They are never filled
with zero. Candidate counts and latency are costs. They are not converted
into energy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.cross_domain_transfer.tasks import (
    AUROC_MIN,
    CANDIDATE_RATIO_MAX,
    MIN_CLASS,
    N_BOOTSTRAP,
    NONINFERIORITY_MARGIN,
    RATE_MARGIN,
)

LABEL_VERIFIED = "VERIFIED"
LABEL_NOT_SUPPORTED = "NOT_SUPPORTED"
LABEL_NO_ESTIMATE = "NO_RESONANT_ESTIMATE"


class TaskScore(NamedTuple):
    """One arm on one task, after the prediction digest opened the seal."""

    arm: str
    seed: int
    task_index: int
    family: str
    in_memory: bool
    recovered: bool
    candidates: int
    candidates_to_first_correct: int | None
    held_out_error: float | None
    abstained: bool
    gate_score: float | None
    stage: str
    prediction_hash: str


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def recovery_rate(records: Sequence[TaskScore]) -> float | None:
    """Recovered tasks over all tasks. Abstention is a miss."""

    if not records:
        return None
    recovered = sum(1 for record in records if record.recovered)
    return recovered / len(records)


def abstention_rate(records: Sequence[TaskScore]) -> float | None:
    """Abstentions over all tasks. An empty arm is null, not zero."""

    if not records:
        return None
    abstained = sum(1 for record in records if record.abstained)
    return abstained / len(records)


def _defined_errors(records: Sequence[TaskScore]) -> list[float]:
    return [record.held_out_error for record in records if record.held_out_error is not None]


def mean_error(records: Sequence[TaskScore]) -> float | None:
    """Mean of defined per-task relative errors. Null when none are defined."""

    defined = _defined_errors(records)
    if not defined:
        return None
    return math.fsum(defined) / len(defined)


def median_error(records: Sequence[TaskScore]) -> float | None:
    """Median of defined per-task relative errors. Even counts average the middle pair."""

    defined = sorted(_defined_errors(records))
    count = len(defined)
    if count == 0:
        return None
    mid = count // 2
    if count % 2 == 1:
        return defined[mid]
    return 0.5 * (defined[mid - 1] + defined[mid])


def candidate_total(records: Sequence[TaskScore]) -> int:
    return sum(record.candidates for record in records)


def mean_candidates_to_first_correct(records: Sequence[TaskScore]) -> float | None:
    """Mean of defined candidates-to-first-correct. Nulls are omitted, not zeroed."""

    defined = [
        record.candidates_to_first_correct
        for record in records
        if record.candidates_to_first_correct is not None
    ]
    if not defined:
        return None
    return math.fsum(defined) / len(defined)


def arm_summary(records: Sequence[TaskScore]) -> dict[str, object]:
    """Recovery and cost for one arm. Costs do not carry a recovery field."""

    recovered = sum(1 for record in records if record.recovered)
    undefined = sum(1 for record in records if record.held_out_error is None)
    return {
        "n": len(records),
        "recovered": recovered,
        "recovery_rate": recovery_rate(records),
        "abstentions": sum(1 for record in records if record.abstained),
        "abstention_rate": abstention_rate(records),
        "mean_held_out_relative_error": mean_error(records),
        "median_held_out_relative_error": median_error(records),
        "undefined_held_out_errors": undefined,
        "mean_candidates_to_first_correct": mean_candidates_to_first_correct(records),
        "costs": {
            "candidates_evaluated": candidate_total(records),
            "n_tasks": len(records),
            "mean_candidates_per_task": _rate(candidate_total(records), len(records)),
        },
    }


def paired_flags(left: Sequence[TaskScore], right: Sequence[TaskScore]) -> list[float]:
    """``left.recovered - right.recovered`` on tasks aligned by seed and index."""

    if len(left) != len(right):
        raise ValueError("paired arms must contain the same tasks")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        if first.seed != second.seed or first.task_index != second.task_index:
            raise ValueError("paired records are not aligned")
        differences.append(float(first.recovered) - float(second.recovered))
    return differences


def paired_errors(left: Sequence[TaskScore], right: Sequence[TaskScore]) -> list[float]:
    """``left.error - right.error`` where both held-out errors are defined."""

    if len(left) != len(right):
        raise ValueError("paired arms must contain the same tasks")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        if first.seed != second.seed or first.task_index != second.task_index:
            raise ValueError("paired records are not aligned")
        if first.held_out_error is None or second.held_out_error is None:
            continue
        differences.append(first.held_out_error - second.held_out_error)
    return differences


def paired_first_correct(
    left: Sequence[TaskScore],
    right: Sequence[TaskScore],
    also: Sequence[TaskScore],
) -> list[float]:
    """``left - right`` candidates-to-first-correct where all three arms recovered that way."""

    if not (len(left) == len(right) == len(also)):
        raise ValueError("paired arms must contain the same tasks")
    differences: list[float] = []
    for first, second, third in zip(left, right, also, strict=True):
        if first.seed != second.seed or first.task_index != second.task_index:
            raise ValueError("paired records are not aligned")
        if first.seed != third.seed or first.task_index != third.task_index:
            raise ValueError("paired records are not aligned")
        if (
            first.candidates_to_first_correct is None
            or second.candidates_to_first_correct is None
            or third.candidates_to_first_correct is None
        ):
            continue
        differences.append(
            float(first.candidates_to_first_correct - second.candidates_to_first_correct)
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


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Midrank AUROC. ``None`` when either class is empty."""

    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    positives = 0
    negatives = 0
    for label in labels:
        if label not in (0, 1):
            raise ValueError("labels must be 0 or 1")
        if label == 1:
            positives += 1
        else:
            negatives += 1
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: (scores[index], index))
    ranks = [0.0] * len(scores)
    cursor = 0
    while cursor < len(order):
        end = cursor
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[cursor]]:
            end += 1
        average = 0.5 * ((cursor + 1) + (end + 1))
        for position in range(cursor, end + 1):
            ranks[order[position]] = average
        cursor = end + 1
    rank_sum = 0.0
    for index, label in enumerate(labels):
        if label == 1:
            rank_sum += ranks[index]
    mann_whitney = rank_sum - positives * (positives + 1) / 2.0
    return mann_whitney / (positives * negatives)


def brier_score(probabilities: Sequence[float], labels: Sequence[int]) -> float | None:
    """Mean squared error of a probability score. Empty input is None."""

    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")
    if not probabilities:
        return None
    total = 0.0
    for probability, label in zip(probabilities, labels, strict=True):
        if label not in (0, 1):
            raise ValueError("labels must be 0 or 1")
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            raise ValueError("probabilities must lie in [0, 1]")
        gap = probability - label
        total += gap * gap
    return total / len(probabilities)


def within_rate_margin(interval: Mapping[str, object], margin: float = RATE_MARGIN) -> bool | None:
    """True when the whole interval lies inside ``[-margin, margin]``."""

    low = interval.get("ci_low")
    high = interval.get("ci_high")
    if not isinstance(low, float) or not isinstance(high, float):
        return None
    return low >= -margin and high <= margin


def _interval_ready(interval: Mapping[str, object]) -> bool:
    return all(isinstance(interval.get(key), float) for key in ("mean", "ci_low", "ci_high"))


def outcome_h1(
    interval: Mapping[str, object],
    candidates_t: int,
    candidates_e: int,
) -> str:
    """Affirmative only when the recovery interval is inside ±2 pp and T uses at most 60%."""

    if not _interval_ready(interval) or candidates_e <= 0:
        return LABEL_NO_ESTIMATE
    if candidates_t < 0:
        raise ValueError("candidate totals must be non-negative")
    matched = within_rate_margin(interval, RATE_MARGIN)
    ratio = candidates_t / candidates_e
    if matched is True and ratio <= CANDIDATE_RATIO_MAX:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h2(
    recovery_s: Mapping[str, object],
    recovery_r: Mapping[str, object],
    cost_s: Mapping[str, object],
    cost_r: Mapping[str, object],
) -> str:
    """Cost contrast is read only when recovery rates match within ±2 pp.

    A missing recovery interval, or one outside the band, records the
    missing-prerequisite label. Once both recovery intervals are inside the
    band, a missing cost interval or one that does not lie entirely above
    zero records the negative label.
    """

    if not _interval_ready(recovery_s) or not _interval_ready(recovery_r):
        return LABEL_NO_ESTIMATE
    equal_s = within_rate_margin(recovery_s, RATE_MARGIN)
    equal_r = within_rate_margin(recovery_r, RATE_MARGIN)
    if equal_s is not True or equal_r is not True:
        return LABEL_NO_ESTIMATE
    low_s = cost_s.get("ci_low")
    low_r = cost_r.get("ci_low")
    if (
        _interval_ready(cost_s)
        and _interval_ready(cost_r)
        and isinstance(low_s, float)
        and isinstance(low_r, float)
        and low_s > 0.0
        and low_r > 0.0
    ):
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h3(
    error_t_minus_e: Mapping[str, object],
    error_tg_minus_e: Mapping[str, object],
    score: float | None,
    n_positive: int,
    n_negative: int,
) -> str:
    """Ungated transfer worse than exhaustive, gated transfer non-inferior, AUROC at least 0.80."""

    if (
        score is None
        or not math.isfinite(score)
        or n_positive < MIN_CLASS
        or n_negative < MIN_CLASS
        or not _interval_ready(error_t_minus_e)
        or not _interval_ready(error_tg_minus_e)
    ):
        return LABEL_NO_ESTIMATE
    low_t = error_t_minus_e.get("ci_low")
    high_tg = error_tg_minus_e.get("ci_high")
    if not isinstance(low_t, float) or not isinstance(high_tg, float):
        return LABEL_NO_ESTIMATE
    transfer_worse = low_t > 0.0
    gated_ok = high_tg <= NONINFERIORITY_MARGIN
    detection_ok = score >= AUROC_MIN
    if transfer_worse and gated_ok and detection_ok:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h4(transfer_recoveries: int, left_out_counts: Mapping[str, int]) -> str:
    """Affirmative only when every left-out family has tasks and transfer recovered none."""

    if not left_out_counts or any(count < 1 for count in left_out_counts.values()):
        return LABEL_NO_ESTIMATE
    if transfer_recoveries < 0:
        raise ValueError("recovery counts must be non-negative")
    if transfer_recoveries == 0:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def youden_table(
    scores: Sequence[float],
    labels: Sequence[int],
    grid: Sequence[float],
) -> tuple[float, list[dict[str, object]]]:
    """Pick the gate threshold on tuning rows. Ties keep the larger threshold."""

    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise RuntimeError("tuning labels must contain both classes")
    table: list[dict[str, object]] = []
    best_threshold = grid[0]
    best_j = -2.0
    for threshold in grid:
        true_positive = 0
        false_positive = 0
        for score, label in zip(scores, labels, strict=True):
            fired = score > threshold
            if label == 1 and fired:
                true_positive += 1
            elif label == 0 and fired:
                false_positive += 1
        tpr = true_positive / positives
        fpr = false_positive / negatives
        statistic = tpr - fpr
        table.append(
            {
                "threshold": threshold,
                "true_positive_rate": tpr,
                "false_positive_rate": fpr,
                "youden_j": statistic,
            }
        )
        if statistic > best_j or (statistic == best_j and threshold > best_threshold):
            best_j = statistic
            best_threshold = threshold
    return best_threshold, table
