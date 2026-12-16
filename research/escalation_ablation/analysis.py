"""Preregistered summaries for the escalation ablation.

Accuracy contrasts are paired by signal. Undefined rates stay ``None`` and
are never filled with 0. Candidate–peak counts, Fourier passes, and latency
are costs. They are not converted into energy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.escalation_ablation.signals import (
    ABSTENTION_CONSTRAINT,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    H4_AUROC_MIN,
    H4_MIN_CLASS,
    MARGIN_GRID,
    SHUFFLE_ACC_MAX,
    SHUFFLE_ACC_MIN,
    SNR_GRID,
    TOLERANCE_HZ,
    Threshold,
    commits,
)

LABEL_VERIFIED = "VERIFIED"
LABEL_NOT_SUPPORTED = "NOT_SUPPORTED"
LABEL_NO_ESTIMATE = "NO_RESONANT_ESTIMATE"


class TrialRecord(NamedTuple):
    """One scored prediction. ``correct`` is None on ambiguous signals."""

    arm: str
    seed: int
    signal_index: int
    kind: str
    determinate: bool
    ambiguous: bool
    reference_hz: float | None
    prediction_hash: str
    abstained: bool
    frequency_hz: float | None
    tentative_hz: float | None
    correct: bool | None
    evaluations: int
    fourier_passes: int
    trigger_score: float
    escalated: bool
    first_pass_hz: float | None
    first_pass_correct: bool | None
    reassessment_modes: int
    margin: float
    snr: float
    gap_hz: float | None


class CommitFeatures(NamedTuple):
    """First-pass facts used to replay the commit rule on tuning seeds."""

    margin: float
    snr: float
    gap_hz: float | None
    tentative_hz: float | None
    determinate: bool
    ambiguous: bool
    reference_hz: float | None
    seed: int


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def determinate_counts(records: Sequence[TrialRecord]) -> tuple[int, int]:
    """Return ``(correct, n)`` on determinate signals. Ambiguous rows are ignored."""

    correct = 0
    total = 0
    for record in records:
        if record.ambiguous and record.correct is True:
            raise RuntimeError("ambiguous signal was scored as correct")
        if not record.determinate:
            continue
        total += 1
        if record.correct is True:
            correct += 1
        elif record.correct is not False:
            raise RuntimeError("determinate signal is missing a correctness bit")
    return correct, total


def determinate_accuracy(records: Sequence[TrialRecord]) -> float | None:
    """Correct commits over all determinate signals. Abstention counts as a miss."""

    correct, total = determinate_counts(records)
    return _rate(correct, total)


def commit_conditional_accuracy(records: Sequence[TrialRecord]) -> float | None:
    """Accuracy among determinate signals that received a commit. Empty is None."""

    correct = 0
    committed = 0
    for record in records:
        if not record.determinate or record.abstained:
            continue
        committed += 1
        if record.correct is True:
            correct += 1
    return _rate(correct, committed)


def abstention_rate(records: Sequence[TrialRecord]) -> tuple[float | None, int, int]:
    """Abstentions over ambiguous signals. The rows are retained, not dropped."""

    abstained = 0
    total = 0
    for record in records:
        if not record.ambiguous:
            continue
        total += 1
        if record.abstained:
            abstained += 1
    return _rate(abstained, total), abstained, total


def arm_summary(records: Sequence[TrialRecord]) -> dict[str, object]:
    """Accuracy and cost for one arm. The two blocks do not share a field."""

    correct, determinate_n = determinate_counts(records)
    rate, abstained, ambiguous_n = abstention_rate(records)
    by_kind: dict[str, object] = {}
    kinds = sorted({record.kind for record in records if record.ambiguous})
    for kind in kinds:
        subset = [record for record in records if record.kind == kind]
        kind_rate, kind_abstained, kind_n = abstention_rate(subset)
        by_kind[kind] = {
            "n": kind_n,
            "abstentions": kind_abstained,
            "abstention_rate": kind_rate,
        }
    return {
        "determinate_accuracy": _rate(correct, determinate_n),
        "determinate_correct": correct,
        "determinate_n": determinate_n,
        "determinate_accuracy_given_commit": commit_conditional_accuracy(records),
        "abstention_rate_ambiguous": rate,
        "ambiguous_abstentions": abstained,
        "ambiguous_n": ambiguous_n,
        "ambiguous_by_kind": by_kind,
        "costs": cost_totals(records),
    }


def cost_totals(records: Sequence[TrialRecord]) -> dict[str, int | float | None]:
    """Separate cost block. No accuracy field is derived from these counts."""

    evaluations = sum(record.evaluations for record in records)
    passes = sum(record.fourier_passes for record in records)
    modes = sum(record.reassessment_modes for record in records)
    escalations = sum(1 for record in records if record.escalated)
    count = len(records)
    mean = None if count == 0 else evaluations / count
    return {
        "candidate_peak_evaluations": evaluations,
        "fourier_passes": passes,
        "reassessment_modes": modes,
        "escalations": escalations,
        "n_signals": count,
        "mean_evaluations_per_signal": mean,
    }


def paired_differences(
    left: Sequence[TrialRecord],
    right: Sequence[TrialRecord],
) -> list[float]:
    """``left.correct - right.correct`` on aligned determinate signals."""

    if len(left) != len(right):
        raise ValueError("paired arms must contain the same signals")
    differences: list[float] = []
    for first, second in zip(left, right, strict=True):
        if first.seed != second.seed or first.signal_index != second.signal_index:
            raise ValueError("paired records are not aligned")
        if first.determinate != second.determinate:
            raise ValueError("paired records disagree on the determinate flag")
        if not first.determinate:
            continue
        if first.correct is None or second.correct is None:
            raise RuntimeError("determinate pair is missing correctness")
        differences.append(float(first.correct) - float(second.correct))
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
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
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


def auroc(scores: Sequence[float], errors: Sequence[int]) -> float | None:
    """Midrank AUROC. ``None`` when either class is empty."""

    if len(scores) != len(errors):
        raise ValueError("scores and errors must have the same length")
    positives = 0
    negatives = 0
    for error in errors:
        if error not in (0, 1):
            raise ValueError("errors must be 0 or 1")
        if error == 1:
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
    for index, error in enumerate(errors):
        if error == 1:
            rank_sum += ranks[index]
    mann_whitney = rank_sum - positives * (positives + 1) / 2.0
    return mann_whitney / (positives * negatives)


def brier_score(scores: Sequence[float], errors: Sequence[int]) -> float | None:
    """Mean squared error of a probability score. Empty input is None."""

    if len(scores) != len(errors):
        raise ValueError("scores and errors must have the same length")
    if not scores:
        return None
    total = 0.0
    for score, error in zip(scores, errors, strict=True):
        if error not in (0, 1):
            raise ValueError("errors must be 0 or 1")
        gap = score - error
        total += gap * gap
    return total / len(scores)


def budget_mask(costs: Sequence[int], purse: int) -> list[bool]:
    """Keep a trial when its cost still fits. Skip it and continue otherwise."""

    if purse < 0:
        raise ValueError("purse must be non-negative")
    spent = 0
    mask: list[bool] = []
    for cost in costs:
        if isinstance(cost, bool) or not isinstance(cost, int) or cost < 0:
            raise ValueError("costs must be non-negative integers")
        if spent + cost <= purse:
            mask.append(True)
            spent += cost
        else:
            mask.append(False)
    return mask


def apply_budget_mask(records: Sequence[TrialRecord], mask: Sequence[bool]) -> list[TrialRecord]:
    """Withhold unaffordable predictions. Correctness is not an input to the mask."""

    if len(records) != len(mask):
        raise ValueError("mask length must match the records")
    withheld: list[TrialRecord] = []
    for record, keep in zip(records, mask, strict=True):
        if keep:
            withheld.append(record)
            continue
        correct: bool | None = False if record.determinate else None
        withheld.append(
            record._replace(
                abstained=True,
                frequency_hz=None,
                correct=correct,
                evaluations=0,
                fourier_passes=0,
                escalated=False,
                reassessment_modes=0,
            )
        )
    return withheld


def _feature_outcome(feature: CommitFeatures, threshold: Threshold) -> tuple[bool, bool]:
    """Return ``(committed_and_correct, abstained)`` for one tuning row."""

    accepted = commits(
        feature.margin,
        feature.snr,
        feature.gap_hz,
        feature.tentative_hz,
        threshold,
    )
    abstained = not accepted
    hit = False
    if (
        feature.determinate
        and accepted
        and feature.tentative_hz is not None
        and feature.reference_hz is not None
        and abs(feature.tentative_hz - feature.reference_hz) <= TOLERANCE_HZ
    ):
        hit = True
    return hit, abstained


def select_threshold(
    features: Sequence[CommitFeatures],
) -> tuple[Threshold, list[dict[str, object]], bool]:
    """Pick the shared commit rule from tuning rows only.

    Prefer margin/SNR pairs whose ambiguous abstention rate is at least the
    frozen floor, and among those maximize determinate accuracy. If none
    meet the floor, maximize abstention, then accuracy. Ties break toward
    the smaller margin and then the smaller SNR floor.
    """

    table: list[dict[str, object]] = []
    for margin in MARGIN_GRID:
        for snr_min in SNR_GRID:
            threshold = Threshold(margin, snr_min)
            det_hit = 0
            det_n = 0
            amb_abs = 0
            amb_n = 0
            for feature in features:
                hit, abstained = _feature_outcome(feature, threshold)
                if feature.determinate:
                    det_n += 1
                    if hit:
                        det_hit += 1
                if feature.ambiguous:
                    amb_n += 1
                    if abstained:
                        amb_abs += 1
            accuracy = _rate(det_hit, det_n)
            rate = _rate(amb_abs, amb_n)
            met = rate is not None and rate >= ABSTENTION_CONSTRAINT
            table.append(
                {
                    "margin": margin,
                    "snr_min": snr_min,
                    "determinate_accuracy": accuracy,
                    "determinate_n": det_n,
                    "abstention_rate_ambiguous": rate,
                    "ambiguous_n": amb_n,
                    "constraint_met": met,
                }
            )
    meeting = [row for row in table if row["constraint_met"] is True]
    pool = meeting if meeting else table

    def _key(row: dict[str, object]) -> tuple[float, float, float, float]:
        accuracy = row["determinate_accuracy"]
        rate = row["abstention_rate_ambiguous"]
        accuracy_key = -1.0 if not isinstance(accuracy, float) else accuracy
        rate_key = -1.0 if not isinstance(rate, float) else rate
        margin = float(row["margin"]) if isinstance(row["margin"], float) else 0.0
        snr_min = float(row["snr_min"]) if isinstance(row["snr_min"], float) else 0.0
        if meeting:
            return (accuracy_key, rate_key, -margin, -snr_min)
        return (rate_key, accuracy_key, -margin, -snr_min)

    if not pool:
        raise RuntimeError("threshold grid is empty")
    chosen = max(pool, key=_key)
    margin_value = chosen["margin"]
    snr_value = chosen["snr_min"]
    if isinstance(margin_value, bool) or not isinstance(margin_value, float):
        raise TypeError("selected margin must be a real number")
    if isinstance(snr_value, bool) or not isinstance(snr_value, float):
        raise TypeError("selected SNR floor must be a real number")
    threshold = Threshold(margin_value, snr_value)
    return threshold, table, bool(meeting)


def shuffled_accuracy(
    references: Sequence[float],
    predictions: Sequence[float | None],
    abstained: Sequence[bool],
    seed: int,
) -> float | None:
    """Accuracy after a permutation of the references. Abstention stays a miss."""

    count = len(references)
    if count == 0 or len(predictions) != count or len(abstained) != count:
        if count == 0:
            return None
        raise ValueError("shuffled columns must have the same length")
    order = list(range(count))
    random.Random(seed).shuffle(order)
    hits = 0
    for index, source in enumerate(order):
        if abstained[index] or predictions[index] is None:
            continue
        frequency = predictions[index]
        assert frequency is not None
        if abs(frequency - references[source]) <= TOLERANCE_HZ:
            hits += 1
    return hits / count


def shuffle_band_ok(accuracy: float | None) -> bool:
    """Software check: shuffled-reference accuracy sits near chance."""

    if accuracy is None:
        return False
    return SHUFFLE_ACC_MIN < accuracy < SHUFFLE_ACC_MAX


def outcome_h1(interval: Mapping[str, object]) -> str:
    """Affirmative only when the A3 − A1 interval lies entirely above 0."""

    low = interval.get("ci_low")
    if interval.get("mean") is None or not isinstance(low, float):
        return LABEL_NO_ESTIMATE
    if interval.get("excludes_zero") is True and low > 0.0:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h2(interval: Mapping[str, object], a3_evaluations: int, a0_evaluations: int) -> str:
    """Affirmative when A3 does not beat A0 and the natural cost is higher."""

    low = interval.get("ci_low")
    if interval.get("mean") is None or not isinstance(low, float):
        return LABEL_NO_ESTIMATE
    does_not_beat = not (low > 0.0)
    costs_more = a3_evaluations > a0_evaluations
    if does_not_beat and costs_more:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h3(interval: Mapping[str, object], rates_matched: bool) -> str:
    """Affirmative when the matched-rate, matched-cap interval lies above 0."""

    if not rates_matched:
        return LABEL_NO_ESTIMATE
    low = interval.get("ci_low")
    if interval.get("mean") is None or not isinstance(low, float):
        return LABEL_NO_ESTIMATE
    if interval.get("excludes_zero") is True and low > 0.0:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def outcome_h4(score: float | None, n_errors: int, n_correct: int) -> str:
    """Affirmative when AUROC clears the frozen floor and both classes exist."""

    if score is None or n_errors < H4_MIN_CLASS or n_correct < H4_MIN_CLASS:
        return LABEL_NO_ESTIMATE
    if score >= H4_AUROC_MIN:
        return LABEL_VERIFIED
    return LABEL_NOT_SUPPORTED


def within_tolerance(frequency_hz: float | None, reference_hz: float | None) -> bool:
    """True only for a committed frequency inside the 2 Hz tolerance."""

    if frequency_hz is None or reference_hz is None:
        return False
    return abs(frequency_hz - reference_hz) <= TOLERANCE_HZ
