"""Preregistered summaries for the Chapter 33 routing experiment.

Accuracy, abstention, candidate evaluations, Fourier passes, latency, and
memory stay in separate fields. Undefined rates stay null. Nothing here
converts an operation count or a latency into joules. Every record that
leaves this module carries measured_joules: null.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from research.escalation_ablation.signals import TOLERANCE_HZ

H1_EVAL_REDUCTION_MIN = 0.25
H1_PERSISTENCE_RATIO_MIN = 0.30
H2_EVAL_REDUCTION_MIN = 0.25
H2_SPEEDUP_VS_REPLAY_MIN = 0.15
H2_ACCURACY_GAP_MAX_PP = 1.0
H2_ABSTENTION_MIN = 0.90
WILCOXON_ALPHA = 0.05

LABEL_PASS = "PASS"
LABEL_FAIL = "FAIL"


class TrialRecord(NamedTuple):
    """One scored prediction. ``correct`` is None on ambiguous signals."""

    arm: str
    workload: str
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
    candidate_evals: int
    fft_passes: int
    escalated: bool
    cheap_path: bool
    measured_joules: None


def enforce_measured_joules(value: object, path: str = "$") -> None:
    """Refuse any record that omits measured_joules or sets it to a number."""

    if isinstance(value, dict):
        if "measured_joules" not in value:
            raise RuntimeError(f"{path} is missing measured_joules")
        if value["measured_joules"] is not None:
            raise RuntimeError(f"{path} measured_joules must be null")
        for key, child in value.items():
            enforce_measured_joules(child, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            enforce_measured_joules(child, f"{path}[{index}]")


def with_null_joules(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach measured_joules: null to one record."""

    out = dict(payload)
    out["measured_joules"] = None
    return out


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    mid = count // 2
    if count % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def iqr(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    return _percentile(ordered, 0.75) - _percentile(ordered, 0.25)


def _percentile(ordered: Sequence[float], quantile: float) -> float:
    count = len(ordered)
    if count == 1:
        return float(ordered[0])
    position = quantile * (count - 1)
    lower = math.floor(position)
    upper = min(lower + 1, count - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def determinate_accuracy(records: Sequence[TrialRecord]) -> float | None:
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
    return _rate(correct, total)


def ambiguous_abstention_rate(records: Sequence[TrialRecord]) -> float | None:
    abstained = 0
    total = 0
    for record in records:
        if not record.ambiguous:
            continue
        total += 1
        if record.abstained:
            abstained += 1
    return _rate(abstained, total)


def candidate_evals_total(records: Sequence[TrialRecord]) -> int:
    return sum(record.candidate_evals for record in records)


def fft_passes_total(records: Sequence[TrialRecord]) -> int:
    return sum(record.fft_passes for record in records)


def reduction_ratio(smaller: int, baseline: int) -> float | None:
    if baseline <= 0:
        return None
    return 1.0 - (smaller / baseline)


def wilcoxon_signed_rank(
    differences: Sequence[float],
    *,
    alternative: str,
) -> dict[str, Any]:
    """Exact paired Wilcoxon signed-rank test. Zeros are dropped.

    ``alternative`` is ``greater`` or ``less``. The p-value enumerates the
    2^n sign assignments of the observed absolute ranks.
    """

    if alternative not in {"greater", "less"}:
        raise ValueError("alternative must be 'greater' or 'less'")
    cleaned = [float(value) for value in differences if float(value) != 0.0]
    n = len(cleaned)
    payload: dict[str, Any] = {
        "n_pairs": len(differences),
        "n_nonzero": n,
        "alternative": alternative,
        "w_plus": None,
        "w_minus": None,
        "p_value": None,
        "alpha": WILCOXON_ALPHA,
        "reject_null": False,
        "measured_joules": None,
    }
    if n == 0:
        return payload
    order = sorted(range(n), key=lambda index: (abs(cleaned[index]), index))
    ranks = [0.0] * n
    cursor = 0
    while cursor < n:
        end = cursor
        while end + 1 < n and abs(cleaned[order[end + 1]]) == abs(cleaned[order[cursor]]):
            end += 1
        average = 0.5 * ((cursor + 1) + (end + 1))
        for position in range(cursor, end + 1):
            ranks[order[position]] = average
        cursor = end + 1
    w_plus = 0.0
    w_minus = 0.0
    for value, rank in zip(cleaned, ranks, strict=True):
        if value > 0.0:
            w_plus += rank
        else:
            w_minus += rank
    observed = w_plus if alternative == "greater" else w_minus
    total_rank = n * (n + 1) / 2.0
    extreme = 0
    assignments = 1 << n
    for mask in range(assignments):
        signed = 0.0
        for index in range(n):
            if mask & (1 << index):
                signed += ranks[index]
        statistic = signed if alternative == "greater" else (total_rank - signed)
        if statistic + 1e-12 >= observed:
            extreme += 1
    p_value = extreme / assignments
    payload["w_plus"] = w_plus
    payload["w_minus"] = w_minus
    payload["p_value"] = p_value
    payload["reject_null"] = bool(p_value < WILCOXON_ALPHA)
    return payload


def outcome_h1(metrics: Mapping[str, Any]) -> str:
    reduction = metrics.get("candidate_eval_reduction")
    adaptive_wall = metrics.get("median_wall_clock_ms_adaptive")
    inmem_wall = metrics.get("median_wall_clock_ms_inmem")
    persist_ratio = metrics.get("median_persistence_ratio_adaptive")
    wilcoxon = metrics.get("wilcoxon_wall_adaptive_gt_inmem")
    if not isinstance(reduction, float) or reduction < H1_EVAL_REDUCTION_MIN:
        return LABEL_FAIL
    if not isinstance(adaptive_wall, float) or not isinstance(inmem_wall, float):
        return LABEL_FAIL
    if not (adaptive_wall > inmem_wall):
        return LABEL_FAIL
    if not isinstance(persist_ratio, float) or not (persist_ratio > H1_PERSISTENCE_RATIO_MIN):
        return LABEL_FAIL
    if not isinstance(wilcoxon, dict) or wilcoxon.get("reject_null") is not True:
        return LABEL_FAIL
    p_value = wilcoxon.get("p_value")
    if not isinstance(p_value, float) or not (p_value < WILCOXON_ALPHA):
        return LABEL_FAIL
    return LABEL_PASS


def outcome_h2(metrics: Mapping[str, Any]) -> str:
    reduction = metrics.get("candidate_eval_reduction")
    cost_wall = metrics.get("median_wall_clock_ms_cost_aware")
    persisted_wall = metrics.get("median_wall_clock_ms_persisted")
    replay_wall = metrics.get("median_wall_clock_ms_adaptive")
    acc_cost = metrics.get("determinate_accuracy_cost_aware")
    acc_persisted = metrics.get("determinate_accuracy_persisted")
    abstention = metrics.get("ambiguous_abstention_cost_aware")
    wilcoxon = metrics.get("wilcoxon_wall_cost_lt_replay")
    if not isinstance(reduction, float) or reduction < H2_EVAL_REDUCTION_MIN:
        return LABEL_FAIL
    if not isinstance(cost_wall, float) or not isinstance(persisted_wall, float):
        return LABEL_FAIL
    if not (cost_wall <= persisted_wall):
        return LABEL_FAIL
    if not isinstance(replay_wall, float) or replay_wall <= 0.0:
        return LABEL_FAIL
    if not (cost_wall <= replay_wall * (1.0 - H2_SPEEDUP_VS_REPLAY_MIN)):
        return LABEL_FAIL
    if not isinstance(acc_cost, float) or not isinstance(acc_persisted, float):
        return LABEL_FAIL
    if abs(acc_cost - acc_persisted) * 100.0 > H2_ACCURACY_GAP_MAX_PP:
        return LABEL_FAIL
    if not isinstance(abstention, float) or abstention < H2_ABSTENTION_MIN:
        return LABEL_FAIL
    if not isinstance(wilcoxon, dict) or wilcoxon.get("reject_null") is not True:
        return LABEL_FAIL
    p_value = wilcoxon.get("p_value")
    if not isinstance(p_value, float) or not (p_value < WILCOXON_ALPHA):
        return LABEL_FAIL
    return LABEL_PASS


def outcome_h3(metrics: Mapping[str, Any]) -> str:
    cost_wall = metrics.get("median_wall_clock_ms_cost_aware")
    persisted_wall = metrics.get("median_wall_clock_ms_persisted")
    naive_wall = metrics.get("median_wall_clock_ms_naive")
    cost_evals = metrics.get("candidate_evals_cost_aware")
    persisted_evals = metrics.get("candidate_evals_persisted")
    naive_evals = metrics.get("candidate_evals_naive")
    joules_ok = metrics.get("measured_joules_all_null")
    if joules_ok is not True:
        return LABEL_FAIL
    if not isinstance(cost_wall, float) or not isinstance(persisted_wall, float):
        return LABEL_FAIL
    if not (cost_wall > persisted_wall):
        return LABEL_FAIL
    if not isinstance(cost_evals, int) or not isinstance(persisted_evals, int):
        return LABEL_FAIL
    if cost_evals < persisted_evals:
        return LABEL_FAIL
    if not isinstance(naive_wall, float) or not (naive_wall > persisted_wall):
        return LABEL_FAIL
    if not isinstance(naive_evals, int) or not (naive_evals > persisted_evals):
        return LABEL_FAIL
    return LABEL_PASS


def within_tolerance(frequency_hz: float | None, reference_hz: float | None) -> bool:
    if frequency_hz is None or reference_hz is None:
        return False
    return abs(frequency_hz - reference_hz) <= TOLERANCE_HZ
