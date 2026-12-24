"""Preregistered summaries for the frequency-mode selection study.

Undefined rates stay ``None``. They are never filled with zero. Operation
counts and latency are costs. They are not converted into energy. Primary
inference is at the independent world level.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.frequency_mode_selection.signals import (
    DETERMINATE_REGIMES,
    N_BOOTSTRAP,
    REGIME_NOISE,
    TOLERANCE_HZ,
)

LABEL_PASS = "PASS"
LABEL_FAIL = "FAIL"
LABEL_MISS = "NOT_SUPPORTED"
LABEL_NO_ESTIMATE = "NO_RESONANT_ESTIMATE"

H1_ACC_MARGIN = 0.03
H3_ABSTAIN_MIN = 0.90
H3_FALSE_ABSTAIN_MAX = 0.05
H5_ACC_MARGIN = 0.03


class TrialRecord(NamedTuple):
    """One arm on one sealed signal, after the prediction digest."""

    arm: str
    world_id: int
    seed: int
    signal_index: int
    regime: str
    determinate: bool
    abstained: bool
    correct: bool
    frequency_hz: float | None
    reference_hz: float | None
    ops: int
    router_ops: int
    wall_clock_ms: float
    prediction_hash: str
    mode: str
    episode_wall_clock_ms: float


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def determinate_accuracy(records: Sequence[TrialRecord]) -> float | None:
    rows = [record for record in records if record.determinate]
    if not rows:
        return None
    return sum(1 for record in rows if record.correct) / len(rows)


def accuracy_by_regime(records: Sequence[TrialRecord]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for regime in DETERMINATE_REGIMES:
        rows = [record for record in records if record.regime == regime]
        out[regime] = determinate_accuracy(rows)
    return out


def ambiguous_abstention_rate(records: Sequence[TrialRecord]) -> float | None:
    rows = [record for record in records if record.regime == REGIME_NOISE]
    if not rows:
        return None
    return sum(1 for record in rows if record.abstained) / len(rows)


def false_abstention_rate(records: Sequence[TrialRecord]) -> float | None:
    rows = [record for record in records if record.determinate]
    if not rows:
        return None
    return sum(1 for record in rows if record.abstained) / len(rows)


def total_ops_per_signal(records: Sequence[TrialRecord]) -> float | None:
    if not records:
        return None
    return sum(record.ops for record in records) / len(records)


def cost_adjusted_accuracy(records: Sequence[TrialRecord]) -> float | None:
    accuracy = determinate_accuracy(records)
    ops = total_ops_per_signal(records)
    if accuracy is None or ops is None or ops <= 1.0:
        return None
    return accuracy / math.log10(ops)


def op_reduction_ratio(
    treatment: Sequence[TrialRecord],
    baseline: Sequence[TrialRecord],
) -> float | None:
    treat_ops = total_ops_per_signal(treatment)
    base_ops = total_ops_per_signal(baseline)
    if treat_ops is None or base_ops is None or base_ops == 0.0:
        return None
    return 1.0 - (treat_ops / base_ops)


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


def episode_latency(records: Sequence[TrialRecord]) -> dict[str, float | None]:
    seen: dict[tuple[int, int], float] = {}
    for record in records:
        seen[(record.world_id, record.seed)] = record.episode_wall_clock_ms
    values = list(seen.values())
    return {
        "median_wall_clock_ms": percentile(values, 0.50),
        "p90_wall_clock_ms": percentile(values, 0.90),
        "n_episodes": float(len(values)),
    }


def world_means(
    records: Sequence[TrialRecord],
    *,
    value: str,
) -> dict[int, float]:
    grouped: dict[int, list[float]] = {}
    episode_seen: dict[int, dict[tuple[int, int], float]] = {}
    for record in records:
        if value == "determinate_correct":
            if not record.determinate:
                continue
            grouped.setdefault(record.world_id, []).append(1.0 if record.correct else 0.0)
        elif value == "ops":
            grouped.setdefault(record.world_id, []).append(float(record.ops))
        elif value == "episode_wall_clock_ms":
            episode_seen.setdefault(record.world_id, {})[(record.world_id, record.seed)] = (
                record.episode_wall_clock_ms
            )
        else:
            raise ValueError(value)
    if value == "episode_wall_clock_ms":
        return {
            world_id: math.fsum(items.values()) / len(items)
            for world_id, items in episode_seen.items()
            if items
        }
    return {world_id: math.fsum(items) / len(items) for world_id, items in grouped.items() if items}


def paired_world_diffs(
    left: Sequence[TrialRecord],
    right: Sequence[TrialRecord],
    *,
    value: str,
) -> list[float]:
    left_means = world_means(left, value=value)
    right_means = world_means(right, value=value)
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
        if (
            first.world_id != second.world_id
            or first.seed != second.seed
            or first.signal_index != second.signal_index
        ):
            raise ValueError("paired records are not aligned")
        if value == "determinate_correct":
            if not first.determinate:
                continue
            diffs.append(float(first.correct) - float(second.correct))
        elif value == "ops":
            diffs.append(float(first.ops) - float(second.ops))
        elif value == "episode_wall_clock_ms":
            diffs.append(first.episode_wall_clock_ms - second.episode_wall_clock_ms)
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
    if n <= 20:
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
    world = paired_world_diffs(left, right, value=value)
    trial = paired_trial_diffs(left, right, value=value)
    return {
        "cluster_adjusted": bootstrap_mean_ci(world, seed=cluster_seed),
        "naive_trial_level": bootstrap_mean_ci(trial, seed=naive_seed),
        "wilcoxon_world": wilcoxon_signed_rank(world),
        "n_worlds": len(world),
        "n_trials": len(trial),
    }


def _ci_high(block: Mapping[str, object]) -> float | None:
    cluster = block.get("cluster_adjusted")
    if not isinstance(cluster, Mapping):
        return None
    high = cluster.get("ci_high")
    return high if isinstance(high, float) else None


def _ci_low(block: Mapping[str, object]) -> float | None:
    cluster = block.get("cluster_adjusted")
    if not isinstance(cluster, Mapping):
        return None
    low = cluster.get("ci_low")
    return low if isinstance(low, float) else None


def _wilcoxon_p(block: Mapping[str, object]) -> float | None:
    wilcoxon = block.get("wilcoxon_world")
    if not isinstance(wilcoxon, Mapping):
        return None
    p_value = wilcoxon.get("p_two_sided")
    return p_value if isinstance(p_value, float) else None


def outcome_h1(
    ops_hybrid: Mapping[str, object],
    ops_posthoc: Mapping[str, object],
    acc_adaptive: float | None,
    acc_hybrid: float | None,
) -> str:
    hybrid_high = _ci_high(ops_hybrid)
    posthoc_high = _ci_high(ops_posthoc)
    hybrid_p = _wilcoxon_p(ops_hybrid)
    posthoc_p = _wilcoxon_p(ops_posthoc)
    if (
        hybrid_high is None
        or posthoc_high is None
        or hybrid_p is None
        or posthoc_p is None
        or acc_adaptive is None
        or acc_hybrid is None
    ):
        return LABEL_NO_ESTIMATE
    ops_ok = hybrid_high < 0.0 and posthoc_high < 0.0 and hybrid_p < 0.01 and posthoc_p < 0.01
    acc_ok = acc_adaptive + 1e-15 >= acc_hybrid - H1_ACC_MARGIN
    if ops_ok and acc_ok:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h2(
    spectral: Mapping[str, object],
    temporal: Mapping[str, object],
) -> str:
    spectral_low = _ci_low(spectral)
    temporal_low = _ci_low(temporal)
    spectral_p = _wilcoxon_p(spectral)
    temporal_p = _wilcoxon_p(temporal)
    if spectral_low is None or temporal_low is None or spectral_p is None or temporal_p is None:
        return LABEL_NO_ESTIMATE
    if spectral_low > 0.0 and temporal_low > 0.0 and spectral_p < 0.01 and temporal_p < 0.01:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h3(abstention: float | None, false_abstention: float | None) -> str:
    if abstention is None or false_abstention is None:
        return LABEL_NO_ESTIMATE
    if abstention >= H3_ABSTAIN_MIN and false_abstention <= H3_FALSE_ABSTAIN_MAX:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h4(
    vs_shuffle: Mapping[str, object],
    shuffle_vs_random: Mapping[str, object],
) -> str:
    shuffle_low = _ci_low(vs_shuffle)
    random_low = _ci_low(shuffle_vs_random)
    if shuffle_low is None or random_low is None:
        return LABEL_NO_ESTIMATE
    adaptive_beats_shuffle = shuffle_low > 0.0
    shuffle_beats_random = random_low > 0.0
    if adaptive_beats_shuffle and (not shuffle_beats_random):
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h5(
    ops_vs_hybrid_mean: float | None,
    acc_adaptive: float | None,
    acc_best_single: float | None,
    cost_adj_adaptive: float | None,
    cost_adj_best_single: float | None,
) -> str:
    """Two-sided routing-overhead audit. A miss is recorded as the miss label."""

    if (
        ops_vs_hybrid_mean is None
        or acc_adaptive is None
        or acc_best_single is None
        or cost_adj_adaptive is None
        or cost_adj_best_single is None
    ):
        return LABEL_NO_ESTIMATE
    saved_ops = ops_vs_hybrid_mean < 0.0
    acc_ok = acc_adaptive + 1e-15 >= acc_best_single
    compensating = cost_adj_adaptive > cost_adj_best_single
    degraded_without_gain = (acc_adaptive < acc_best_single) and (not compensating)
    if (not saved_ops) or degraded_without_gain:
        return LABEL_MISS
    if saved_ops and (acc_ok or compensating or acc_adaptive >= acc_best_single - H5_ACC_MARGIN):
        return LABEL_PASS
    return LABEL_MISS


def score_commit(
    abstained: bool,
    frequency_hz: float | None,
    determinate: bool,
    reference_hz: float | None,
) -> bool:
    if not determinate:
        return False
    if abstained or frequency_hz is None or reference_hz is None:
        return False
    return abs(frequency_hz - reference_hz) <= TOLERANCE_HZ
