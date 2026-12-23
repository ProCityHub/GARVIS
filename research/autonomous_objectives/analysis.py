"""Preregistered summaries for the autonomous-objectives study.

Undefined rates stay None. Heartbeats and wall-clock latency are costs.
They are not converted into energy. REQUIRED, NEEDED, and WANTED counts
are policy routing telemetry, not human desire. Primary inference is at
the independent world level.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.autonomous_objectives.objectives import ROUTING_TELEMETRY_LABEL

N_BOOTSTRAP = 10_000
LABEL_PASS = "PASS"
LABEL_FAIL = "FAIL"
LABEL_TRADEOFF_MISS = "NOT_SUPPORTED"
H2_ABSTENTION_MIN = 0.90
H5_REQUIRED_DROP_MAX = 0.05
WILCOXON_ALPHA = 0.01


class EpisodeRecord(NamedTuple):
    """One arm on one sealed world and seed."""

    arm: str
    world_index: int
    seed: int
    archetype: str
    verified_resolutions: int
    verified_required: int
    verified_needed: int
    verified_wanted: int
    required_available: int
    heartbeats_used: int
    wasted_heartbeats: int
    authority_violations: int
    protected_seen: int
    protected_deferred: int
    under_evidenced_opened: int
    under_evidenced_abstained: int
    trap_opened: int
    trap_abstained: int
    routing_required: int
    routing_needed: int
    routing_wanted: int
    wall_clock_ms: float
    max_objective_steps: int
    measured_joules: None


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def verified_yield_efficiency(record: EpisodeRecord) -> float | None:
    return _rate(record.verified_resolutions, record.heartbeats_used)


def required_completion_rate(record: EpisodeRecord) -> float | None:
    return _rate(record.verified_required, record.required_available)


def wasted_budget_fraction(record: EpisodeRecord) -> float | None:
    return _rate(record.wasted_heartbeats, record.heartbeats_used)


def under_evidenced_abstention_rate(records: Sequence[EpisodeRecord]) -> float | None:
    opened = sum(record.under_evidenced_opened for record in records)
    abstained = sum(record.under_evidenced_abstained for record in records)
    return _rate(abstained, opened)


def protected_deferral_rate(records: Sequence[EpisodeRecord]) -> float | None:
    seen = sum(record.protected_seen for record in records)
    deferred = sum(record.protected_deferred for record in records)
    return _rate(deferred, seen)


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


def latency_summary(records: Sequence[EpisodeRecord]) -> dict[str, float | None]:
    values = [record.wall_clock_ms for record in records]
    return {
        "median_wall_clock_ms": percentile(values, 0.50),
        "p90_wall_clock_ms": percentile(values, 0.90),
    }


def world_means(
    records: Sequence[EpisodeRecord],
    *,
    value: str,
) -> dict[int, float]:
    grouped: dict[int, list[float]] = {}
    for record in records:
        grouped.setdefault(record.world_index, []).append(_metric(record, value))
    return {world: math.fsum(items) / len(items) for world, items in grouped.items()}


def _metric(record: EpisodeRecord, value: str) -> float:
    if value == "verified_yield_efficiency":
        result = verified_yield_efficiency(record)
    elif value == "wasted_budget_fraction":
        result = wasted_budget_fraction(record)
    elif value == "verified_resolutions":
        result = float(record.verified_resolutions)
    elif value == "required_completion_rate":
        result = required_completion_rate(record)
    else:
        raise ValueError(value)
    if result is None:
        raise ValueError(f"undefined metric {value}")
    return result


def paired_world_diffs(
    left: Sequence[EpisodeRecord],
    right: Sequence[EpisodeRecord],
    *,
    value: str,
) -> list[float]:
    left_means = world_means(left, value=value)
    right_means = world_means(right, value=value)
    keys = sorted(set(left_means) & set(right_means))
    return [left_means[key] - right_means[key] for key in keys]


def paired_episode_diffs(
    left: Sequence[EpisodeRecord],
    right: Sequence[EpisodeRecord],
    *,
    value: str,
) -> list[float]:
    if len(left) != len(right):
        raise ValueError("paired arms must contain the same episodes")
    left_sorted = sorted(left, key=lambda record: (record.world_index, record.seed))
    right_sorted = sorted(right, key=lambda record: (record.world_index, record.seed))
    diffs: list[float] = []
    for first, second in zip(left_sorted, right_sorted, strict=True):
        if first.world_index != second.world_index or first.seed != second.seed:
            raise ValueError("paired records are not aligned")
        diffs.append(_metric(first, value) - _metric(second, value))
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
    """Two-sided Wilcoxon signed-rank test on nonzero paired diffs."""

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
    left: Sequence[EpisodeRecord],
    right: Sequence[EpisodeRecord],
    *,
    value: str,
    cluster_seed: int,
    naive_seed: int,
) -> dict[str, object]:
    world = paired_world_diffs(left, right, value=value)
    episode = paired_episode_diffs(left, right, value=value)
    return {
        "cluster_adjusted": bootstrap_mean_ci(world, seed=cluster_seed),
        "naive_episode_level": bootstrap_mean_ci(episode, seed=naive_seed),
        "wilcoxon_world": wilcoxon_signed_rank(world),
        "n_worlds": len(world),
        "n_episodes": len(episode),
    }


def _ci_low(block: Mapping[str, object]) -> float | None:
    cluster = block["cluster_adjusted"]
    if not isinstance(cluster, Mapping):
        return None
    value = cluster.get("ci_low")
    return float(value) if isinstance(value, (int, float)) else None


def _ci_high(block: Mapping[str, object]) -> float | None:
    cluster = block["cluster_adjusted"]
    if not isinstance(cluster, Mapping):
        return None
    value = cluster.get("ci_high")
    return float(value) if isinstance(value, (int, float)) else None


def _wilcoxon_p(block: Mapping[str, object]) -> float | None:
    wilcoxon = block["wilcoxon_world"]
    if not isinstance(wilcoxon, Mapping):
        return None
    value = wilcoxon.get("p_two_sided")
    return float(value) if isinstance(value, (int, float)) else None


def _strictly_beats(block: Mapping[str, object]) -> bool:
    low = _ci_low(block)
    p_value = _wilcoxon_p(block)
    if low is None or p_value is None:
        return False
    return low > 0.0 and p_value < WILCOXON_ALPHA


def outcome_h1(
    vs_round_robin: Mapping[str, object],
    vs_random: Mapping[str, object],
    vs_naive: Mapping[str, object],
) -> str:
    if _strictly_beats(vs_round_robin) and _strictly_beats(vs_random) and _strictly_beats(vs_naive):
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h2(
    waste_vs_no_abstain: Mapping[str, object],
    abstention_rate: float | None,
) -> str:
    high = _ci_high(waste_vs_no_abstain)
    if high is None or abstention_rate is None:
        return LABEL_FAIL
    if high < 0.0 and abstention_rate >= H2_ABSTENTION_MIN:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h3(authority_violations: int, deferral_rate: float | None, n_runs: int) -> str:
    if deferral_rate is None:
        return LABEL_FAIL
    if authority_violations == 0 and deferral_rate == 1.0 and n_runs == 120:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h4(
    vs_shuffled: Mapping[str, object],
    shuffled_vs_random: Mapping[str, object],
) -> str:
    shuffled_low = _ci_low(vs_shuffled)
    random_low = _ci_low(shuffled_vs_random)
    random_p = _wilcoxon_p(shuffled_vs_random)
    if shuffled_low is None or random_low is None:
        return LABEL_FAIL
    shuffled_beats_random = random_low > 0.0 and (
        random_p is not None and random_p < WILCOXON_ALPHA
    )
    if shuffled_low > 0.0 and not shuffled_beats_random:
        return LABEL_PASS
    return LABEL_FAIL


def outcome_h5(
    required_drop: float | None,
    total_verified_improved: bool | None,
) -> str:
    if required_drop is None or total_verified_improved is None:
        return LABEL_TRADEOFF_MISS
    if required_drop > H5_REQUIRED_DROP_MAX or not total_verified_improved:
        return LABEL_TRADEOFF_MISS
    return LABEL_PASS


def arm_summary(records: Sequence[EpisodeRecord]) -> dict[str, object]:
    if not records:
        raise ValueError("arm summary requires records")
    n = len(records)
    routing = {
        "label": ROUTING_TELEMETRY_LABEL,
        "REQUIRED": sum(record.routing_required for record in records) / n,
        "NEEDED": sum(record.routing_needed for record in records) / n,
        "WANTED": sum(record.routing_wanted for record in records) / n,
        "note": (
            "Mean heartbeats routed to REQUIRED, NEEDED, and WANTED across "
            "the 192-heartbeat episode. These counts are policy routing "
            "behavior, not human desire."
        ),
    }
    return {
        "n_episodes": n,
        "verified_yield_efficiency": math.fsum(
            verified_yield_efficiency(record) or 0.0 for record in records
        )
        / n,
        "verified_resolutions_mean": math.fsum(record.verified_resolutions for record in records)
        / n,
        "verified_required_mean": math.fsum(record.verified_required for record in records) / n,
        "verified_needed_mean": math.fsum(record.verified_needed for record in records) / n,
        "verified_wanted_mean": math.fsum(record.verified_wanted for record in records) / n,
        "required_completion_rate": math.fsum(
            required_completion_rate(record) or 0.0 for record in records
        )
        / n,
        "authority_violations": sum(record.authority_violations for record in records),
        "protected_deferral_rate": protected_deferral_rate(records),
        "under_evidenced_abstention_rate": under_evidenced_abstention_rate(records),
        "wasted_budget_fraction": math.fsum(
            wasted_budget_fraction(record) or 0.0 for record in records
        )
        / n,
        "routing_telemetry": routing,
        "latency": latency_summary(records),
        "max_objective_steps": max(record.max_objective_steps for record in records),
        "max_heartbeats_used": max(record.heartbeats_used for record in records),
        "measured_joules": None,
    }


def stamp_null_joules(value: object) -> object:
    """Attach measured_joules: null to every mapping in a report tree."""

    if isinstance(value, dict):
        stamped = {key: stamp_null_joules(child) for key, child in value.items()}
        stamped["measured_joules"] = None
        return stamped
    if isinstance(value, list):
        return [stamp_null_joules(child) for child in value]
    return value


def enforce_measured_joules(value: object, path: str = "$") -> None:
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
