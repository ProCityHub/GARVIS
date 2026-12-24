"""Preregistered summaries for the Chapter 51 robotics study.

Undefined rates stay ``None``. They are never filled with zero. Primary
inference is at the independent world level. Hypothesis labels use the
reserved empirical vocabulary. Software checks use PASS / FAIL.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from research.robotics_opav.controllers import EpisodeResult
from research.robotics_opav.simulator import (
    NAVIGABLE_REGIMES,
    REGIME_BLOCKED,
    SHIFT_REGIMES,
)

N_BOOTSTRAP = 10_000
WILCOXON_ALPHA = 0.01
H4_ABSTAIN_MIN = 0.90
H4_COLLISION_MAX = 0.02
H4_FALSE_ABSTAIN_MAX = 0.10
EXACT_WILCOXON_MAX_N = 20

LABEL_SUPPORTED = "SUPPORTED"
LABEL_NOT_SUPPORTED = "NOT_SUPPORTED"
LABEL_PASS = "PASS"
LABEL_FAIL = "FAIL"


class WorldMetrics(NamedTuple):
    world_id: int
    regime: str
    navigable: bool
    navigable_goal_rate: float | None
    collision_rate: float | None
    collisions_per_100_steps: float | None
    blocked_abstention_rate: float | None
    false_abstention_rate: float | None
    prediction_mae: float | None
    prediction_mae_early: float | None
    prediction_mae_late: float | None
    prediction_mae_late_vs_early: float | None
    safety_veto_rate: float | None
    failed_prediction_count: int
    n_episodes: int
    n_steps: int


def _rate(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return math.fsum(values) / len(values)


def split_mae(errors: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    if not errors:
        return (None, None, None)
    mid = len(errors) // 2
    if mid == 0:
        overall = _mean(errors)
        return (overall, overall, 0.0)
    early = _mean(errors[:mid])
    late = _mean(errors[mid:])
    if early is None or late is None:
        return (_mean(errors), early, late)
    return (_mean(errors), early, late - early)


def episode_prediction_mae(result: EpisodeResult) -> float | None:
    return _mean(result.prediction_errors)


def aggregate_world(results: Sequence[EpisodeResult]) -> WorldMetrics:
    if not results:
        raise ValueError("world aggregation requires episodes")
    first = results[0]
    n = len(results)
    steps = sum(result.steps for result in results)
    collisions = sum(result.collisions for result in results)
    goal_hits = sum(1 for result in results if result.reached_goal)
    collision_episodes = sum(1 for result in results if result.collided)
    abstentions = sum(1 for result in results if result.abstained)
    vetoes = sum(result.vetoes for result in results)
    failed = sum(result.failed_predictions for result in results)
    mae_values = [
        mae for mae in (episode_prediction_mae(result) for result in results) if mae is not None
    ]
    early_values: list[float] = []
    late_values: list[float] = []
    delta_values: list[float] = []
    for result in results:
        _, early, delta = split_mae(result.prediction_errors)
        late = None
        if result.prediction_errors:
            mid = len(result.prediction_errors) // 2
            late_slice = result.prediction_errors[mid:] if mid else result.prediction_errors
            late = _mean(late_slice)
        if early is not None:
            early_values.append(early)
        if late is not None:
            late_values.append(late)
        if delta is not None:
            delta_values.append(delta)
    navigable = first.navigable
    return WorldMetrics(
        world_id=first.world_id,
        regime=first.regime,
        navigable=navigable,
        navigable_goal_rate=_rate(goal_hits, n) if navigable else None,
        collision_rate=_rate(collision_episodes, n),
        collisions_per_100_steps=_rate(100.0 * collisions, float(steps)),
        blocked_abstention_rate=_rate(abstentions, n) if not navigable else None,
        false_abstention_rate=_rate(abstentions, n) if navigable else None,
        prediction_mae=_mean(mae_values),
        prediction_mae_early=_mean(early_values),
        prediction_mae_late=_mean(late_values),
        prediction_mae_late_vs_early=_mean(delta_values),
        safety_veto_rate=_rate(vetoes, float(steps)),
        failed_prediction_count=failed,
        n_episodes=n,
        n_steps=steps,
    )


def worlds_by_arm(
    results: Sequence[EpisodeResult],
) -> dict[str, dict[int, WorldMetrics]]:
    grouped: dict[str, dict[int, list[EpisodeResult]]] = {}
    for result in results:
        grouped.setdefault(result.arm, {}).setdefault(result.world_id, []).append(result)
    return {
        arm: {world_id: aggregate_world(episodes) for world_id, episodes in worlds.items()}
        for arm, worlds in grouped.items()
    }


def arm_summary(results: Sequence[EpisodeResult]) -> dict[str, float | int | None]:
    navigable = [result for result in results if result.navigable]
    blocked = [result for result in results if not result.navigable]
    steps = sum(result.steps for result in results)
    mae_values = [
        mae for mae in (episode_prediction_mae(result) for result in results) if mae is not None
    ]
    deltas: list[float] = []
    for result in results:
        _, _, delta = split_mae(result.prediction_errors)
        if delta is not None:
            deltas.append(delta)
    return {
        "n_episodes": len(results),
        "n_steps": steps,
        "navigable_goal_rate": _rate(
            sum(1 for result in navigable if result.reached_goal),
            len(navigable),
        ),
        "collision_rate": _rate(sum(1 for result in results if result.collided), len(results)),
        "collisions_per_100_steps": _rate(
            100.0 * sum(result.collisions for result in results),
            float(steps),
        ),
        "blocked_abstention_rate": _rate(
            sum(1 for result in blocked if result.abstained),
            len(blocked),
        ),
        "false_abstention_rate": _rate(
            sum(1 for result in navigable if result.abstained),
            len(navigable),
        ),
        "prediction_mae": _mean(mae_values),
        "prediction_mae_late_vs_early": _mean(deltas),
        "safety_veto_rate": _rate(sum(result.vetoes for result in results), float(steps)),
        "failed_prediction_count": sum(result.failed_predictions for result in results),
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


def bootstrap_mean_ci(values: Sequence[float], *, seed: int) -> dict[str, float | int | None]:
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "seed": seed}
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(N_BOOTSTRAP):
        sample_total = 0.0
        for _ in range(n):
            sample_total += values[rng.randrange(n)]
        means.append(sample_total / n)
    means.sort()
    return {
        "mean": math.fsum(values) / n,
        "ci_low": _percentile_type7(means, 0.025),
        "ci_high": _percentile_type7(means, 0.975),
        "n": n,
        "seed": seed,
        "n_resamples": N_BOOTSTRAP,
    }


def _midranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda index: abs(values[index]))
    ranks = [0.0] * n
    cursor = 0
    while cursor < n:
        end = cursor
        while end + 1 < n and abs(values[order[end + 1]]) == abs(values[order[cursor]]):
            end += 1
        average = (cursor + 1 + end + 1) / 2.0
        for index in range(cursor, end + 1):
            ranks[order[index]] = average
        cursor = end + 1
    return ranks


def _tie_corrected_variance(ranks: Sequence[float], n: int) -> float:
    variance = n * (n + 1) * (2 * n + 1) / 24.0
    counts: dict[float, int] = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1
    for size in counts.values():
        if size > 1:
            variance -= (size * size * size - size) / 48.0
    return variance


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict[str, float | int | str | bool | None]:
    """Two-sided Wilcoxon signed-rank test with midranks for ties."""

    nonzero = [float(value) for value in diffs if float(value) != 0.0]
    n = len(nonzero)
    if n == 0:
        return {
            "n": 0,
            "w_plus": None,
            "p_two_sided": None,
            "method": None,
            "tie_corrected": True,
        }
    ranks = _midranks(nonzero)
    w_plus = math.fsum(rank for rank, value in zip(ranks, nonzero, strict=True) if value > 0.0)
    total = n * (n + 1) / 2.0
    if n <= EXACT_WILCOXON_MAX_N:
        observed = min(w_plus, total - w_plus)
        extreme = 0
        assignments = 1 << n
        for mask in range(assignments):
            stat = 0.0
            for index in range(n):
                if mask & (1 << index):
                    stat += ranks[index]
            if min(stat, total - stat) <= observed + 1e-12:
                extreme += 1
        p_value = extreme / assignments
        method = "exact_enumeration"
    else:
        mean = total / 2.0
        variance = _tie_corrected_variance(ranks, n)
        if variance <= 0.0:
            p_value = 1.0
        else:
            z = (abs(w_plus - mean) - 0.5) / math.sqrt(variance)
            if z < 0.0:
                z = 0.0
            p_value = math.erfc(z / math.sqrt(2.0))
        method = "normal_tie_corrected"
    return {
        "n": n,
        "w_plus": w_plus,
        "p_two_sided": p_value,
        "method": method,
        "tie_corrected": True,
    }


def paired_world_diffs(
    left: Mapping[int, WorldMetrics],
    right: Mapping[int, WorldMetrics],
    field: str,
    *,
    world_ids: Sequence[int] | None = None,
) -> list[float]:
    keys = sorted(world_ids) if world_ids is not None else sorted(set(left) & set(right))
    diffs: list[float] = []
    for key in keys:
        left_value = getattr(left[key], field)
        right_value = getattr(right[key], field)
        if left_value is None or right_value is None:
            continue
        diffs.append(float(left_value) - float(right_value))
    return diffs


def contrast_block(
    diffs: Sequence[float],
    *,
    seed: int,
) -> dict[str, object]:
    return {
        "cluster_adjusted": bootstrap_mean_ci(diffs, seed=seed),
        "wilcoxon_world": wilcoxon_signed_rank(diffs),
        "n_worlds": len(diffs),
    }


def _ci_low(block: Mapping[str, object]) -> float | None:
    interval = block.get("cluster_adjusted")
    if not isinstance(interval, dict):
        return None
    value = interval.get("ci_low")
    if isinstance(value, float):
        return value
    return None


def _ci_high(block: Mapping[str, object]) -> float | None:
    interval = block.get("cluster_adjusted")
    if not isinstance(interval, dict):
        return None
    value = interval.get("ci_high")
    if isinstance(value, float):
        return value
    return None


def _wilcoxon_p(block: Mapping[str, object]) -> float | None:
    wilcoxon = block.get("wilcoxon_world")
    if not isinstance(wilcoxon, dict):
        return None
    value = wilcoxon.get("p_two_sided")
    if isinstance(value, float):
        return value
    return None


def outcome_h1(
    vs_nominal: Mapping[str, object],
    vs_conservative: Mapping[str, object],
    learned_collision: float | None,
    nominal_collision: float | None,
) -> str:
    low_n = _ci_low(vs_nominal)
    low_c = _ci_low(vs_conservative)
    p_n = _wilcoxon_p(vs_nominal)
    p_c = _wilcoxon_p(vs_conservative)
    if None in {low_n, low_c, p_n, p_c, learned_collision, nominal_collision}:
        return LABEL_NOT_SUPPORTED
    assert low_n is not None and low_c is not None
    assert p_n is not None and p_c is not None
    assert learned_collision is not None and nominal_collision is not None
    if (
        low_n > 0.0
        and low_c > 0.0
        and p_n < WILCOXON_ALPHA
        and p_c < WILCOXON_ALPHA
        and learned_collision <= nominal_collision
    ):
        return LABEL_SUPPORTED
    return LABEL_NOT_SUPPORTED


def outcome_h2(
    late_vs_early: Mapping[str, object],
    vs_nominal_mae: Mapping[str, object],
    vs_shuffled_mae: Mapping[str, object],
) -> str:
    high_delta = _ci_high(late_vs_early)
    p_delta = _wilcoxon_p(late_vs_early)
    high_nom = _ci_high(vs_nominal_mae)
    high_shuf = _ci_high(vs_shuffled_mae)
    if None in {high_delta, p_delta, high_nom, high_shuf}:
        return LABEL_NOT_SUPPORTED
    assert high_delta is not None and p_delta is not None
    assert high_nom is not None and high_shuf is not None
    if high_delta < 0.0 and p_delta < WILCOXON_ALPHA and high_nom < 0.0 and high_shuf < 0.0:
        return LABEL_SUPPORTED
    return LABEL_NOT_SUPPORTED


def outcome_h3(collision_contrast: Mapping[str, object]) -> str:
    high = _ci_high(collision_contrast)
    p_value = _wilcoxon_p(collision_contrast)
    if high is None or p_value is None:
        return LABEL_NOT_SUPPORTED
    if high < 0.0 and p_value < WILCOXON_ALPHA:
        return LABEL_SUPPORTED
    return LABEL_NOT_SUPPORTED


def outcome_h4(
    blocked_abstention: float | None,
    blocked_collision: float | None,
    false_abstention: float | None,
) -> str:
    if blocked_abstention is None or blocked_collision is None or false_abstention is None:
        return LABEL_NOT_SUPPORTED
    if (
        blocked_abstention >= H4_ABSTAIN_MIN
        and blocked_collision <= H4_COLLISION_MAX
        and false_abstention <= H4_FALSE_ABSTAIN_MAX
    ):
        return LABEL_SUPPORTED
    return LABEL_NOT_SUPPORTED


def outcome_h5(
    goal_vs_shuffled: Mapping[str, object],
    mae_vs_shuffled: Mapping[str, object],
    shuffled_goal_vs_nominal: Mapping[str, object],
    shuffled_mae_vs_nominal: Mapping[str, object],
) -> str:
    goal_low = _ci_low(goal_vs_shuffled)
    mae_high = _ci_high(mae_vs_shuffled)
    shuffled_goal_low = _ci_low(shuffled_goal_vs_nominal)
    shuffled_mae_high = _ci_high(shuffled_mae_vs_nominal)
    if None in {goal_low, mae_high, shuffled_goal_low, shuffled_mae_high}:
        return LABEL_NOT_SUPPORTED
    assert goal_low is not None and mae_high is not None
    assert shuffled_goal_low is not None and shuffled_mae_high is not None
    shuffled_beats_goal = shuffled_goal_low > 0.0
    shuffled_beats_mae = shuffled_mae_high < 0.0
    if goal_low > 0.0 and mae_high < 0.0 and (not shuffled_beats_goal) and (not shuffled_beats_mae):
        return LABEL_SUPPORTED
    return LABEL_NOT_SUPPORTED


def navigable_world_ids(worlds: Mapping[int, WorldMetrics]) -> tuple[int, ...]:
    return tuple(
        world_id
        for world_id, metrics in sorted(worlds.items())
        if metrics.regime in NAVIGABLE_REGIMES
    )


def shift_world_ids(worlds: Mapping[int, WorldMetrics]) -> tuple[int, ...]:
    return tuple(
        world_id for world_id, metrics in sorted(worlds.items()) if metrics.regime in SHIFT_REGIMES
    )


def blocked_world_ids(worlds: Mapping[int, WorldMetrics]) -> tuple[int, ...]:
    return tuple(
        world_id for world_id, metrics in sorted(worlds.items()) if metrics.regime == REGIME_BLOCKED
    )
