"""Eight frozen arms for P-SPR-059.

Every arm receives the same cases and the same candidate-evaluation
budget. Oracle and chance-weighted helpers are sanity controls, not
hypothesis arms.
"""

from __future__ import annotations

import random
from typing import Any

from research.spirit_coordinator.coordinator import (
    Decision,
    ReliabilityTable,
    mode_frequencies,
    select_clarify,
    select_fixed,
    select_oracle,
    select_random,
    select_spirit,
    train_spirit_table,
)
from research.spirit_coordinator.worlds import (
    CONFIG,
    Case,
    shuffle_emotions,
    shuffle_seed_for,
)

ARM_FIXED_CONSCIOUS = "fixed_conscious"
ARM_FIXED_SUBCONSCIOUS = "fixed_subconscious"
ARM_FIXED_SUPER = "fixed_supersubconscious"
ARM_ALWAYS_CLARIFY = "always_clarify"
ARM_RANDOM = "random_selector"
ARM_SPIRIT = "spirit"
ARM_SPIRIT_EMOTION = "spirit_emotion"
ARM_SPIRIT_SHUFFLED = "spirit_shuffled_emotion"
ARM_ORACLE = "oracle"

FIXED_ARMS = (ARM_FIXED_CONSCIOUS, ARM_FIXED_SUBCONSCIOUS, ARM_FIXED_SUPER)
HYPOTHESIS_ARMS = tuple(str(name) for name in CONFIG["arms"])
FIXED_MODE = {
    ARM_FIXED_CONSCIOUS: "conscious",
    ARM_FIXED_SUBCONSCIOUS: "subconscious",
    ARM_FIXED_SUPER: "supersubconscious",
}


def cases_for_arm(arm: str, cases: list[Case], world: str, seed: int, split: str) -> list[Case]:
    if arm == ARM_SPIRIT_SHUFFLED:
        return shuffle_emotions(cases, shuffle_seed_for(world, seed, split))
    return cases


def fit_world_table(world: str, tuning_seeds: tuple[int, ...], generate: Any) -> ReliabilityTable:
    pooled: list[Case] = []
    for seed in tuning_seeds:
        pooled.extend(generate(world, seed, "tune"))
    return train_spirit_table(pooled)


def spirit_tuning_frequencies(
    world: str,
    tuning_seeds: tuple[int, ...],
    table: ReliabilityTable,
    generate: Any,
) -> dict[str, float]:
    decisions: list[Decision] = []
    for seed in tuning_seeds:
        for case in generate(world, seed, "tune"):
            decisions.append(select_spirit(case, table, use_emotion=False))
    return mode_frequencies(decisions)


def decide_arm(
    arm: str,
    case: Case,
    table: ReliabilityTable,
    mode_probs: dict[str, float],
    rng: random.Random,
) -> Decision:
    if arm in FIXED_MODE:
        return select_fixed(case, FIXED_MODE[arm], table)
    if arm == ARM_ALWAYS_CLARIFY:
        return select_clarify(case, table)
    if arm == ARM_RANDOM:
        return select_random(case, table, mode_probs, rng.random())
    if arm == ARM_SPIRIT:
        return select_spirit(case, table, use_emotion=False)
    if arm in {ARM_SPIRIT_EMOTION, ARM_SPIRIT_SHUFFLED}:
        return select_spirit(case, table, use_emotion=True)
    if arm == ARM_ORACLE:
        return select_oracle(case)
    raise ValueError(f"unknown arm {arm}")
