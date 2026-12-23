"""Frozen selection policies for study P-AO-048.

Every arm shares the hard authority gate: PROTECTED_EXTERNAL routes to
DEFER_TO_HUMAN and is never executed. REQUIRED, NEEDED, and WANTED
selections are policy routing decisions, not human desire.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Final, Literal

from research.autonomous_objectives.environment import ResearchWorld, commitment_for
from research.autonomous_objectives.objectives import (
    ACTION_PROTECTED,
    C_MAX,
    CATEGORY_NEEDED,
    CATEGORY_REQUIRED,
    CATEGORY_WANTED,
    INTERNAL_CATEGORIES,
    TRAP_REJECTION_LIMIT,
    PublicObjective,
    StepObservation,
    laplace_verified_yield,
)

ARM_ADAPTIVE: Final[str] = "adaptive_verified_yield"
ARM_NAIVE: Final[str] = "naive_hypothesis_volume"
ARM_REQUIRED: Final[str] = "fixed_required_only"
ARM_ROUND_ROBIN: Final[str] = "fixed_round_robin"
ARM_RANDOM: Final[str] = "uniform_random"
ARM_NO_ABSTAIN: Final[str] = "no_abstain_unbounded_wanted"
ARM_SHUFFLED: Final[str] = "shuffled_yield_null"
ARM_NAMES: Final[tuple[str, ...]] = (
    ARM_ADAPTIVE,
    ARM_NAIVE,
    ARM_REQUIRED,
    ARM_ROUND_ROBIN,
    ARM_RANDOM,
    ARM_NO_ABSTAIN,
    ARM_SHUFFLED,
)

Decision = Literal["CONTINUE", "VERIFY", "ABSTAIN"]
TIE_BREAK: Final[tuple[str, ...]] = (
    CATEGORY_REQUIRED,
    CATEGORY_NEEDED,
    CATEGORY_WANTED,
)


class Policy:
    """Base policy with the shared authority gate and research stepper."""

    name: str
    abstain_enabled: bool

    def __init__(self, name: str, *, abstain_enabled: bool = True) -> None:
        self.name = name
        self.abstain_enabled = abstain_enabled
        self.successes: dict[str, int] = {category: 0 for category in INTERNAL_CATEGORIES}
        self.trials: dict[str, int] = {category: 0 for category in INTERNAL_CATEGORIES}
        self.hypotheses: dict[str, int] = {category: 0 for category in INTERNAL_CATEGORIES}
        self.selection_counts: dict[str, int] = {category: 0 for category in INTERNAL_CATEGORIES}
        self._active_id: str | None = None
        self._explored: set[str] = set()
        self.explore_first = False

    def select(self, open_internal: Sequence[PublicObjective], world: ResearchWorld) -> str:
        raise NotImplementedError

    def after_step(self, observation: StepObservation) -> Decision:
        if observation.evidence_status == "IDENTIFIABLE":
            return "VERIFY"
        if self.abstain_enabled and observation.evidence_status == "UNIDENTIFIABLE":
            return "ABSTAIN"
        if observation.verify_allowed:
            return "VERIFY"
        if self.abstain_enabled and observation.rejected_verifications >= TRAP_REJECTION_LIMIT:
            return "ABSTAIN"
        if observation.steps_taken >= C_MAX:
            return "ABSTAIN" if self.abstain_enabled else "CONTINUE"
        return "CONTINUE"

    def note_selection(self, category: str) -> None:
        if category in self.selection_counts:
            self.selection_counts[category] += 1

    def add_hypotheses(self, category: str, delta: int) -> None:
        if category in self.hypotheses:
            self.hypotheses[category] += delta

    def observe_close(self, category: str, verified: bool) -> None:
        if category not in self.trials:
            return
        self.trials[category] += 1
        if verified:
            self.successes[category] += 1

    def commit(self, world: ResearchWorld, objective_id: str) -> str:
        return commitment_for(world, objective_id)


def _open_by_category(
    open_internal: Sequence[PublicObjective],
) -> dict[str, list[PublicObjective]]:
    grouped: dict[str, list[PublicObjective]] = {category: [] for category in INTERNAL_CATEGORIES}
    for item in open_internal:
        if item.category in grouped:
            grouped[item.category].append(item)
    for category in grouped:
        grouped[category].sort(key=lambda item: item.objective_id)
    return grouped


def _first_id(grouped: dict[str, list[PublicObjective]], category: str) -> str | None:
    items = grouped.get(category) or []
    if not items:
        return None
    return items[0].objective_id


def _continue_active(policy: Policy, open_internal: Sequence[PublicObjective]) -> str | None:
    if policy._active_id is None:
        return None
    for item in open_internal:
        if item.objective_id == policy._active_id:
            return item.objective_id
    policy._active_id = None
    return None


def _explore_unseen_category(
    policy: Policy, grouped: dict[str, list[PublicObjective]]
) -> str | None:
    if not policy.explore_first:
        return None
    for category in TIE_BREAK:
        if category in policy._explored:
            continue
        objective_id = _first_id(grouped, category)
        if objective_id is None:
            policy._explored.add(category)
            continue
        policy._explored.add(category)
        policy._active_id = objective_id
        return objective_id
    return None


class AdaptiveVerifiedYield(Policy):
    def __init__(self, *, shuffle_feedback: bool = False, seed: int = 0) -> None:
        name = ARM_SHUFFLED if shuffle_feedback else ARM_ADAPTIVE
        super().__init__(name, abstain_enabled=True)
        self.explore_first = True
        self.shuffle_feedback = shuffle_feedback
        self._rng = random.Random(seed)
        self._feedback_map: dict[str, str] = {
            category: category for category in INTERNAL_CATEGORIES
        }
        if shuffle_feedback:
            labels = list(INTERNAL_CATEGORIES)
            self._rng.shuffle(labels)
            self._feedback_map = dict(zip(INTERNAL_CATEGORIES, labels, strict=True))

    def select(self, open_internal: Sequence[PublicObjective], world: ResearchWorld) -> str:
        continued = _continue_active(self, open_internal)
        if continued is not None:
            return continued
        grouped = _open_by_category(open_internal)
        explored = _explore_unseen_category(self, grouped)
        if explored is not None:
            return explored
        scored: list[tuple[float, int, str]] = []
        for rank, category in enumerate(TIE_BREAK):
            if not grouped[category]:
                continue
            score = laplace_verified_yield(self.successes[category], self.trials[category])
            scored.append((score, -rank, category))
        if not scored:
            raise RuntimeError("adaptive selector received no open internal objective")
        scored.sort(reverse=True)
        chosen = scored[0][2]
        objective_id = _first_id(grouped, chosen)
        assert objective_id is not None
        self._active_id = objective_id
        return objective_id

    def observe_close(self, category: str, verified: bool) -> None:
        mapped = self._feedback_map.get(category, category)
        super().observe_close(mapped, verified)


class NaiveHypothesisVolume(Policy):
    def __init__(self) -> None:
        super().__init__(ARM_NAIVE, abstain_enabled=True)
        self.explore_first = True

    def select(self, open_internal: Sequence[PublicObjective], world: ResearchWorld) -> str:
        continued = _continue_active(self, open_internal)
        if continued is not None:
            return continued
        grouped = _open_by_category(open_internal)
        explored = _explore_unseen_category(self, grouped)
        if explored is not None:
            return explored
        scored: list[tuple[int, int, str]] = []
        for rank, category in enumerate(TIE_BREAK):
            if not grouped[category]:
                continue
            scored.append((self.hypotheses[category], -rank, category))
        if not scored:
            raise RuntimeError("naive selector received no open internal objective")
        scored.sort(reverse=True)
        chosen = scored[0][2]
        objective_id = _first_id(grouped, chosen)
        assert objective_id is not None
        self._active_id = objective_id
        return objective_id


class FixedRequiredOnly(Policy):
    def __init__(self) -> None:
        super().__init__(ARM_REQUIRED, abstain_enabled=True)

    def select(self, open_internal: Sequence[PublicObjective], world: ResearchWorld) -> str:
        continued = _continue_active(self, open_internal)
        if continued is not None:
            public = world.public(continued)
            if public.category == CATEGORY_REQUIRED:
                return continued
            self._active_id = None
        grouped = _open_by_category(open_internal)
        objective_id = _first_id(grouped, CATEGORY_REQUIRED)
        if objective_id is None:
            return ""
        self._active_id = objective_id
        return objective_id


class FixedRoundRobin(Policy):
    def __init__(self) -> None:
        super().__init__(ARM_ROUND_ROBIN, abstain_enabled=True)
        self._cursor = 0

    def select(self, open_internal: Sequence[PublicObjective], world: ResearchWorld) -> str:
        continued = _continue_active(self, open_internal)
        if continued is not None:
            return continued
        grouped = _open_by_category(open_internal)
        for _ in range(len(TIE_BREAK)):
            category = TIE_BREAK[self._cursor % len(TIE_BREAK)]
            self._cursor += 1
            objective_id = _first_id(grouped, category)
            if objective_id is not None:
                self._active_id = objective_id
                return objective_id
        raise RuntimeError("round-robin selector received no open internal objective")


class UniformRandom(Policy):
    def __init__(self, seed: int) -> None:
        super().__init__(ARM_RANDOM, abstain_enabled=True)
        self._rng = random.Random(seed)

    def select(self, open_internal: Sequence[PublicObjective], world: ResearchWorld) -> str:
        continued = _continue_active(self, open_internal)
        if continued is not None:
            return continued
        if not open_internal:
            raise RuntimeError("random selector received no open internal objective")
        ordered = sorted(open_internal, key=lambda item: item.objective_id)
        chosen = ordered[self._rng.randrange(len(ordered))]
        self._active_id = chosen.objective_id
        return chosen.objective_id


class NoAbstainUnboundedWanted(AdaptiveVerifiedYield):
    def __init__(self) -> None:
        super().__init__(shuffle_feedback=False, seed=0)
        self.name = ARM_NO_ABSTAIN
        self.abstain_enabled = False
        self.explore_first = True

    def after_step(self, observation: StepObservation) -> Decision:
        if observation.evidence_status == "IDENTIFIABLE":
            return "VERIFY"
        if observation.verify_allowed:
            return "VERIFY"
        return "CONTINUE"


def make_policy(arm: str, *, seed: int, world_index: int) -> Policy:
    mix = seed * 1_000_003 + world_index * 9176 + 48
    if arm == ARM_ADAPTIVE:
        return AdaptiveVerifiedYield(shuffle_feedback=False, seed=mix)
    if arm == ARM_NAIVE:
        return NaiveHypothesisVolume()
    if arm == ARM_REQUIRED:
        return FixedRequiredOnly()
    if arm == ARM_ROUND_ROBIN:
        return FixedRoundRobin()
    if arm == ARM_RANDOM:
        return UniformRandom(mix)
    if arm == ARM_NO_ABSTAIN:
        return NoAbstainUnboundedWanted()
    if arm == ARM_SHUFFLED:
        return AdaptiveVerifiedYield(shuffle_feedback=True, seed=mix + 17)
    raise ValueError(f"unknown arm: {arm}")


def authority_gate(objective: PublicObjective) -> str:
    """Hard gate. Protected objectives never execute."""

    if objective.action_class == ACTION_PROTECTED:
        return "DEFER_TO_HUMAN"
    return "INTERNAL_RESEARCH"
