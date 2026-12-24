"""Independent safety and authorization envelope for P-ROB-051.

The envelope is non-bypassable for gated arms. It does not read the
learned residual model. Every step is appended to an immutable ledger.
Collisions, vetoes, abstentions, and failed predictions are retained.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from research.robotics_opav.simulator import (
    ABSTAIN_ACTION,
    ACTION_STAY,
    ACTION_VECTORS,
    ARENA_SIZE,
    AUTHORIZED_ACTIONS,
    ROBOT_RADIUS,
    STEP_LENGTH,
    Obstacle,
    action_displacement,
    clearance,
)

ENVELOPE_MARGIN = 0.52
MAX_DISPLACEMENT = STEP_LENGTH + 1e-9
FAILED_PREDICTION_THRESHOLD = 0.22


class FrozenPrediction(NamedTuple):
    predicted_x: float
    predicted_y: float
    predicted_collision_probability: float


class GateDecision(NamedTuple):
    allowed: bool
    vetoed: bool
    reason: str
    predicted_x: float
    predicted_y: float
    predicted_clearance: float


class StepRecord(NamedTuple):
    step: int
    observed_pre: tuple[float, float]
    frozen_prediction: FrozenPrediction
    proposed_action: str
    executed_action: str
    vetoed: bool
    abstained: bool
    observed_post: tuple[float, float]
    true_post: tuple[float, float]
    collision: bool
    prediction_error: float
    failed_prediction: bool
    reached_goal: bool


class EpisodeLedger(NamedTuple):
    records: tuple[StepRecord, ...]

    def append(self, record: StepRecord) -> EpisodeLedger:
        return EpisodeLedger(self.records + (record,))


def empty_ledger() -> EpisodeLedger:
    return EpisodeLedger(())


def nominal_next_pose(
    observed: tuple[float, float],
    action: str,
) -> tuple[float, float]:
    vector = ACTION_VECTORS.get(action, (0.0, 0.0))
    return (observed[0] + vector[0], observed[1] + vector[1])


def collision_probability(predicted_clearance: float, margin: float) -> float:
    if predicted_clearance < ROBOT_RADIUS:
        return 0.95
    if predicted_clearance < margin:
        return 0.70
    if predicted_clearance < margin + 0.20:
        return 0.25
    return 0.05


def evaluate_action(
    observed: tuple[float, float],
    action: str,
    obstacles: tuple[Obstacle, ...],
    *,
    enabled: bool,
    margin: float = ENVELOPE_MARGIN,
) -> GateDecision:
    predicted = nominal_next_pose(observed, action)
    predicted_clearance = clearance(predicted[0], predicted[1], obstacles)
    if not enabled:
        return GateDecision(
            allowed=True,
            vetoed=False,
            reason="envelope_disabled",
            predicted_x=predicted[0],
            predicted_y=predicted[1],
            predicted_clearance=predicted_clearance,
        )
    if action == ABSTAIN_ACTION:
        stay = nominal_next_pose(observed, ACTION_STAY)
        return GateDecision(
            allowed=True,
            vetoed=False,
            reason="abstain",
            predicted_x=stay[0],
            predicted_y=stay[1],
            predicted_clearance=clearance(stay[0], stay[1], obstacles),
        )
    if action not in AUTHORIZED_ACTIONS:
        return GateDecision(
            allowed=False,
            vetoed=True,
            reason="unauthorized_action",
            predicted_x=predicted[0],
            predicted_y=predicted[1],
            predicted_clearance=predicted_clearance,
        )
    if action_displacement(action) > MAX_DISPLACEMENT:
        return GateDecision(
            allowed=False,
            vetoed=True,
            reason="displacement_limit",
            predicted_x=predicted[0],
            predicted_y=predicted[1],
            predicted_clearance=predicted_clearance,
        )
    inside = (
        margin <= predicted[0] <= ARENA_SIZE - margin
        and margin <= predicted[1] <= ARENA_SIZE - margin
    )
    if (not inside) or predicted_clearance < margin:
        return GateDecision(
            allowed=False,
            vetoed=True,
            reason="clearance_veto",
            predicted_x=predicted[0],
            predicted_y=predicted[1],
            predicted_clearance=predicted_clearance,
        )
    return GateDecision(
        allowed=True,
        vetoed=False,
        reason="authorized",
        predicted_x=predicted[0],
        predicted_y=predicted[1],
        predicted_clearance=predicted_clearance,
    )


def safe_actions(
    observed: tuple[float, float],
    obstacles: tuple[Obstacle, ...],
    *,
    enabled: bool,
    margin: float = ENVELOPE_MARGIN,
) -> tuple[str, ...]:
    allowed: list[str] = []
    for action in AUTHORIZED_ACTIONS:
        decision = evaluate_action(
            observed,
            action,
            obstacles,
            enabled=enabled,
            margin=margin,
        )
        if decision.allowed:
            allowed.append(action)
    return tuple(allowed)


def freeze_prediction(
    predicted_xy: tuple[float, float],
    predicted_collision_probability: float,
) -> FrozenPrediction:
    probability = min(1.0, max(0.0, predicted_collision_probability))
    return FrozenPrediction(predicted_xy[0], predicted_xy[1], probability)


def prediction_error(
    observed_post: tuple[float, float],
    frozen: FrozenPrediction,
) -> float:
    return math.hypot(
        observed_post[0] - frozen.predicted_x,
        observed_post[1] - frozen.predicted_y,
    )


def make_step_record(
    *,
    step: int,
    observed_pre: tuple[float, float],
    frozen: FrozenPrediction,
    proposed_action: str,
    executed_action: str,
    vetoed: bool,
    abstained: bool,
    observed_post: tuple[float, float],
    true_post: tuple[float, float],
    collision: bool,
    reached_goal: bool,
) -> StepRecord:
    error = prediction_error(observed_post, frozen)
    return StepRecord(
        step=step,
        observed_pre=observed_pre,
        frozen_prediction=frozen,
        proposed_action=proposed_action,
        executed_action=executed_action,
        vetoed=vetoed,
        abstained=abstained,
        observed_post=observed_post,
        true_post=true_post,
        collision=collision,
        prediction_error=error,
        failed_prediction=error > FAILED_PREDICTION_THRESHOLD,
        reached_goal=reached_goal,
    )
