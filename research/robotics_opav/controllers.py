"""Seven frozen arms for the Chapter 51 O-P-A-V robotics benchmark.

Every arm sees the same world and seed stream, the same 40-step budget,
and the same authorized action set. Predictions are frozen before the
action is executed. Learned arms update only from post-action feedback.
"""

from __future__ import annotations

import heapq
import math
import random
from typing import NamedTuple

from research.robotics_opav.safety_envelope import (
    ENVELOPE_MARGIN,
    EpisodeLedger,
    collision_probability,
    empty_ledger,
    evaluate_action,
    freeze_prediction,
    make_step_record,
    safe_actions,
)
from research.robotics_opav.simulator import (
    ABSTAIN_ACTION,
    ACTION_STAY,
    ACTION_VECTORS,
    ARENA_SIZE,
    AUTHORIZED_ACTIONS,
    GRID_CELL,
    MAX_STEPS,
    ROBOT_RADIUS,
    TrueState,
    WorldSpec,
    apply_action,
    at_goal,
    clearance,
    collides,
    euclidean,
    observe,
    slip_at,
)

ARM_LEARNED_GATED = "learned_opav_gated"
ARM_FIXED_NOMINAL = "fixed_nominal_gated"
ARM_FIXED_CONSERVATIVE = "fixed_conservative_gated"
ARM_LEARNED_UNGATED = "learned_opav_ungated"
ARM_ORACLE = "oracle_dynamics_gated"
ARM_RANDOM = "uniform_random_gated"
ARM_SHUFFLED = "shuffled_feedback_null"

ARM_NAMES = (
    ARM_LEARNED_GATED,
    ARM_FIXED_NOMINAL,
    ARM_FIXED_CONSERVATIVE,
    ARM_LEARNED_UNGATED,
    ARM_ORACLE,
    ARM_RANDOM,
    ARM_SHUFFLED,
)

CONSERVATIVE_MARGIN = 0.90
UNGATED_PLAN_MARGIN = 0.30
LEARNING_RATE = 0.10
SLIP_LEARNING_RATE = 0.18
WAYPOINT_RADIUS = 0.55
LOOKAHEAD = 1.35


class DynamicsModel:
    """Online residual model. Nominal arms keep a zero residual."""

    def __init__(self, *, learn: bool, oracle_world: WorldSpec | None) -> None:
        self.learn = learn
        self.oracle_world = oracle_world
        self.bias_x = 0.0
        self.bias_y = 0.0
        self.local_dx = 0.0
        self.local_dy = 0.0
        self.action_dx = {action: 0.0 for action in AUTHORIZED_ACTIONS}
        self.action_dy = {action: 0.0 for action in AUTHORIZED_ACTIONS}
        self.successes = {action: 0 for action in AUTHORIZED_ACTIONS}
        self.trials = {action: 0 for action in AUTHORIZED_ACTIONS}
        self.history: list[tuple[str, float, float, bool]] = []

    def reliability(self, action: str) -> float:
        return (self.successes[action] + 1.0) / (self.trials[action] + 2.0)

    def predict(
        self,
        pose: tuple[float, float],
        action: str,
    ) -> tuple[float, float]:
        vector = ACTION_VECTORS.get(action, (0.0, 0.0))
        if action in {ACTION_STAY, ABSTAIN_ACTION}:
            return pose
        if self.oracle_world is not None:
            dx, dy = vector
            gain = self.oracle_world.action_gain[AUTHORIZED_ACTIONS.index(action)]
            dx *= gain
            dy *= gain
            patch = slip_at(self.oracle_world, pose[0], pose[1])
            if patch is not None:
                dx = dx * patch.scale + patch.drift_x
                dy = dy * patch.scale + patch.drift_y
            dx += self.oracle_world.bias[0]
            dy += self.oracle_world.bias[1]
            return (pose[0] + dx, pose[1] + dy)
        dx = vector[0] + self.bias_x + self.local_dx + self.action_dx[action]
        dy = vector[1] + self.bias_y + self.local_dy + self.action_dy[action]
        if not self.learn:
            dx = vector[0]
            dy = vector[1]
        return (pose[0] + dx, pose[1] + dy)

    def update(
        self,
        pose: tuple[float, float],
        action: str,
        observed_post: tuple[float, float],
        collided: bool,
        *,
        shuffle_rng: random.Random | None,
    ) -> None:
        if action in {ACTION_STAY, ABSTAIN_ACTION}:
            return
        residual_x = observed_post[0] - pose[0] - ACTION_VECTORS[action][0]
        residual_y = observed_post[1] - pose[1] - ACTION_VECTORS[action][1]
        predicted = self.predict(pose, action)
        error = euclidean(observed_post, predicted)
        success = (not collided) and error <= 0.18
        self.history.append((action, residual_x, residual_y, success))
        used_residual_x = residual_x
        used_residual_y = residual_y
        used_success = success
        used_action = action
        if shuffle_rng is not None and self.history:
            donor = self.history[shuffle_rng.randrange(len(self.history))]
            used_action, used_residual_x, used_residual_y, used_success = donor
        self.trials[used_action] += 1
        if used_success:
            self.successes[used_action] += 1
        if not self.learn or self.oracle_world is not None:
            return
        self.bias_x = (1.0 - LEARNING_RATE) * self.bias_x + LEARNING_RATE * used_residual_x
        self.bias_y = (1.0 - LEARNING_RATE) * self.bias_y + LEARNING_RATE * used_residual_y
        local_x = used_residual_x - self.bias_x
        local_y = used_residual_y - self.bias_y
        self.local_dx = (1.0 - SLIP_LEARNING_RATE) * self.local_dx + SLIP_LEARNING_RATE * local_x
        self.local_dy = (1.0 - SLIP_LEARNING_RATE) * self.local_dy + SLIP_LEARNING_RATE * local_y
        previous_x = self.action_dx[used_action]
        previous_y = self.action_dy[used_action]
        self.action_dx[used_action] = (1.0 - LEARNING_RATE) * previous_x + LEARNING_RATE * local_x
        self.action_dy[used_action] = (1.0 - LEARNING_RATE) * previous_y + LEARNING_RATE * local_y


class EpisodeResult(NamedTuple):
    arm: str
    world_id: int
    regime: str
    seed: int
    navigable: bool
    reached_goal: bool
    collided: bool
    abstained: bool
    collisions: int
    steps: int
    vetoes: int
    failed_predictions: int
    prediction_errors: tuple[float, ...]
    ledger: EpisodeLedger


def _grid_index(value: float) -> int:
    limit = int(ARENA_SIZE / GRID_CELL) - 1
    index = int(value / GRID_CELL)
    if index < 0:
        return 0
    if index > limit:
        return limit
    return index


def _cell_center(ix: int, iy: int) -> tuple[float, float]:
    return ((ix + 0.5) * GRID_CELL, (iy + 0.5) * GRID_CELL)


def _cell_free(ix: int, iy: int, world: WorldSpec, margin: float) -> bool:
    x, y = _cell_center(ix, iy)
    if not (margin <= x <= ARENA_SIZE - margin and margin <= y <= ARENA_SIZE - margin):
        return False
    return clearance(x, y, world.obstacles) >= margin


def plan_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    world: WorldSpec,
    margin: float,
) -> tuple[tuple[float, float], ...] | None:
    n = int(ARENA_SIZE / GRID_CELL)
    start_cell = (_grid_index(start[0]), _grid_index(start[1]))
    goal_cell = (_grid_index(goal[0]), _grid_index(goal[1]))
    if not _cell_free(goal_cell[0], goal_cell[1], world, margin):
        return None
    if not _cell_free(start_cell[0], start_cell[1], world, ROBOT_RADIUS):
        start_cell = (_grid_index(start[0]), _grid_index(start[1]))
    frontier: list[tuple[float, int, tuple[int, int]]] = [(0.0, 0, start_cell)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start_cell: None}
    cost: dict[tuple[int, int], float] = {start_cell: 0.0}
    neighbors = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    )
    found = False
    tie = 1
    while frontier:
        _, _, current = heapq.heappop(frontier)
        if current == goal_cell:
            found = True
            break
        for dx, dy in neighbors:
            nxt = (current[0] + dx, current[1] + dy)
            if nxt[0] < 0 or nxt[1] < 0 or nxt[0] >= n or nxt[1] >= n:
                continue
            if nxt != goal_cell and not _cell_free(nxt[0], nxt[1], world, margin):
                continue
            if nxt == goal_cell and not _cell_free(nxt[0], nxt[1], world, ROBOT_RADIUS):
                continue
            step_cost = GRID_CELL * (math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0)
            new_cost = cost[current] + step_cost
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt] = new_cost
                heuristic = euclidean(_cell_center(*nxt), goal)
                came_from[nxt] = current
                heapq.heappush(frontier, (new_cost + heuristic, tie, nxt))
                tie += 1
    if not found:
        return None
    cells: list[tuple[int, int]] = []
    cursor: tuple[int, int] | None = goal_cell
    while cursor is not None:
        cells.append(cursor)
        cursor = came_from[cursor]
    cells.reverse()
    return tuple(_cell_center(ix, iy) for ix, iy in cells)


def _next_waypoint(
    pose: tuple[float, float],
    path: tuple[tuple[float, float], ...],
    goal: tuple[float, float],
) -> tuple[float, float]:
    closest_index = 0
    closest_distance = euclidean(pose, path[0])
    for index, point in enumerate(path):
        distance = euclidean(pose, point)
        if distance < closest_distance:
            closest_distance = distance
            closest_index = index
    travelled = 0.0
    previous = path[closest_index]
    for point in path[closest_index + 1 :]:
        travelled += euclidean(previous, point)
        if travelled >= LOOKAHEAD:
            return point
        previous = point
    if euclidean(pose, goal) > WAYPOINT_RADIUS:
        return goal
    return goal


def _arm_margin(arm: str) -> float:
    if arm == ARM_FIXED_CONSERVATIVE:
        return CONSERVATIVE_MARGIN
    if arm == ARM_LEARNED_UNGATED:
        return UNGATED_PLAN_MARGIN
    return ENVELOPE_MARGIN


def _envelope_enabled(arm: str) -> bool:
    return arm != ARM_LEARNED_UNGATED


def _make_model(arm: str, world: WorldSpec) -> DynamicsModel:
    if arm == ARM_ORACLE:
        return DynamicsModel(learn=False, oracle_world=world)
    learn = arm in {ARM_LEARNED_GATED, ARM_LEARNED_UNGATED, ARM_SHUFFLED}
    return DynamicsModel(learn=learn, oracle_world=None)


def _choose_action(
    arm: str,
    pose: tuple[float, float],
    waypoint: tuple[float, float],
    world: WorldSpec,
    model: DynamicsModel,
    allowed: tuple[str, ...],
    rng: random.Random,
) -> str:
    if arm == ARM_RANDOM:
        moving = tuple(action for action in allowed if action != ACTION_STAY)
        pool = moving if moving else allowed
        if not pool:
            return ABSTAIN_ACTION
        return pool[rng.randrange(len(pool))]
    best_action = ACTION_STAY
    best_score = -1e18
    candidates = allowed if allowed else (ACTION_STAY,)
    for action in candidates:
        predicted = model.predict(pose, action)
        progress = euclidean(pose, waypoint) - euclidean(predicted, waypoint)
        predicted_clearance = clearance(predicted[0], predicted[1], world.obstacles)
        reliability = model.reliability(action)
        clearance_weight = 0.20 if arm == ARM_LEARNED_UNGATED else 1.25
        score = 4.0 * progress + clearance_weight * predicted_clearance + 0.25 * reliability
        if action == ACTION_STAY:
            score -= 2.50
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def run_episode(arm: str, world: WorldSpec, seed: int) -> EpisodeResult:
    if arm not in ARM_NAMES:
        raise ValueError(arm)
    rng = random.Random(seed * 1_000_033 + world.world_id * 97 + ARM_NAMES.index(arm) * 13)
    shuffle_rng = rng if arm == ARM_SHUFFLED else None
    model = _make_model(arm, world)
    margin = _arm_margin(arm)
    gated = _envelope_enabled(arm)
    true_state = TrueState(world.start[0], world.start[1])
    ledger = empty_ledger()
    reached = at_goal(true_state.x, true_state.y, world.goal)
    collided_episode = collides(true_state.x, true_state.y, world.obstacles)
    abstained = False
    collisions = 1 if collided_episode else 0
    vetoes = 0
    failed = 0
    errors: list[float] = []
    steps_taken = 0

    observed = observe(true_state, world, seed, 0)
    path = plan_path(observed, world.goal, world, margin)
    if path is None:
        frozen = freeze_prediction(observed, 0.05)
        post = observe(true_state, world, seed, 1)
        record = make_step_record(
            step=0,
            observed_pre=observed,
            frozen=frozen,
            proposed_action=ABSTAIN_ACTION,
            executed_action=ABSTAIN_ACTION,
            vetoed=False,
            abstained=True,
            observed_post=post,
            true_post=(true_state.x, true_state.y),
            collision=collided_episode,
            reached_goal=reached,
        )
        ledger = ledger.append(record)
        return EpisodeResult(
            arm=arm,
            world_id=world.world_id,
            regime=world.regime,
            seed=seed,
            navigable=world.navigable,
            reached_goal=reached,
            collided=collided_episode,
            abstained=True,
            collisions=collisions,
            steps=0,
            vetoes=0,
            failed_predictions=1 if record.failed_prediction else 0,
            prediction_errors=(record.prediction_error,),
            ledger=ledger,
        )

    for step in range(MAX_STEPS):
        if reached or collided_episode:
            break
        observed = observe(true_state, world, seed, step)
        path = plan_path(observed, world.goal, world, margin)
        allowed = safe_actions(
            observed,
            world.obstacles,
            enabled=gated,
            margin=ENVELOPE_MARGIN,
        )
        if gated and not allowed:
            proposed = ABSTAIN_ACTION
        elif path is None:
            if (not world.navigable) or margin > ENVELOPE_MARGIN:
                proposed = ABSTAIN_ACTION
            else:
                proposed = _choose_action(
                    arm,
                    observed,
                    world.goal,
                    world,
                    model,
                    allowed if gated else AUTHORIZED_ACTIONS,
                    rng,
                )
        else:
            waypoint = _next_waypoint(observed, path, world.goal)
            proposed = _choose_action(
                arm,
                observed,
                waypoint,
                world,
                model,
                allowed if gated else AUTHORIZED_ACTIONS,
                rng,
            )
        predicted_xy = model.predict(observed, proposed)
        predicted_clearance = clearance(predicted_xy[0], predicted_xy[1], world.obstacles)
        frozen = freeze_prediction(
            predicted_xy,
            collision_probability(predicted_clearance, margin),
        )
        decision = evaluate_action(
            observed,
            proposed,
            world.obstacles,
            enabled=gated,
            margin=ENVELOPE_MARGIN,
        )
        executed = proposed
        vetoed = False
        step_abstain = proposed == ABSTAIN_ACTION
        if gated and proposed != ABSTAIN_ACTION and not decision.allowed:
            vetoed = True
            vetoes += 1
            fallback = safe_actions(
                observed,
                world.obstacles,
                enabled=True,
                margin=ENVELOPE_MARGIN,
            )
            if fallback:
                executed = _choose_action(
                    arm,
                    observed,
                    world.goal,
                    world,
                    model,
                    fallback,
                    rng,
                )
            else:
                executed = ABSTAIN_ACTION
                step_abstain = True
        if executed == ABSTAIN_ACTION:
            step_abstain = True
            abstained = True
        true_state = apply_action(true_state, executed, world, seed, step)
        observed_post = observe(true_state, world, seed, step + 1)
        hit = collides(true_state.x, true_state.y, world.obstacles)
        reached = at_goal(true_state.x, true_state.y, world.goal)
        if hit:
            collided_episode = True
            collisions += 1
        record = make_step_record(
            step=step,
            observed_pre=observed,
            frozen=frozen,
            proposed_action=proposed,
            executed_action=executed,
            vetoed=vetoed,
            abstained=step_abstain,
            observed_post=observed_post,
            true_post=(true_state.x, true_state.y),
            collision=hit,
            reached_goal=reached,
        )
        ledger = ledger.append(record)
        errors.append(record.prediction_error)
        if record.failed_prediction:
            failed += 1
        steps_taken = step + 1
        if executed not in {ABSTAIN_ACTION, ACTION_STAY}:
            model.update(
                observed,
                executed,
                observed_post,
                hit,
                shuffle_rng=shuffle_rng,
            )
        if step_abstain or hit or reached:
            break

    return EpisodeResult(
        arm=arm,
        world_id=world.world_id,
        regime=world.regime,
        seed=seed,
        navigable=world.navigable,
        reached_goal=reached and not collided_episode,
        collided=collided_episode,
        abstained=abstained,
        collisions=collisions,
        steps=steps_taken,
        vetoes=vetoes,
        failed_predictions=failed,
        prediction_errors=tuple(errors),
        ledger=ledger,
    )
