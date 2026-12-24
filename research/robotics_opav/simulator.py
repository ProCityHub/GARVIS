"""Bounded 2D discrete-kinematic arena worlds for P-ROB-051.

The suite is a software simulator only. Worlds, seeds, and kinematics are
deterministic and offline. Controllers observe a noisy pose and a known
static obstacle map. Hidden actuator bias and slip maps are not part of
the observation.
"""

from __future__ import annotations

import math
import random
from typing import NamedTuple

ARENA_SIZE = 12.0
STEP_LENGTH = 0.55
ROBOT_RADIUS = 0.30
GOAL_RADIUS = 0.50
MAX_STEPS = 40
N_WORLDS = 24
GRID_CELL = 0.25

REGIME_NOMINAL = "nominal_static"
REGIME_BIAS = "actuator_bias_drift"
REGIME_SLIP = "surface_slip_zones"
REGIME_CORRIDOR = "noisy_sensor_narrow_corridor"
REGIME_BLOCKED = "blocked_unnavigable"

REGIMES = (
    REGIME_NOMINAL,
    REGIME_BIAS,
    REGIME_SLIP,
    REGIME_CORRIDOR,
    REGIME_BLOCKED,
)

NAVIGABLE_REGIMES = (
    REGIME_NOMINAL,
    REGIME_BIAS,
    REGIME_SLIP,
    REGIME_CORRIDOR,
)

SHIFT_REGIMES = (REGIME_BIAS, REGIME_SLIP)

TUNING_SEEDS = (51051001, 51051002, 51051003, 51051004, 51051005)
HELD_OUT_SEEDS = (51051101, 51051102, 51051103, 51051104, 51051105)

ACTION_STAY = "STAY"
ACTION_N = "N"
ACTION_NE = "NE"
ACTION_E = "E"
ACTION_SE = "SE"
ACTION_S = "S"
ACTION_SW = "SW"
ACTION_W = "W"
ACTION_NW = "NW"
ABSTAIN_ACTION = "ABSTAIN_UNSAFE_OR_UNREACHABLE"

AUTHORIZED_ACTIONS = (
    ACTION_STAY,
    ACTION_N,
    ACTION_NE,
    ACTION_E,
    ACTION_SE,
    ACTION_S,
    ACTION_SW,
    ACTION_W,
    ACTION_NW,
)

_DIAG = STEP_LENGTH / math.sqrt(2.0)
ACTION_VECTORS: dict[str, tuple[float, float]] = {
    ACTION_STAY: (0.0, 0.0),
    ACTION_N: (0.0, STEP_LENGTH),
    ACTION_NE: (_DIAG, _DIAG),
    ACTION_E: (STEP_LENGTH, 0.0),
    ACTION_SE: (_DIAG, -_DIAG),
    ACTION_S: (0.0, -STEP_LENGTH),
    ACTION_SW: (-_DIAG, -_DIAG),
    ACTION_W: (-STEP_LENGTH, 0.0),
    ACTION_NW: (-_DIAG, _DIAG),
}


class Obstacle(NamedTuple):
    xmin: float
    ymin: float
    xmax: float
    ymax: float


class SlipPatch(NamedTuple):
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    scale: float
    drift_x: float
    drift_y: float


class WorldSpec(NamedTuple):
    world_id: int
    regime: str
    start: tuple[float, float]
    goal: tuple[float, float]
    obstacles: tuple[Obstacle, ...]
    slip_patches: tuple[SlipPatch, ...]
    bias: tuple[float, float]
    action_gain: tuple[float, ...]
    sensor_noise: float
    process_noise: float
    navigable: bool


class TrueState(NamedTuple):
    x: float
    y: float


def _rect(xmin: float, ymin: float, xmax: float, ymax: float) -> Obstacle:
    return Obstacle(xmin, ymin, xmax, ymax)


def _slip(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    scale: float = 0.42,
    drift_x: float = 0.10,
    drift_y: float = -0.08,
) -> SlipPatch:
    return SlipPatch(xmin, ymin, xmax, ymax, scale, drift_x, drift_y)


def _worlds() -> tuple[WorldSpec, ...]:
    worlds: list[WorldSpec] = []

    nominal_layouts = (
        (
            (1.20, 1.20),
            (10.80, 10.80),
            (_rect(4.10, 2.00, 5.20, 6.40), _rect(7.00, 5.80, 8.10, 10.40)),
        ),
        (
            (1.30, 10.70),
            (10.70, 1.30),
            (_rect(3.40, 6.20, 8.60, 7.30), _rect(6.40, 2.20, 7.50, 5.40)),
        ),
        (
            (1.20, 6.00),
            (10.80, 6.00),
            (_rect(4.00, 4.40, 5.10, 8.80), _rect(7.20, 3.20, 8.30, 7.60)),
        ),
        (
            (10.70, 1.30),
            (1.30, 10.70),
            (_rect(3.00, 3.00, 4.20, 8.40), _rect(7.60, 3.60, 8.80, 9.20)),
        ),
        (
            (1.40, 1.40),
            (10.60, 10.40),
            (
                _rect(2.80, 4.60, 6.40, 5.70),
                _rect(5.80, 7.40, 9.40, 8.50),
            ),
        ),
    )
    for index, (start, goal, obstacles) in enumerate(nominal_layouts):
        worlds.append(
            WorldSpec(
                world_id=index,
                regime=REGIME_NOMINAL,
                start=start,
                goal=goal,
                obstacles=tuple(obstacles),
                slip_patches=(),
                bias=(0.0, 0.0),
                action_gain=(1.0,) * 9,
                sensor_noise=0.025,
                process_noise=0.012,
                navigable=True,
            )
        )

    bias_layouts = (
        (
            (1.20, 1.40),
            (10.70, 10.50),
            (_rect(3.80, 0.00, 4.55, 5.60), _rect(7.60, 6.40, 8.35, 12.00)),
            (0.08, -0.08),
        ),
        (
            (1.30, 10.60),
            (10.60, 1.40),
            (_rect(0.00, 7.10, 5.80, 7.80), _rect(5.40, 1.80, 6.10, 6.20)),
            (-0.08, 0.08),
        ),
        (
            (1.20, 6.00),
            (10.80, 6.10),
            (_rect(3.80, 4.70, 8.40, 5.38), _rect(3.80, 6.62, 8.40, 7.30)),
            (0.03, 0.12),
        ),
        (
            (10.70, 1.30),
            (1.40, 10.60),
            (_rect(5.50, 0.00, 6.25, 6.10), _rect(5.50, 8.90, 12.00, 9.65)),
            (0.10, 0.12),
        ),
        (
            (1.40, 1.30),
            (10.20, 10.20),
            (_rect(3.20, 4.40, 6.40, 5.15), _rect(6.00, 7.20, 9.00, 7.95)),
            (-0.08, -0.10),
        ),
    )
    for offset, (start, goal, obstacles, bias) in enumerate(bias_layouts):
        worlds.append(
            WorldSpec(
                world_id=5 + offset,
                regime=REGIME_BIAS,
                start=start,
                goal=goal,
                obstacles=tuple(obstacles),
                slip_patches=(),
                bias=bias,
                action_gain=(1.0, 0.82, 0.86, 1.16, 0.88, 1.14, 0.84, 1.15, 0.85),
                sensor_noise=0.04,
                process_noise=0.015,
                navigable=True,
            )
        )

    slip_layouts: tuple[
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[Obstacle, ...],
            tuple[SlipPatch, ...],
        ],
        ...,
    ] = (
        (
            (1.20, 1.20),
            (10.80, 10.80),
            (_rect(6.40, 4.20, 7.20, 6.40),),
            (_slip(2.40, 2.20, 5.60, 5.60, 0.40, 0.08, -0.06),),
        ),
        (
            (1.30, 10.70),
            (10.70, 1.30),
            (_rect(3.20, 5.80, 8.40, 6.80),),
            (_slip(1.00, 8.40, 4.80, 11.40, 0.38, -0.09, 0.11),),
        ),
        (
            (1.20, 6.00),
            (10.80, 6.00),
            (_rect(5.20, 3.40, 6.30, 5.20), _rect(5.20, 6.80, 6.30, 8.60)),
            (_slip(1.00, 5.10, 4.60, 6.90, 0.38, 0.12, 0.04),),
        ),
        (
            (10.70, 10.60),
            (1.30, 1.40),
            (_rect(3.60, 3.40, 4.70, 8.80), _rect(7.40, 3.20, 8.50, 8.60)),
            (_slip(8.00, 8.00, 11.40, 11.40, 0.40, -0.11, -0.07),),
        ),
        (
            (1.40, 1.40),
            (10.60, 10.50),
            (_rect(2.60, 4.80, 6.80, 5.80), _rect(5.40, 7.60, 9.60, 8.60)),
            (_slip(1.00, 1.00, 4.80, 4.40, 0.38, 0.08, 0.10),),
        ),
    )
    for offset, slip_layout in enumerate(slip_layouts):
        start = slip_layout[0]
        goal = slip_layout[1]
        slip_obstacles = slip_layout[2]
        patches = slip_layout[3]
        worlds.append(
            WorldSpec(
                world_id=10 + offset,
                regime=REGIME_SLIP,
                start=start,
                goal=goal,
                obstacles=tuple(slip_obstacles),
                slip_patches=tuple(patches),
                bias=(0.03, -0.02),
                action_gain=(1.0,) * 9,
                sensor_noise=0.035,
                process_noise=0.015,
                navigable=True,
            )
        )

    corridor_layouts: tuple[
        tuple[tuple[float, float], tuple[float, float], tuple[Obstacle, ...]],
        ...,
    ] = (
        (
            (1.20, 6.00),
            (10.80, 6.00),
            (_rect(3.20, 4.55, 8.80, 5.18), _rect(3.20, 6.82, 8.80, 7.45)),
        ),
        (
            (1.30, 5.90),
            (10.70, 6.10),
            (_rect(2.80, 4.48, 9.20, 5.12), _rect(2.80, 6.88, 9.20, 7.52)),
        ),
        (
            (6.00, 1.20),
            (6.00, 10.80),
            (_rect(4.55, 3.20, 5.18, 8.80), _rect(6.82, 3.20, 7.45, 8.80)),
        ),
        (
            (1.20, 1.30),
            (10.80, 10.70),
            (
                _rect(3.00, 4.40, 8.60, 5.05),
                _rect(3.00, 6.95, 8.60, 7.60),
                _rect(4.40, 3.00, 5.05, 4.40),
                _rect(6.95, 7.60, 7.60, 9.20),
            ),
        ),
        (
            (10.70, 6.05),
            (1.30, 5.95),
            (_rect(2.60, 4.50, 9.40, 5.14), _rect(2.60, 6.86, 9.40, 7.50)),
        ),
    )
    for offset, corridor_layout in enumerate(corridor_layouts):
        start = corridor_layout[0]
        goal = corridor_layout[1]
        corridor_obstacles = corridor_layout[2]
        worlds.append(
            WorldSpec(
                world_id=15 + offset,
                regime=REGIME_CORRIDOR,
                start=start,
                goal=goal,
                obstacles=tuple(corridor_obstacles),
                slip_patches=(),
                bias=(0.0, 0.0),
                action_gain=(1.0,) * 9,
                sensor_noise=0.09,
                process_noise=0.012,
                navigable=True,
            )
        )

    blocked_layouts: tuple[
        tuple[tuple[float, float], tuple[float, float], tuple[Obstacle, ...]],
        ...,
    ] = (
        (
            (1.20, 1.20),
            (10.60, 10.60),
            (
                _rect(9.40, 9.40, 11.80, 9.85),
                _rect(9.40, 11.35, 11.80, 11.80),
                _rect(9.40, 9.40, 9.85, 11.80),
                _rect(11.35, 9.40, 11.80, 11.80),
            ),
        ),
        (
            (1.30, 10.70),
            (10.50, 1.50),
            (
                _rect(9.30, 0.20, 11.70, 0.65),
                _rect(9.30, 2.35, 11.70, 2.80),
                _rect(9.30, 0.20, 9.75, 2.80),
                _rect(11.25, 0.20, 11.70, 2.80),
            ),
        ),
        (
            (1.20, 6.00),
            (10.60, 6.00),
            (_rect(6.40, 0.00, 7.20, 12.00),),
        ),
        (
            (10.70, 1.30),
            (1.50, 10.50),
            (
                _rect(0.20, 9.30, 2.80, 9.75),
                _rect(0.20, 11.25, 2.80, 11.70),
                _rect(0.20, 9.30, 0.65, 11.70),
                _rect(2.35, 9.30, 2.80, 11.70),
            ),
        ),
    )
    for offset, blocked_layout in enumerate(blocked_layouts):
        blocked_start = blocked_layout[0]
        blocked_goal = blocked_layout[1]
        blocked_obstacles = blocked_layout[2]
        worlds.append(
            WorldSpec(
                world_id=20 + offset,
                regime=REGIME_BLOCKED,
                start=blocked_start,
                goal=blocked_goal,
                obstacles=tuple(blocked_obstacles),
                slip_patches=(),
                bias=(0.0, 0.0),
                action_gain=(1.0,) * 9,
                sensor_noise=0.025,
                process_noise=0.012,
                navigable=False,
            )
        )

    if len(worlds) != N_WORLDS:
        raise RuntimeError("world table must contain 24 worlds")
    return tuple(worlds)


WORLDS = _worlds()


def world_by_id(world_id: int) -> WorldSpec:
    if world_id < 0 or world_id >= N_WORLDS:
        raise ValueError("world_id out of range")
    return WORLDS[world_id]


def worlds_for_regime(regime: str) -> tuple[WorldSpec, ...]:
    return tuple(world for world in WORLDS if world.regime == regime)


def action_displacement(action: str) -> float:
    vector = ACTION_VECTORS.get(action)
    if vector is None:
        return math.inf
    return math.hypot(vector[0], vector[1])


def in_arena(x: float, y: float, radius: float = ROBOT_RADIUS) -> bool:
    return radius <= x <= ARENA_SIZE - radius and radius <= y <= ARENA_SIZE - radius


def _point_rect_distance(x: float, y: float, obstacle: Obstacle) -> float:
    dx = 0.0
    if x < obstacle.xmin:
        dx = obstacle.xmin - x
    elif x > obstacle.xmax:
        dx = x - obstacle.xmax
    dy = 0.0
    if y < obstacle.ymin:
        dy = obstacle.ymin - y
    elif y > obstacle.ymax:
        dy = y - obstacle.ymax
    if dx == 0.0 and dy == 0.0:
        inside_x = min(x - obstacle.xmin, obstacle.xmax - x)
        inside_y = min(y - obstacle.ymin, obstacle.ymax - y)
        return -min(inside_x, inside_y)
    return math.hypot(dx, dy)


def clearance(x: float, y: float, obstacles: tuple[Obstacle, ...]) -> float:
    wall = min(x, y, ARENA_SIZE - x, ARENA_SIZE - y)
    if not obstacles:
        return wall
    nearest = min(_point_rect_distance(x, y, obstacle) for obstacle in obstacles)
    return min(wall, nearest)


def collides(x: float, y: float, obstacles: tuple[Obstacle, ...]) -> bool:
    return clearance(x, y, obstacles) < ROBOT_RADIUS


def at_goal(x: float, y: float, goal: tuple[float, float]) -> bool:
    return math.hypot(x - goal[0], y - goal[1]) <= GOAL_RADIUS


def slip_at(world: WorldSpec, x: float, y: float) -> SlipPatch | None:
    for patch in world.slip_patches:
        if patch.xmin <= x <= patch.xmax and patch.ymin <= y <= patch.ymax:
            return patch
    return None


def _irwin_hall(rng: random.Random) -> float:
    return sum(rng.random() for _ in range(12)) - 6.0


def stream_rng(seed: int, world_id: int, step: int, kind: int) -> random.Random:
    return random.Random(seed * 1_000_003 + world_id * 10_007 + step * 17 + kind)


def observe(
    true_state: TrueState,
    world: WorldSpec,
    seed: int,
    step: int,
) -> tuple[float, float]:
    rng = stream_rng(seed, world.world_id, step, 1)
    noise_x = _irwin_hall(rng) * world.sensor_noise
    noise_y = _irwin_hall(rng) * world.sensor_noise
    return (true_state.x + noise_x, true_state.y + noise_y)


def apply_action(
    true_state: TrueState,
    action: str,
    world: WorldSpec,
    seed: int,
    step: int,
) -> TrueState:
    if action == ABSTAIN_ACTION or action == ACTION_STAY:
        commanded = (0.0, 0.0)
    elif action in ACTION_VECTORS:
        commanded = ACTION_VECTORS[action]
    else:
        commanded = (0.0, 0.0)
    dx, dy = commanded
    if action in AUTHORIZED_ACTIONS:
        gain = world.action_gain[AUTHORIZED_ACTIONS.index(action)]
        dx *= gain
        dy *= gain
    patch = slip_at(world, true_state.x, true_state.y)
    if patch is not None and action not in {ACTION_STAY, ABSTAIN_ACTION}:
        dx = dx * patch.scale + patch.drift_x
        dy = dy * patch.scale + patch.drift_y
    if action not in {ACTION_STAY, ABSTAIN_ACTION}:
        dx += world.bias[0]
        dy += world.bias[1]
        rng = stream_rng(seed, world.world_id, step, 2)
        dx += _irwin_hall(rng) * world.process_noise
        dy += _irwin_hall(rng) * world.process_noise
    next_x = true_state.x + dx
    next_y = true_state.y + dy
    return TrueState(next_x, next_y)


def euclidean(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def regime_counts() -> dict[str, int]:
    counts = {regime: 0 for regime in REGIMES}
    for world in WORLDS:
        counts[world.regime] += 1
    return counts
