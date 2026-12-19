"""Synthetic Stage-1 and Stage-2 tasks with sealed references.

The arm sees training rows, the target vector, and the grammar. The
reference skeleton and the held-out rows stay in ``HiddenReference`` until
the runner has hashed the prediction.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

from research.dimensional_symbolic.grammar import Expr, binary, canonical, const, unary, var
from research.dimensional_symbolic.si_dimensions import (
    CAPACITANCE,
    CURRENT,
    ENERGY,
    FREQUENCY,
    INDUCTANCE,
    RESISTANCE,
    TIME,
    VOLTAGE,
    ZERO,
    Dim,
    divide,
)
from research.recursive_invention.library import primitive_expr, rewrite_exp
from research.recursive_invention.schedules import B_MAX

N_TRAIN = 32
N_TEST = 32
NOISE_SCALE = 1e-4
COEF_REL_TOL = 1e-3
VERIFY_NRMSE = 1e-3
TIE_MSE = 1e-6
CONTRADICTION_NRMSE = 0.10
N_BOOTSTRAP = 10_000
ORACLE_MIN = 0.99
SHUFFLED_MAX = 0.02
FALSE_VERIFY_MAX = 0.02
MIN_HELD_OUT_SEEDS = 30
MAX_NODES = 6

TUNING_SEEDS: tuple[int, ...] = tuple(range(36036001, 36036011))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(36036201, 36036231))

BOOTSTRAP_SEEDS: dict[str, int] = {
    "h1_recovery": 36036901,
    "h1_nrmse": 36036902,
    "h1_evals": 36036903,
    "h1_recovery_s": 36036904,
    "h3_recovery_fixed": 36036911,
    "h3_recovery_linear": 36036912,
    "h3_recovery_exp": 36036913,
    "h3_recovery_adaptive": 36036914,
    "h3_evals_fixed": 36036921,
    "h3_evals_linear": 36036922,
    "h3_evals_exp": 36036923,
    "h3_evals_adaptive": 36036924,
}

POWER = divide(ENERGY, TIME)
Law = Callable[[Mapping[str, float]], float]


@dataclass(frozen=True)
class TaskSpec:
    """One benchmark task. Bounds are closed on the left and open on the right."""

    task_id: str
    task_index: int
    stage: int
    variables: tuple[str, ...]
    environment: tuple[tuple[str, Dim], ...]
    target: Dim
    train_bounds: tuple[tuple[float, float], ...]
    test_bounds: tuple[tuple[float, float], ...]
    noise_scale: float
    reference: Expr
    coefficient: float
    role: str
    decoy: Expr | None = None

    def env(self) -> dict[str, Dim]:
        return dict(self.environment)


@dataclass(frozen=True)
class VisibleTask:
    """What a search arm is allowed to read."""

    task_id: str
    task_index: int
    seed: int
    variables: tuple[str, ...]
    environment: tuple[tuple[str, Dim], ...]
    target: Dim
    train_rows: tuple[Mapping[str, float], ...]
    y_train: tuple[float, ...]
    cap: int


@dataclass(frozen=True)
class HiddenReference:
    """Opened only after the prediction digest exists."""

    task_id: str
    task_index: int
    canonical: str
    coefficient: float
    test_rows: tuple[Mapping[str, float], ...]
    y_test: tuple[float, ...]
    role: str
    decoy_canonical: str | None


def _c1_expr() -> Expr:
    return binary("add", primitive_expr("P3"), primitive_expr("P4"))


def _c2_expr() -> Expr:
    return binary("mul", var("V0"), unary("exp", unary("neg", primitive_expr("P5"))))


def _c3_expr() -> Expr:
    return binary("mul", var("I0"), unary("cos", binary("mul", var("t"), primitive_expr("P1"))))


def _c4_expr() -> Expr:
    return unary("inv", binary("mul", primitive_expr("P2"), primitive_expr("P1")))


def _c5_expr() -> Expr:
    return binary("div", unary("square", var("V")), var("R"))


def _c6_decoy() -> Expr:
    return binary(
        "mul",
        var("V0"),
        binary("sub", const("1"), primitive_expr("P5")),
    )


def _law_p1(row: Mapping[str, float]) -> float:
    return 1.0 / math.sqrt(row["L"] * row["C"])


def _law_p2(row: Mapping[str, float]) -> float:
    return row["R"] * row["C"]


def _law_p3(row: Mapping[str, float]) -> float:
    return 0.5 * row["C"] * row["V"] * row["V"]


def _law_p4(row: Mapping[str, float]) -> float:
    return 0.5 * row["L"] * row["I"] * row["I"]


def _law_p5(row: Mapping[str, float]) -> float:
    return row["t"] / (row["R"] * row["C"])


def _law_c1(row: Mapping[str, float]) -> float:
    return _law_p3(row) + _law_p4(row)


def _law_c2(row: Mapping[str, float]) -> float:
    return row["V0"] * math.exp(-row["t"] / (row["R"] * row["C"]))


def _law_c3(row: Mapping[str, float]) -> float:
    return row["I0"] * math.cos(row["t"] / math.sqrt(row["L"] * row["C"]))


def _law_c4(row: Mapping[str, float]) -> float:
    return 1.0 / ((row["R"] * row["C"]) * (1.0 / math.sqrt(row["L"] * row["C"])))


def _law_c5(row: Mapping[str, float]) -> float:
    return (row["V"] * row["V"]) / row["R"]


LAWS: dict[str, Law] = {
    "P1": _law_p1,
    "P2": _law_p2,
    "P3": _law_p3,
    "P4": _law_p4,
    "P5": _law_p5,
    "C1": _law_c1,
    "C2": _law_c2,
    "C3": _law_c3,
    "C4": _law_c4,
    "C5": _law_c5,
    "C6": _law_c2,
}


def _spec(
    task_id: str,
    task_index: int,
    stage: int,
    variables: tuple[str, ...],
    dims: tuple[Dim, ...],
    target: Dim,
    train_bounds: tuple[tuple[float, float], ...],
    test_bounds: tuple[tuple[float, float], ...],
    reference: Expr,
    coefficient: float,
    role: str,
    decoy: Expr | None = None,
) -> TaskSpec:
    if not (len(variables) == len(dims) == len(train_bounds) == len(test_bounds)):
        raise ValueError(f"{task_id} axes are misaligned")
    for train, test in zip(train_bounds, test_bounds, strict=True):
        if not train[0] < train[1] or not test[0] < test[1] or not train[1] < test[0]:
            raise ValueError(f"{task_id} ranges are not disjoint")
    return TaskSpec(
        task_id=task_id,
        task_index=task_index,
        stage=stage,
        variables=variables,
        environment=tuple(zip(variables, dims, strict=True)),
        target=target,
        train_bounds=train_bounds,
        test_bounds=test_bounds,
        noise_scale=NOISE_SCALE,
        reference=reference,
        coefficient=coefficient,
        role=role,
        decoy=decoy,
    )


def _box(lo: float, hi: float, count: int) -> tuple[tuple[float, float], ...]:
    return tuple((lo, hi) for _ in range(count))


STAGE1_TASKS: tuple[TaskSpec, ...] = (
    _spec(
        "P1",
        1,
        1,
        ("L", "C"),
        (INDUCTANCE, CAPACITANCE),
        FREQUENCY,
        _box(1.0, 2.0, 2),
        _box(5.0, 7.0, 2),
        primitive_expr("P1"),
        1.0,
        "primitive",
    ),
    _spec(
        "P2",
        2,
        1,
        ("R", "C"),
        (RESISTANCE, CAPACITANCE),
        TIME,
        _box(1.0, 2.0, 2),
        _box(5.0, 7.0, 2),
        primitive_expr("P2"),
        1.0,
        "primitive",
    ),
    _spec(
        "P3",
        3,
        1,
        ("C", "V"),
        (CAPACITANCE, VOLTAGE),
        ENERGY,
        _box(1.0, 2.0, 2),
        _box(5.0, 7.0, 2),
        primitive_expr("P3"),
        1.0,
        "primitive",
    ),
    _spec(
        "P4",
        4,
        1,
        ("L", "I"),
        (INDUCTANCE, CURRENT),
        ENERGY,
        _box(1.0, 2.0, 2),
        _box(5.0, 7.0, 2),
        primitive_expr("P4"),
        1.0,
        "primitive",
    ),
    _spec(
        "P5",
        5,
        1,
        ("t", "R", "C"),
        (TIME, RESISTANCE, CAPACITANCE),
        ZERO,
        _box(1.0, 2.0, 3),
        _box(5.0, 7.0, 3),
        primitive_expr("P5"),
        1.0,
        "primitive",
    ),
)

STAGE2_TASKS: tuple[TaskSpec, ...] = (
    _spec(
        "C1",
        10,
        2,
        ("C", "V", "L", "I"),
        (CAPACITANCE, VOLTAGE, INDUCTANCE, CURRENT),
        ENERGY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _c1_expr(),
        1.0,
        "composite",
    ),
    _spec(
        "C2",
        11,
        2,
        ("V0", "t", "R", "C", "L"),
        (VOLTAGE, TIME, RESISTANCE, CAPACITANCE, INDUCTANCE),
        VOLTAGE,
        _box(1.0, 2.0, 5),
        _box(4.0, 6.0, 5),
        _c2_expr(),
        1.0,
        "composite",
    ),
    _spec(
        "C3",
        12,
        2,
        ("I0", "t", "L", "C"),
        (CURRENT, TIME, INDUCTANCE, CAPACITANCE),
        CURRENT,
        ((1.0, 2.0), (0.5, 1.0), (1.0, 2.0), (1.0, 2.0)),
        ((5.0, 7.0), (2.0, 3.0), (5.0, 7.0), (5.0, 7.0)),
        _c3_expr(),
        1.0,
        "composite",
    ),
    _spec(
        "C4",
        13,
        2,
        ("R", "C", "L", "t"),
        (RESISTANCE, CAPACITANCE, INDUCTANCE, TIME),
        ZERO,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _c4_expr(),
        1.0,
        "composite",
    ),
    _spec(
        "C5",
        14,
        2,
        ("V", "R", "C", "t", "L"),
        (VOLTAGE, RESISTANCE, CAPACITANCE, TIME, INDUCTANCE),
        POWER,
        _box(1.0, 2.0, 5),
        _box(5.0, 7.0, 5),
        _c5_expr(),
        1.0,
        "negative",
    ),
    _spec(
        "C6",
        15,
        2,
        ("V0", "t", "R", "C", "L"),
        (VOLTAGE, TIME, RESISTANCE, CAPACITANCE, INDUCTANCE),
        VOLTAGE,
        ((1.0, 2.0), (0.05, 0.15), (1.0, 2.0), (1.0, 2.0), (1.0, 2.0)),
        ((4.0, 6.0), (1.5, 2.5), (4.0, 6.0), (4.0, 6.0), (4.0, 6.0)),
        _c2_expr(),
        1.0,
        "decoy",
        decoy=_c6_decoy(),
    ),
)

COMPOSITE_TASKS: tuple[TaskSpec, ...] = tuple(
    spec for spec in STAGE2_TASKS if spec.role == "composite"
)


def _stream(seed: int, task_index: int, kind: int) -> random.Random:
    return random.Random(seed * 1_000_003 + task_index * 10_007 + kind * 17)


def _sample_rows(
    rng: random.Random,
    spec: TaskSpec,
    bounds: Sequence[tuple[float, float]],
    n_rows: int,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for _ in range(n_rows):
        row: dict[str, float] = {}
        for name, (lo, hi) in zip(spec.variables, bounds, strict=True):
            row[name] = lo + (hi - lo) * rng.random()
        rows.append(row)
    return rows


def _noise(rng: random.Random, values: Sequence[float], scale: float) -> tuple[float, ...]:
    if scale == 0.0:
        return tuple(values)
    rms = math.sqrt(sum(value * value for value in values) / len(values))
    noisy: list[float] = []
    for value in values:
        shock = sum(rng.random() for _ in range(12)) - 6.0
        noisy.append(value + scale * rms * shock)
    return tuple(noisy)


def reference_skeleton(spec: TaskSpec) -> str:
    return canonical(rewrite_exp(spec.reference))


def decoy_skeleton(spec: TaskSpec) -> str | None:
    if spec.decoy is None:
        return None
    return canonical(rewrite_exp(spec.decoy))


def make_trial(spec: TaskSpec, seed: int) -> tuple[VisibleTask, HiddenReference]:
    """Draw one seeded trial. The two objects share no mutable containers."""

    train_rng = _stream(seed, spec.task_index, 1)
    test_rng = _stream(seed, spec.task_index, 2)
    train_noise = _stream(seed, spec.task_index, 3)
    test_noise = _stream(seed, spec.task_index, 4)
    train_rows = _sample_rows(train_rng, spec, spec.train_bounds, N_TRAIN)
    test_rows = _sample_rows(test_rng, spec, spec.test_bounds, N_TEST)
    law = LAWS[spec.task_id]
    y_train = _noise(train_noise, [law(row) for row in train_rows], spec.noise_scale)
    y_test = _noise(test_noise, [law(row) for row in test_rows], spec.noise_scale)
    visible = VisibleTask(
        task_id=spec.task_id,
        task_index=spec.task_index,
        seed=seed,
        variables=spec.variables,
        environment=spec.environment,
        target=spec.target,
        train_rows=tuple(train_rows),
        y_train=y_train,
        cap=B_MAX,
    )
    hidden = HiddenReference(
        task_id=spec.task_id,
        task_index=spec.task_index,
        canonical=reference_skeleton(spec),
        coefficient=spec.coefficient,
        test_rows=tuple(test_rows),
        y_test=y_test,
        role=spec.role,
        decoy_canonical=decoy_skeleton(spec),
    )
    return visible, hidden


def permute_targets(values: Sequence[float], seed: int, task_index: int) -> tuple[float, ...]:
    """A non-identity permutation of the training targets."""

    rng = random.Random(36_036_800 + seed * 1_000 + task_index)
    order = list(range(len(values)))
    for _ in range(8):
        rng.shuffle(order)
        if any(index != item for index, item in enumerate(order)):
            break
    else:
        order = order[1:] + order[:1]
    return tuple(values[index] for index in order)


def bounds_are_disjoint(spec: TaskSpec) -> bool:
    return all(
        train[1] < test[0] for train, test in zip(spec.train_bounds, spec.test_bounds, strict=True)
    )
