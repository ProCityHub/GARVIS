"""Synthetic tasks, sealed references, and disjoint input ranges.

The arm sees training rows, the target vector, and the grammar. The
reference skeleton and the held-out rows stay in ``HiddenReference`` until
the runner has hashed the prediction.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from research.dimensional_symbolic.grammar import (
    Expr,
    admissibility_mask,
    binary,
    canonical,
    index_of,
    unary,
    var,
)
from research.dimensional_symbolic.si_dimensions import (
    CAPACITANCE,
    ENERGY,
    FREQUENCY,
    INDUCTANCE,
    LENGTH,
    RESISTANCE,
    TIME,
    VOLTAGE,
    Dim,
)

N_TRAIN = 32
N_TEST = 32
NOISE_SCALE = 1e-4
COEF_REL_TOL = 1e-3
TIE_MSE = 1e-6
NRMSE_GAP = 0.10
N_BOOTSTRAP = 10_000
ORACLE_MIN = 1.0
SHUFFLED_MAX = 0.02
MIN_HELD_OUT_SEEDS = 30

TUNING_SEEDS: tuple[int, ...] = tuple(range(37037001, 37037011))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(37037201, 37037231))

BOOTSTRAP_SEEDS: dict[str, int] = {
    "h1_recovery": 37037901,
    "h1_nrmse": 37037902,
    "h2_recovery_r": 37037903,
    "h2_recovery_s": 37037904,
    "h2_evals_r": 37037905,
    "h2_evals_s": 37037906,
}

K_RESONANCE = 1.0 / (2.0 * math.pi)
K_ENERGY = 0.5
K_UNITY = 1.0

Law = Callable[[Mapping[str, float]], float]


@dataclass(frozen=True)
class TaskSpec:
    """One benchmark task. Bounds are closed on the left and open on the right."""

    task_id: str
    task_index: int
    variables: tuple[str, ...]
    environment: tuple[tuple[str, Dim], ...]
    target: Dim
    train_bounds: tuple[tuple[float, float], ...]
    test_bounds: tuple[tuple[float, float], ...]
    noise_scale: float
    reference: Expr
    coefficient: float
    role: str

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
    admissible: tuple[bool, ...]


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


def _resonance_expr() -> Expr:
    return unary("inv", unary("sqrt", binary("mul", var("L"), var("C"))))


def _energy_expr() -> Expr:
    return binary("mul", var("C"), unary("square", var("V")))


def _rc_expr() -> Expr:
    return binary(
        "mul",
        var("V0"),
        unary(
            "exp",
            unary("neg", binary("div", var("t"), binary("mul", var("R"), var("C")))),
        ),
    )


def _harmonic_expr() -> Expr:
    return binary("mul", var("A"), unary("sin", binary("mul", var("omega"), var("t"))))


def _tanh_expr() -> Expr:
    return binary(
        "mul",
        var("V0"),
        unary("tanh", binary("div", var("t"), binary("mul", var("R"), var("C")))),
    )


def _law_resonance(row: Mapping[str, float]) -> float:
    return K_RESONANCE / math.sqrt(row["L"] * row["C"])


def _law_energy(row: Mapping[str, float]) -> float:
    return K_ENERGY * row["C"] * row["V"] * row["V"]


def _law_rc(row: Mapping[str, float]) -> float:
    return row["V0"] * math.exp(-row["t"] / (row["R"] * row["C"]))


def _law_harmonic(row: Mapping[str, float]) -> float:
    return row["A"] * math.sin(row["omega"] * row["t"])


def _law_tanh(row: Mapping[str, float]) -> float:
    return row["V0"] * math.tanh(row["t"] / (row["R"] * row["C"]))


def _law_underdetermined(row: Mapping[str, float]) -> float:
    return row["y"]


LAWS: dict[str, Law] = {
    "resonance": _law_resonance,
    "capacitive_energy": _law_energy,
    "rc_decay": _law_rc,
    "harmonic": _law_harmonic,
    "negative_tanh": _law_tanh,
    "underdetermined": _law_underdetermined,
}


def _spec(
    task_id: str,
    task_index: int,
    variables: tuple[str, ...],
    dims: tuple[Dim, ...],
    target: Dim,
    train_bounds: tuple[tuple[float, float], ...],
    test_bounds: tuple[tuple[float, float], ...],
    noise_scale: float,
    reference: Expr,
    coefficient: float,
    role: str,
) -> TaskSpec:
    if not (len(variables) == len(dims) == len(train_bounds) == len(test_bounds)):
        raise ValueError(f"{task_id} axes are misaligned")
    for train, test in zip(train_bounds, test_bounds, strict=True):
        if not train[0] < train[1] or not test[0] < test[1] or not train[1] < test[0]:
            raise ValueError(f"{task_id} ranges are not disjoint")
    return TaskSpec(
        task_id=task_id,
        task_index=task_index,
        variables=variables,
        environment=tuple(zip(variables, dims, strict=True)),
        target=target,
        train_bounds=train_bounds,
        test_bounds=test_bounds,
        noise_scale=noise_scale,
        reference=reference,
        coefficient=coefficient,
        role=role,
    )


def _box(lo: float, hi: float, count: int) -> tuple[tuple[float, float], ...]:
    return tuple((lo, hi) for _ in range(count))


TASKS: tuple[TaskSpec, ...] = (
    _spec(
        "resonance",
        0,
        ("L", "C", "R", "t"),
        (INDUCTANCE, CAPACITANCE, RESISTANCE, TIME),
        FREQUENCY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        NOISE_SCALE,
        _resonance_expr(),
        K_RESONANCE,
        "physical",
    ),
    _spec(
        "capacitive_energy",
        1,
        ("C", "V", "R", "t"),
        (CAPACITANCE, VOLTAGE, RESISTANCE, TIME),
        ENERGY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        NOISE_SCALE,
        _energy_expr(),
        K_ENERGY,
        "physical",
    ),
    _spec(
        "rc_decay",
        2,
        ("V0", "t", "R", "C"),
        (VOLTAGE, TIME, RESISTANCE, CAPACITANCE),
        VOLTAGE,
        _box(1.0, 2.0, 4),
        _box(4.0, 6.0, 4),
        NOISE_SCALE,
        _rc_expr(),
        K_UNITY,
        "physical",
    ),
    _spec(
        "harmonic",
        3,
        ("A", "omega", "t", "R"),
        (LENGTH, FREQUENCY, TIME, RESISTANCE),
        LENGTH,
        ((1.0, 2.0), (1.0, 2.0), (0.5, 1.0), (1.0, 2.0)),
        ((5.0, 7.0), (3.0, 4.0), (2.0, 3.0), (5.0, 7.0)),
        NOISE_SCALE,
        _harmonic_expr(),
        K_UNITY,
        "physical",
    ),
    _spec(
        "negative_tanh",
        4,
        ("V0", "t", "R", "C"),
        (VOLTAGE, TIME, RESISTANCE, CAPACITANCE),
        VOLTAGE,
        _box(1.0, 2.0, 4),
        _box(4.0, 6.0, 4),
        NOISE_SCALE,
        _tanh_expr(),
        K_UNITY,
        "negative_a",
    ),
    _spec(
        "underdetermined",
        5,
        ("x", "y", "u"),
        (LENGTH, LENGTH, TIME),
        LENGTH,
        ((1.0, 2.0), (2.0, 4.0), (1.0, 2.0)),
        ((8.0, 10.0), (8.0, 10.0), (8.0, 10.0)),
        0.0,
        var("y"),
        K_UNITY,
        "negative_b",
    ),
)

PHYSICAL_TASKS: tuple[TaskSpec, ...] = tuple(spec for spec in TASKS if spec.role == "physical")


def _stream(seed: int, task_index: int, kind: int) -> random.Random:
    return random.Random(seed * 1_000_003 + task_index * 10_007 + kind * 17)


def _sample_rows(
    rng: random.Random,
    spec: TaskSpec,
    bounds: Sequence[tuple[float, float]],
    n_rows: int,
    *,
    collinear: bool,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for _ in range(n_rows):
        row: dict[str, float] = {}
        for name, (lo, hi) in zip(spec.variables, bounds, strict=True):
            if collinear and name == "y":
                continue
            row[name] = lo + (hi - lo) * rng.random()
        if collinear:
            row["y"] = 2.0 * row["x"]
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


@lru_cache(maxsize=8)
def mask_for(task_index: int) -> tuple[bool, ...]:
    spec = TASKS[task_index]
    return admissibility_mask(spec.variables, spec.env(), spec.target)


def cap_for(task_index: int) -> int:
    return sum(mask_for(task_index))


def reference_skeleton(spec: TaskSpec) -> str:
    return canonical(spec.reference)


def reference_index(spec: TaskSpec) -> int | None:
    return index_of(spec.variables, reference_skeleton(spec))


def make_trial(spec: TaskSpec, seed: int) -> tuple[VisibleTask, HiddenReference]:
    """Draw one seeded trial. The two objects share no mutable containers."""

    train_rng = _stream(seed, spec.task_index, 1)
    test_rng = _stream(seed, spec.task_index, 2)
    train_noise = _stream(seed, spec.task_index, 3)
    test_noise = _stream(seed, spec.task_index, 4)
    collinear = spec.task_id == "underdetermined"
    train_rows = _sample_rows(
        train_rng,
        spec,
        spec.train_bounds,
        N_TRAIN,
        collinear=collinear,
    )
    test_rows = _sample_rows(
        test_rng,
        spec,
        spec.test_bounds,
        N_TEST,
        collinear=False,
    )
    law = LAWS[spec.task_id]
    y_train = _noise(train_noise, [law(row) for row in train_rows], spec.noise_scale)
    y_test = _noise(test_noise, [law(row) for row in test_rows], spec.noise_scale)
    mask = mask_for(spec.task_index)
    visible = VisibleTask(
        task_id=spec.task_id,
        task_index=spec.task_index,
        seed=seed,
        variables=spec.variables,
        environment=spec.environment,
        target=spec.target,
        train_rows=tuple(train_rows),
        y_train=y_train,
        cap=sum(mask),
        admissible=mask,
    )
    hidden = HiddenReference(
        task_id=spec.task_id,
        task_index=spec.task_index,
        canonical=reference_skeleton(spec),
        coefficient=spec.coefficient,
        test_rows=tuple(test_rows),
        y_test=y_test,
        role=spec.role,
    )
    return visible, hidden


def permute_targets(values: Sequence[float], seed: int, task_index: int) -> tuple[float, ...]:
    """A non-identity permutation of the training targets."""

    rng = random.Random(37_037_800 + seed * 1_000 + task_index)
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
