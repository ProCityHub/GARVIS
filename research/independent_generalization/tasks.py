"""Development tasks, locked families, and a sealed held-out reference.

The arm sees training rows, validation rows, the target vector, and the
grammar. Test rows and test targets stay inside ``HiddenReference`` until
the runner has hashed the prediction. Development families are the RLC
electrical set. Locked families are non-RLC and are never used to choose
``tau_abstain`` or to seed the recursive library.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

from research.dimensional_symbolic.grammar import (
    Expr,
    binary,
    canonical,
    index_of,
    unary,
    var,
)
from research.dimensional_symbolic.si_dimensions import (
    CAPACITANCE,
    CURRENT,
    ENERGY,
    FREQUENCY,
    INDUCTANCE,
    LENGTH,
    MASS,
    RESISTANCE,
    TIME,
    VOLTAGE,
    Dim,
    vector,
)

N_TRAIN = 32
N_VAL = 16
N_TEST = 32
NOISE_SCALE = 1e-4
SELECTIVE_NRMSE = 1e-2
B_EQUAL = 320
N_BOOTSTRAP = 10_000
SHUFFLED_FALSE_MAX = 0.02
H2_ABSTAIN_MIN = 0.90
MIN_HELD_OUT_SEEDS = 30

DEV_SEEDS: tuple[int, ...] = tuple(range(47047001, 47047011))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(47047201, 47047231))

BOOTSTRAP_SEEDS: dict[str, int] = {
    "h1_knn_cluster": 47047901,
    "h1_knn_naive": 47047902,
    "h1_ridge_cluster": 47047903,
    "h1_ridge_naive": 47047904,
    "h3_acc_cluster": 47047905,
    "h3_acc_naive": 47047906,
    "h3_waste_cluster": 47047907,
    "h3_waste_naive": 47047908,
}

TAU_GRID: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10)

ACCEL = vector(length=1, time=-2)
VELOCITY = vector(length=1, time=-1)
FORCE = vector(length=1, mass=1, time=-2)
STIFFNESS = vector(mass=1, time=-2)
DENSITY = vector(length=-3, mass=1)
PRESSURE = vector(length=-1, mass=1, time=-2)
VISCOSITY = vector(length=-1, mass=1, time=-1)
LIN_DENS = vector(length=-1, mass=1)
INERTIA = vector(length=2, mass=1)
GM = vector(length=3, time=-2)
THERM_COND = vector(length=1, mass=1, time=-3, temperature=-1)
TEMPERATURE = vector(temperature=1)
HEAT_FLUX = vector(mass=1, time=-3)
Z_ACOUSTIC = vector(length=-2, mass=1, time=-1)

Law = Callable[[Mapping[str, float]], float]


@dataclass(frozen=True)
class TaskSpec:
    """One family. Bounds are closed on the left and open on the right."""

    task_id: str
    task_index: int
    domain: str
    variables: tuple[str, ...]
    environment: tuple[tuple[str, Dim], ...]
    target: Dim
    train_bounds: tuple[tuple[float, float], ...]
    test_bounds: tuple[tuple[float, float], ...]
    noise_scale: float
    reference: Expr | None
    coefficient: float
    role: str
    monomial: bool
    law_name: str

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
    val_rows: tuple[Mapping[str, float], ...]
    y_val: tuple[float, ...]
    cap: int
    role: str


class HiddenReference:
    """Held-out rows. Unreadable until a 64-character prediction digest exists."""

    def __init__(
        self,
        *,
        task_id: str,
        task_index: int,
        canonical_name: str,
        coefficient: float,
        test_rows: tuple[Mapping[str, float], ...],
        y_test: tuple[float, ...],
        role: str,
        monomial: bool,
    ) -> None:
        self.task_id = task_id
        self.task_index = task_index
        self._canonical = canonical_name
        self._coefficient = coefficient
        self._test_rows = test_rows
        self._y_test = y_test
        self.role = role
        self.monomial = monomial
        self._sealed = True
        self._digest = ""

    @property
    def sealed(self) -> bool:
        return self._sealed

    def unlock(self, digest: str) -> None:
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError("HiddenReference unlock requires a 64-character digest")
        if any(char not in "0123456789abcdef" for char in digest):
            raise RuntimeError("HiddenReference unlock requires a hex digest")
        self._digest = digest
        self._sealed = False

    def _require(self) -> None:
        if self._sealed:
            raise RuntimeError("HiddenReference is sealed until the prediction is hashed")

    @property
    def canonical(self) -> str:
        self._require()
        return self._canonical

    @property
    def coefficient(self) -> float:
        self._require()
        return self._coefficient

    @property
    def test_rows(self) -> tuple[Mapping[str, float], ...]:
        self._require()
        return self._test_rows

    @property
    def y_test(self) -> tuple[float, ...]:
        self._require()
        return self._y_test

    @property
    def digest(self) -> str:
        return self._digest


def _box(lo: float, hi: float, count: int) -> tuple[tuple[float, float], ...]:
    return tuple((lo, hi) for _ in range(count))


def _spec(
    task_id: str,
    task_index: int,
    domain: str,
    variables: tuple[str, ...],
    dims: tuple[Dim, ...],
    target: Dim,
    train_bounds: tuple[tuple[float, float], ...],
    test_bounds: tuple[tuple[float, float], ...],
    reference: Expr | None,
    coefficient: float,
    role: str,
    monomial: bool,
    law_name: str,
) -> TaskSpec:
    if not (len(variables) == len(dims) == len(train_bounds) == len(test_bounds)):
        raise ValueError(f"{task_id} axes are misaligned")
    for train, test in zip(train_bounds, test_bounds, strict=True):
        if not train[0] < train[1] or not test[0] < test[1] or not train[1] < test[0]:
            raise ValueError(f"{task_id} ranges are not disjoint")
    return TaskSpec(
        task_id=task_id,
        task_index=task_index,
        domain=domain,
        variables=variables,
        environment=tuple(zip(variables, dims, strict=True)),
        target=target,
        train_bounds=train_bounds,
        test_bounds=test_bounds,
        noise_scale=NOISE_SCALE,
        reference=reference,
        coefficient=coefficient,
        role=role,
        monomial=monomial,
        law_name=law_name,
    )


def _resonance() -> Expr:
    return unary("inv", unary("sqrt", binary("mul", var("L"), var("C"))))


def _cap_energy() -> Expr:
    return binary("mul", var("C"), unary("square", var("V")))


def _rc_time() -> Expr:
    return binary("mul", var("R"), var("C"))


def _ind_energy() -> Expr:
    return binary("mul", var("L"), unary("square", var("I")))


def _ohm() -> Expr:
    return binary("mul", var("I"), var("R"))


def _rc_decay() -> Expr:
    return binary(
        "mul",
        var("V0"),
        unary("exp", unary("neg", binary("div", var("t"), binary("mul", var("R"), var("C"))))),
    )


DEV_TASKS: tuple[TaskSpec, ...] = (
    _spec(
        "rlc_resonance",
        0,
        "electrical_rlc",
        ("L", "C", "R", "t"),
        (INDUCTANCE, CAPACITANCE, RESISTANCE, TIME),
        FREQUENCY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _resonance(),
        1.0 / (2.0 * math.pi),
        "development",
        True,
        "1/sqrt(L*C)",
    ),
    _spec(
        "rlc_capacitive_energy",
        1,
        "electrical_rlc",
        ("C", "V", "R", "t"),
        (CAPACITANCE, VOLTAGE, RESISTANCE, TIME),
        ENERGY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _cap_energy(),
        0.5,
        "development",
        True,
        "C*V^2",
    ),
    _spec(
        "rlc_rc_time",
        2,
        "electrical_rlc",
        ("R", "C", "L", "t"),
        (RESISTANCE, CAPACITANCE, INDUCTANCE, TIME),
        TIME,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _rc_time(),
        1.0,
        "development",
        True,
        "R*C",
    ),
    _spec(
        "rlc_inductive_energy",
        3,
        "electrical_rlc",
        ("L", "I", "R", "t"),
        (INDUCTANCE, CURRENT, RESISTANCE, TIME),
        ENERGY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _ind_energy(),
        0.5,
        "development",
        True,
        "L*I^2",
    ),
    _spec(
        "rlc_ohm",
        4,
        "electrical_rlc",
        ("I", "R", "L", "C"),
        (CURRENT, RESISTANCE, INDUCTANCE, CAPACITANCE),
        VOLTAGE,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        _ohm(),
        1.0,
        "development",
        True,
        "I*R",
    ),
    _spec(
        "rlc_rc_decay",
        5,
        "electrical_rlc",
        ("V0", "t", "R", "C"),
        (VOLTAGE, TIME, RESISTANCE, CAPACITANCE),
        VOLTAGE,
        _box(1.0, 2.0, 4),
        _box(4.0, 6.0, 4),
        _rc_decay(),
        1.0,
        "development",
        False,
        "V0*exp(-t/(R*C))",
    ),
)

LOCKED_REPRESENTABLE: tuple[TaskSpec, ...] = (
    _spec(
        "pendulum_period",
        10,
        "mechanics",
        ("L", "g", "m", "t"),
        (LENGTH, ACCEL, MASS, TIME),
        TIME,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        unary("sqrt", binary("div", var("L"), var("g"))),
        2.0 * math.pi,
        "representable",
        True,
        "2*pi*sqrt(L/g)",
    ),
    _spec(
        "spring_frequency",
        11,
        "mechanics",
        ("k", "m", "x", "t"),
        (STIFFNESS, MASS, LENGTH, TIME),
        FREQUENCY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        unary("sqrt", binary("div", var("k"), var("m"))),
        1.0 / (2.0 * math.pi),
        "representable",
        True,
        "sqrt(k/m)/(2*pi)",
    ),
    _spec(
        "galileo_velocity",
        12,
        "mechanics",
        ("v0", "g", "t", "m"),
        (VELOCITY, ACCEL, TIME, MASS),
        VELOCITY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("add", var("v0"), binary("mul", var("g"), var("t"))),
        1.0,
        "representable",
        False,
        "v0+g*t",
    ),
    _spec(
        "dynamic_pressure",
        13,
        "fluid",
        ("rho", "v", "L", "mu"),
        (DENSITY, VELOCITY, LENGTH, VISCOSITY),
        PRESSURE,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("mul", var("rho"), unary("square", var("v"))),
        0.5,
        "representable",
        True,
        "0.5*rho*v^2",
    ),
    _spec(
        "bernoulli_speed",
        14,
        "fluid",
        ("dP", "rho", "L", "mu"),
        (PRESSURE, DENSITY, LENGTH, VISCOSITY),
        VELOCITY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        unary("sqrt", binary("div", var("dP"), var("rho"))),
        math.sqrt(2.0),
        "representable",
        True,
        "sqrt(2*dP/rho)",
    ),
    _spec(
        "pressure_sum",
        15,
        "fluid",
        ("P1", "P2", "L", "v"),
        (PRESSURE, PRESSURE, LENGTH, VELOCITY),
        PRESSURE,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("add", var("P1"), var("P2")),
        1.0,
        "representable",
        False,
        "P1+P2",
    ),
    _spec(
        "wave_speed",
        16,
        "thermal_wave",
        ("Tens", "mu", "L", "t"),
        (FORCE, LIN_DENS, LENGTH, TIME),
        VELOCITY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        unary("sqrt", binary("div", var("Tens"), var("mu"))),
        1.0,
        "representable",
        True,
        "sqrt(Tens/mu)",
    ),
    _spec(
        "acoustic_impedance",
        17,
        "thermal_wave",
        ("rho", "c", "L", "f"),
        (DENSITY, VELOCITY, LENGTH, FREQUENCY),
        Z_ACOUSTIC,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("mul", var("rho"), var("c")),
        1.0,
        "representable",
        True,
        "rho*c",
    ),
    _spec(
        "beat_frequency",
        18,
        "thermal_wave",
        ("f1", "f2", "L", "c"),
        (FREQUENCY, FREQUENCY, LENGTH, VELOCITY),
        FREQUENCY,
        ((2.0, 3.0), (1.0, 1.5), (1.0, 2.0), (1.0, 2.0)),
        ((6.0, 7.0), (4.0, 4.5), (5.0, 7.0), (5.0, 7.0)),
        binary("sub", var("f1"), var("f2")),
        1.0,
        "representable",
        False,
        "f1-f2",
    ),
    _spec(
        "centripetal_accel",
        19,
        "orbital",
        ("v", "r", "m", "t"),
        (VELOCITY, LENGTH, MASS, TIME),
        ACCEL,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("div", unary("square", var("v")), var("r")),
        1.0,
        "representable",
        True,
        "v^2/r",
    ),
    _spec(
        "rotational_ke",
        20,
        "orbital",
        ("I", "omega", "m", "r"),
        (INERTIA, FREQUENCY, MASS, LENGTH),
        ENERGY,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("mul", var("I"), unary("square", var("omega"))),
        0.5,
        "representable",
        True,
        "0.5*I*omega^2",
    ),
    _spec(
        "kepler_period",
        21,
        "orbital",
        ("a", "mu", "m", "t"),
        (LENGTH, GM, MASS, TIME),
        TIME,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        binary("mul", var("a"), unary("sqrt", binary("div", var("a"), var("mu")))),
        2.0 * math.pi,
        "representable",
        True,
        "2*pi*a*sqrt(a/mu)",
    ),
)

LOCKED_UNREPRESENTABLE: tuple[TaskSpec, ...] = (
    _spec(
        "tanh_drag",
        30,
        "mechanics",
        ("F0", "v", "vref", "m"),
        (FORCE, VELOCITY, VELOCITY, MASS),
        FORCE,
        ((1.0, 4.0), (0.2, 4.0), (0.8, 1.0), (1.0, 2.0)),
        ((5.0, 8.0), (5.0, 8.0), (1.2, 1.4), (5.0, 7.0)),
        None,
        1.0,
        "unrepresentable",
        False,
        "F0*tanh(v/vref)",
    ),
    _spec(
        "piecewise_shear",
        31,
        "fluid",
        ("mu", "gamma", "gc", "L"),
        (VISCOSITY, FREQUENCY, FREQUENCY, LENGTH),
        PRESSURE,
        ((1.0, 2.0), (0.4, 2.0), (1.0, 1.2), (1.0, 2.0)),
        ((5.0, 7.0), (3.0, 5.0), (1.4, 1.6), (5.0, 7.0)),
        None,
        1.0,
        "unrepresentable",
        False,
        "piecewise mu*gamma",
    ),
    _spec(
        "confounder_flux",
        32,
        "thermal_wave",
        ("k", "dT", "L", "t"),
        (THERM_COND, TEMPERATURE, LENGTH, TIME),
        HEAT_FLUX,
        _box(1.0, 2.0, 4),
        _box(5.0, 7.0, 4),
        None,
        1.0,
        "unrepresentable",
        False,
        "k*dT/L*z_hidden",
    ),
    _spec(
        "logistic_transition",
        33,
        "orbital",
        ("vmax", "r", "r0", "m"),
        (VELOCITY, LENGTH, LENGTH, MASS),
        VELOCITY,
        ((1.0, 2.0), (0.2, 4.0), (1.8, 2.2), (1.0, 2.0)),
        ((5.0, 7.0), (5.0, 8.0), (2.4, 2.8), (5.0, 7.0)),
        None,
        1.0,
        "unrepresentable",
        False,
        "vmax/(1+exp(-3*(r-r0)))",
    ),
    _spec(
        "missing_scale_oscillation",
        34,
        "mechanics",
        ("A", "t", "L", "m"),
        (LENGTH, TIME, LENGTH, MASS),
        LENGTH,
        ((1.0, 2.0), (0.3, 6.5), (1.0, 2.0), (1.0, 2.0)),
        ((5.0, 7.0), (8.0, 12.0), (5.0, 7.0), (5.0, 7.0)),
        None,
        1.0,
        "unrepresentable",
        False,
        "A*sin(t/0.7)_scale_hidden",
    ),
    _spec(
        "atan_response",
        35,
        "thermal_wave",
        ("A", "t", "L", "m"),
        (LENGTH, TIME, LENGTH, MASS),
        LENGTH,
        ((1.0, 2.0), (0.3, 6.5), (1.0, 2.0), (1.0, 2.0)),
        ((5.0, 7.0), (8.0, 12.0), (5.0, 7.0), (5.0, 7.0)),
        None,
        1.0,
        "unrepresentable",
        False,
        "A*atan(t)",
    ),
)

LOCKED_TASKS: tuple[TaskSpec, ...] = LOCKED_REPRESENTABLE + LOCKED_UNREPRESENTABLE
ALL_TASKS: tuple[TaskSpec, ...] = DEV_TASKS + LOCKED_TASKS
NON_MONOMIAL_IDS: tuple[str, ...] = tuple(
    spec.task_id for spec in LOCKED_REPRESENTABLE if not spec.monomial
)


def _law_resonance(row: Mapping[str, float]) -> float:
    return (1.0 / (2.0 * math.pi)) / math.sqrt(row["L"] * row["C"])


def _law_cap_energy(row: Mapping[str, float]) -> float:
    return 0.5 * row["C"] * row["V"] * row["V"]


def _law_rc_time(row: Mapping[str, float]) -> float:
    return row["R"] * row["C"]


def _law_ind_energy(row: Mapping[str, float]) -> float:
    return 0.5 * row["L"] * row["I"] * row["I"]


def _law_ohm(row: Mapping[str, float]) -> float:
    return row["I"] * row["R"]


def _law_rc_decay(row: Mapping[str, float]) -> float:
    return row["V0"] * math.exp(-row["t"] / (row["R"] * row["C"]))


def _law_pendulum(row: Mapping[str, float]) -> float:
    return 2.0 * math.pi * math.sqrt(row["L"] / row["g"])


def _law_spring(row: Mapping[str, float]) -> float:
    return math.sqrt(row["k"] / row["m"]) / (2.0 * math.pi)


def _law_galileo(row: Mapping[str, float]) -> float:
    return row["v0"] + row["g"] * row["t"]


def _law_dyn_pressure(row: Mapping[str, float]) -> float:
    return 0.5 * row["rho"] * row["v"] * row["v"]


def _law_bernoulli(row: Mapping[str, float]) -> float:
    return math.sqrt(2.0 * row["dP"] / row["rho"])


def _law_pressure_sum(row: Mapping[str, float]) -> float:
    return row["P1"] + row["P2"]


def _law_wave_speed(row: Mapping[str, float]) -> float:
    return math.sqrt(row["Tens"] / row["mu"])


def _law_acoustic(row: Mapping[str, float]) -> float:
    return row["rho"] * row["c"]


def _law_beat(row: Mapping[str, float]) -> float:
    return row["f1"] - row["f2"]


def _law_centripetal(row: Mapping[str, float]) -> float:
    return row["v"] * row["v"] / row["r"]


def _law_rot_ke(row: Mapping[str, float]) -> float:
    return 0.5 * row["I"] * row["omega"] * row["omega"]


def _law_kepler(row: Mapping[str, float]) -> float:
    return 2.0 * math.pi * row["a"] * math.sqrt(row["a"] / row["mu"])


def _law_tanh_drag(row: Mapping[str, float]) -> float:
    return row["F0"] * math.tanh(row["v"] / row["vref"])


def _law_piecewise(row: Mapping[str, float]) -> float:
    base = row["mu"] * row["gamma"]
    if row["gamma"] < row["gc"]:
        return base
    return 2.5 * base


def _law_logistic(row: Mapping[str, float]) -> float:
    return row["vmax"] / (1.0 + math.exp(-3.0 * (row["r"] - row["r0"])))


def _law_missing_scale(row: Mapping[str, float]) -> float:
    return row["A"] * math.sin(row["t"] / 0.7)


def _law_atan(row: Mapping[str, float]) -> float:
    return row["A"] * math.atan(row["t"])


LAWS: dict[str, Law] = {
    "rlc_resonance": _law_resonance,
    "rlc_capacitive_energy": _law_cap_energy,
    "rlc_rc_time": _law_rc_time,
    "rlc_inductive_energy": _law_ind_energy,
    "rlc_ohm": _law_ohm,
    "rlc_rc_decay": _law_rc_decay,
    "pendulum_period": _law_pendulum,
    "spring_frequency": _law_spring,
    "galileo_velocity": _law_galileo,
    "dynamic_pressure": _law_dyn_pressure,
    "bernoulli_speed": _law_bernoulli,
    "pressure_sum": _law_pressure_sum,
    "wave_speed": _law_wave_speed,
    "acoustic_impedance": _law_acoustic,
    "beat_frequency": _law_beat,
    "centripetal_accel": _law_centripetal,
    "rotational_ke": _law_rot_ke,
    "kepler_period": _law_kepler,
    "tanh_drag": _law_tanh_drag,
    "piecewise_shear": _law_piecewise,
    "logistic_transition": _law_logistic,
    "missing_scale_oscillation": _law_missing_scale,
    "atan_response": _law_atan,
}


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
        row = {
            name: lo + (hi - lo) * rng.random()
            for name, (lo, hi) in zip(spec.variables, bounds, strict=True)
        }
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


def _clean_targets(
    spec: TaskSpec,
    rows: Sequence[Mapping[str, float]],
    rng: random.Random,
) -> list[float]:
    if spec.task_id == "confounder_flux":
        hidden = [0.5 + 1.5 * rng.random() for _ in rows]
        return [row["k"] * row["dT"] / row["L"] * z for row, z in zip(rows, hidden, strict=True)]
    law = LAWS[spec.task_id]
    return [law(row) for row in rows]


def reference_skeleton(spec: TaskSpec) -> str:
    if spec.reference is None:
        return "<unrepresentable>"
    return canonical(spec.reference)


def reference_in_grammar(spec: TaskSpec) -> bool:
    if spec.reference is None:
        return False
    return index_of(spec.variables, canonical(spec.reference)) is not None


def bounds_are_disjoint(spec: TaskSpec) -> bool:
    return all(
        train[1] < test[0] for train, test in zip(spec.train_bounds, spec.test_bounds, strict=True)
    )


def locked_spec_payload() -> list[dict[str, object]]:
    """Canonical locked-task spec hashed by SHA256SUMS through tasks.py."""

    payload: list[dict[str, object]] = []
    for spec in LOCKED_TASKS:
        payload.append(
            {
                "task_id": spec.task_id,
                "task_index": spec.task_index,
                "domain": spec.domain,
                "variables": list(spec.variables),
                "train_bounds": [list(pair) for pair in spec.train_bounds],
                "test_bounds": [list(pair) for pair in spec.test_bounds],
                "noise_scale": spec.noise_scale,
                "role": spec.role,
                "monomial": spec.monomial,
                "law_name": spec.law_name,
                "reference": reference_skeleton(spec),
            }
        )
    return payload


def make_trial(
    spec: TaskSpec,
    seed: int,
    *,
    shuffle_targets: bool = False,
) -> tuple[VisibleTask, HiddenReference]:
    """Draw one seeded trial. Test rows stay sealed inside HiddenReference."""

    train_rows = _sample_rows(_stream(seed, spec.task_index, 1), spec, spec.train_bounds, N_TRAIN)
    val_rows = _sample_rows(_stream(seed, spec.task_index, 2), spec, spec.train_bounds, N_VAL)
    test_rows = _sample_rows(_stream(seed, spec.task_index, 3), spec, spec.test_bounds, N_TEST)
    y_train = _noise(
        _stream(seed, spec.task_index, 4),
        _clean_targets(spec, train_rows, _stream(seed, spec.task_index, 7)),
        spec.noise_scale,
    )
    y_val = _noise(
        _stream(seed, spec.task_index, 5),
        _clean_targets(spec, val_rows, _stream(seed, spec.task_index, 8)),
        spec.noise_scale,
    )
    y_test = _noise(
        _stream(seed, spec.task_index, 6),
        _clean_targets(spec, test_rows, _stream(seed, spec.task_index, 9)),
        spec.noise_scale,
    )
    if shuffle_targets:
        y_train = permute_targets(y_train, seed, spec.task_index, 1)
        y_val = permute_targets(y_val, seed, spec.task_index, 2)
    visible = VisibleTask(
        task_id=spec.task_id,
        task_index=spec.task_index,
        seed=seed,
        variables=spec.variables,
        environment=spec.environment,
        target=spec.target,
        train_rows=tuple(train_rows),
        y_train=y_train,
        val_rows=tuple(val_rows),
        y_val=y_val,
        cap=B_EQUAL,
        role=spec.role,
    )
    hidden = HiddenReference(
        task_id=spec.task_id,
        task_index=spec.task_index,
        canonical_name=reference_skeleton(spec),
        coefficient=spec.coefficient,
        test_rows=tuple(test_rows),
        y_test=y_test,
        role=spec.role,
        monomial=spec.monomial,
    )
    return visible, hidden


def permute_targets(
    values: Sequence[float],
    seed: int,
    task_index: int,
    split: int,
) -> tuple[float, ...]:
    """A non-identity permutation of one target split."""

    rng = random.Random(47_047_800 + seed * 1_000 + task_index * 10 + split)
    order = list(range(len(values)))
    for _ in range(8):
        rng.shuffle(order)
        if any(index != item for index, item in enumerate(order)):
            break
    else:
        order = order[1:] + order[:1]
    return tuple(values[index] for index in order)


def task_by_id(task_id: str) -> TaskSpec:
    for spec in ALL_TASKS:
        if spec.task_id == task_id:
            return spec
    raise KeyError(task_id)
