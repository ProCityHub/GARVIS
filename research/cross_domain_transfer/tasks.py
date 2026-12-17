"""Synthetic tasks, sealed references, and the frozen design constants.

Source domains, target domains, tuning seeds, and held-out seeds are
disjoint. The arm-facing view contains the fit rows, the validation rows,
the test abscissae, and the measurement window. It does not contain the
family, the parameters, the noiseless test curve, or the test responses.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import NamedTuple

from research.cross_domain_transfer.families import (
    MEMORY_FAMILIES,
    NEGATIVE_CONTROLS,
    POWER_EXPONENTS,
    VisibleTask,
    predict,
)

STUDY_ID = "P-CDT-034"
FROZEN_ON = "2026-12-17"
N_PER_SEED = 200
N_TRAIN = 32
N_GATE = 16
N_TEST = 24
ACCEPT_TOL = 0.08
RECOVERY_TOL = 0.05
CANDIDATE_RATIO_MAX = 0.60
RATE_MARGIN = 0.02
NONINFERIORITY_MARGIN = 0.02
AUROC_MIN = 0.80
MIN_CLASS = 30
ORACLE_MIN = 0.99
SHUFFLED_TARGET_MAX = 0.08
BRIER_SCALE = 0.50
N_BOOTSTRAP = 10_000
TASKS_PER_ARM = 2_000

SOURCE_SEEDS: tuple[int, ...] = tuple(range(34034001, 34034011))
TUNING_SEEDS: tuple[int, ...] = tuple(range(34034101, 34034111))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(34034201, 34034211))
SHUFFLE_RANK_SEED = 34034301
RANDOM_ORDER_SEED = 34034302
SHUFFLE_TARGET_SEED = 34034303
H1_BOOTSTRAP_SEED = 34034401
H2_RECOVERY_S_SEED = 34034402
H2_RECOVERY_R_SEED = 34034403
H2_COST_S_SEED = 34034404
H2_COST_R_SEED = 34034405
H3_ERROR_T_SEED = 34034406
H3_ERROR_TG_SEED = 34034407

GATE_GRID: tuple[float, ...] = (0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50)
SCALE_LO = 0.5
SCALE_HI = 4.0
_STREAM_STRIDE = 1_000_003
_SHA256 = 64


class Domain(NamedTuple):
    """One measurement window. Intervals below do not overlap."""

    name: str
    unit: str
    lo: float
    hi: float
    noise: float


SOURCE_DOMAINS: tuple[Domain, ...] = (
    Domain("src_rad", "rad", 0.05, 0.45, 0.010),
    Domain("src_metre", "m", 0.50, 4.50, 0.020),
    Domain("src_second", "s", 5.0, 45.0, 0.015),
)
TARGET_DOMAINS: tuple[Domain, ...] = (
    Domain("tgt_kilogram", "kg", 50.0, 450.0, 0.020),
    Domain("tgt_volt", "V", 500.0, 4500.0, 0.012),
    Domain("tgt_hertz", "Hz", 5000.0, 45000.0, 0.018),
)


class RevealedReference(NamedTuple):
    """Label block. Constructed only after a prediction digest is accepted."""

    family: str
    params: tuple[float, ...]
    domain: str
    unit: str
    in_memory: bool
    noiseless_test: tuple[float, ...]
    y_test: tuple[float, ...]


class HiddenReference:
    """Sealed labels. A SHA-256 digest must be presented before they open."""

    def __init__(
        self,
        family: str,
        params: tuple[float, ...],
        domain: str,
        unit: str,
        in_memory: bool,
        noiseless_test: tuple[float, ...],
        y_test: tuple[float, ...],
    ) -> None:
        self._family = family
        self._params = params
        self._domain = domain
        self._unit = unit
        self._in_memory = in_memory
        self._noiseless_test = noiseless_test
        self._y_test = y_test
        self.revealed = False

    def __repr__(self) -> str:
        return f"HiddenReference(sealed={not self.revealed})"

    def reveal(self, prediction_hash: str) -> RevealedReference:
        """Open the seal after the prediction digest exists."""

        if not _is_sha256(prediction_hash):
            raise RuntimeError("reference stays hidden until the prediction hash is frozen")
        self.revealed = True
        return RevealedReference(
            family=self._family,
            params=self._params,
            domain=self._domain,
            unit=self._unit,
            in_memory=self._in_memory,
            noiseless_test=self._noiseless_test,
            y_test=self._y_test,
        )


class SealedTask:
    """Visible rows plus a seal. Labels are name-mangled."""

    def __init__(
        self,
        visible: VisibleTask,
        family: str,
        params: tuple[float, ...],
        domain: str,
        unit: str,
        noiseless_test: tuple[float, ...],
        y_test: tuple[float, ...],
    ) -> None:
        self._visible = visible
        self.__family = family
        self.__params = params
        self.__domain = domain
        self.__unit = unit
        self.__noiseless_test = noiseless_test
        self.__y_test = y_test

    def visible(self) -> VisibleTask:
        """Return the arm-facing rows. This view has no label fields."""

        return self._visible

    def oracle_family(self) -> str:
        """Family name for the sanity oracle only. Parameters stay sealed."""

        return self.__family

    def seal(self) -> HiddenReference:
        """Return a fresh seal. Each arm opens its own."""

        return HiddenReference(
            self.__family,
            self.__params,
            self.__domain,
            self.__unit,
            self.__family in MEMORY_FAMILIES,
            self.__noiseless_test,
            self.__y_test,
        )


def _is_sha256(value: str) -> bool:
    if len(value) != _SHA256:
        return False
    return all(character in "0123456789abcdef" for character in value)


def stream_seed(seed: int, index: int) -> int:
    """Independent stream for one task."""

    return seed * _STREAM_STRIDE + index


def family_for(index: int) -> str:
    """Frozen mixture inside each block of 200 tasks."""

    slot = index % N_PER_SEED
    if slot < 48:
        return "reciprocal"
    if slot < 88:
        return "inverse_sqrt"
    if slot < 120:
        return "power"
    if slot < 144:
        return "linear"
    if slot < 160:
        return "log"
    if slot < 180:
        return "damped_sinusoid"
    return "logistic"


def domain_for(index: int, domains: tuple[Domain, ...]) -> Domain:
    """Cycle the declared domains. Source and target tuples are disjoint."""

    return domains[index % len(domains)]


def canonical_prediction(
    arm: str,
    seed: int,
    index: int,
    abstained: bool,
    family: str | None,
    params: tuple[float, ...],
) -> str:
    """Byte string hashed before the reference is opened."""

    if abstained or family is None:
        token = "abstain"
    else:
        rendered = ",".join(f"{value:.8f}" for value in params)
        token = f"{family}|{rendered}"
    return f"{arm}|{seed}|{index}|{token}"


def prediction_digest(
    arm: str,
    seed: int,
    index: int,
    abstained: bool,
    family: str | None,
    params: tuple[float, ...],
) -> str:
    """SHA-256 of :func:`canonical_prediction`."""

    text = canonical_prediction(arm, seed, index, abstained, family, params)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(math.log(lo) + rng.random() * (math.log(hi) - math.log(lo)))


def _standard_noise(rng: random.Random) -> float:
    """Irwin–Hall standardization of twelve uniform draws. Mean 0, variance 1."""

    total = 0.0
    for _ in range(12):
        total += rng.random()
    return total - 6.0


def _draw_params(family: str, rng: random.Random, domain: Domain) -> tuple[float, ...]:
    """Draw parameters. The power exponent is a grid index, not a continuous fit."""

    if family in {"reciprocal", "inverse_sqrt", "damped_sinusoid", "logistic"}:
        return (_log_uniform(rng, SCALE_LO, SCALE_HI),)
    if family == "power":
        exponent = POWER_EXPONENTS[rng.randrange(len(POWER_EXPONENTS))]
        return (exponent, _log_uniform(rng, SCALE_LO, SCALE_HI))
    x_ref = math.sqrt(domain.lo * domain.hi)
    alpha = _log_uniform(rng, SCALE_LO, SCALE_HI)
    beta = _log_uniform(rng, SCALE_LO, SCALE_HI)
    if family == "linear":
        return (alpha * x_ref, beta)
    if family == "log":
        intercept = x_ref * (alpha - beta * math.log(domain.lo))
        slope = beta * x_ref
        return (intercept, slope)
    raise ValueError(f"unknown generating family: {family}")


def _draw_x(rng: random.Random, domain: Domain, count: int) -> tuple[float, ...]:
    return tuple(_log_uniform(rng, domain.lo, domain.hi) for _ in range(count))


def _observe(noiseless: tuple[float, ...], rng: random.Random, sigma: float) -> tuple[float, ...]:
    return tuple(value * (1.0 + sigma * _standard_noise(rng)) for value in noiseless)


def generate_task(seed: int, index: int, domains: tuple[Domain, ...]) -> SealedTask:
    """Build one task. Draw order is fixed in the preregistration."""

    if index < 0 or index >= N_PER_SEED:
        raise ValueError("index must lie in the frozen per-seed block")
    family = family_for(index)
    if family not in MEMORY_FAMILIES and family not in NEGATIVE_CONTROLS:
        raise RuntimeError("generator produced a family outside the frozen mixture")
    domain = domain_for(index, domains)
    rng = random.Random(stream_seed(seed, index))
    params = _draw_params(family, rng, domain)
    x_train = _draw_x(rng, domain, N_TRAIN)
    x_gate = _draw_x(rng, domain, N_GATE)
    x_test = _draw_x(rng, domain, N_TEST)
    noiseless_train = predict(family, params, x_train, domain.lo, domain.hi)
    noiseless_gate = predict(family, params, x_gate, domain.lo, domain.hi)
    noiseless_test = predict(family, params, x_test, domain.lo, domain.hi)
    y_train = _observe(noiseless_train, rng, domain.noise)
    y_gate = _observe(noiseless_gate, rng, domain.noise)
    y_test = _observe(noiseless_test, rng, domain.noise)
    visible = VisibleTask(
        x_train=x_train,
        y_train=y_train,
        x_gate=x_gate,
        y_gate=y_gate,
        x_test=x_test,
        window_lo=domain.lo,
        window_hi=domain.hi,
    )
    return SealedTask(
        visible=visible,
        family=family,
        params=params,
        domain=domain.name,
        unit=domain.unit,
        noiseless_test=noiseless_test,
        y_test=y_test,
    )


def generate_split(
    seeds: tuple[int, ...],
    domains: tuple[Domain, ...],
) -> list[tuple[int, int, SealedTask]]:
    """Every seed contributes the same 200-task mixture on the given domains."""

    rows: list[tuple[int, int, SealedTask]] = []
    for seed in seeds:
        for index in range(N_PER_SEED):
            rows.append((seed, index, generate_task(seed, index, domains)))
    return rows


def shuffle_responses(task: VisibleTask, seed: int, index: int) -> VisibleTask:
    """Permute fit and validation responses. Abscissae and the window stay."""

    rng = random.Random(SHUFFLE_TARGET_SEED * _STREAM_STRIDE + stream_seed(seed, index))
    y_train = list(task.y_train)
    y_gate = list(task.y_gate)
    rng.shuffle(y_train)
    rng.shuffle(y_gate)
    return VisibleTask(
        x_train=task.x_train,
        y_train=tuple(y_train),
        x_gate=task.x_gate,
        y_gate=tuple(y_gate),
        x_test=task.x_test,
        window_lo=task.window_lo,
        window_hi=task.window_hi,
    )
