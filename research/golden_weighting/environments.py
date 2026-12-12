"""Seeded synthetic environments for the Chapter 17 weighting benchmark.

Each transition draws positive log-normal observer, actor, and bridge
channels, then a next-state target

    y = O * A**alpha_star * B**beta_star + epsilon

with independent Gaussian noise. On a frozen stride, one channel is
replaced by a missing, non-positive, or non-finite defect and the target
is left undefined. Those rows are holds. They are not scored as 0.0.

The golden-target signal is ``lattice_c``, reached through ``oracle``
when the true exponents are the canonical pair. Other regimes use the
general power product with the exponents named below. Phi is not
recomputed here.

This module is research-only. Nothing under src/ may import it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from garvis.article_xix_math import ALPHA, BETA
from research.golden_weighting.estimators import oracle

N_TRANSITIONS = 800
HOLD_STRIDE = 25
INPUT_LOG_SIGMA = 0.55
LIGHT_NOISE_SIGMA = 0.05
HEAVY_NOISE_SIGMA = 0.60
SWITCH_BLOCK = 40
NULL_K = 1000
NULL_SCALE = 1.0
BOOTSTRAP_RESAMPLES = 10_000
FORGETTING = 0.85
RIDGE = 1.0

SEED_ACTOR_DOMINANT = 17_017_011
SEED_BRIDGE_DOMINANT = 17_017_012
SEED_BALANCED = 17_017_013
SEED_GOLDEN_TARGET = 17_017_014
SEED_SWITCHING = 17_017_015
SEED_HEAVY_NOISE = 17_017_016
SEED_BOOTSTRAP = 17_017_017
SEED_NULL = 17_017_018

ACTOR_DOMINANT = (0.8, 0.2)
BRIDGE_DOMINANT = (0.2, 0.8)
BALANCED = (0.5, 0.5)

ENVIRONMENT_NAMES = (
    "actor-dominant",
    "bridge-dominant",
    "balanced",
    "golden-target",
    "switching",
    "heavy-noise",
)

# H1 and H2 use only regimes whose true exponents are not the golden pair.
# golden-target is the positive control and is excluded. switching and
# heavy-noise are the H4 regimes and are excluded from the pooled claim.
EVIDENCE_ENVIRONMENTS = (
    "actor-dominant",
    "bridge-dominant",
    "balanced",
)

CHAPTER_ENVIRONMENTS = (
    "actor-dominant",
    "bridge-dominant",
    "balanced",
    "golden-target",
)

# Sign of (golden MSE - equal MSE). Negative means golden has the lower error.
CHAPTER_SIGNS = {
    "actor-dominant": -1,
    "bridge-dominant": 1,
    "balanced": 1,
    "golden-target": -1,
}

ENVIRONMENT_SEEDS = {
    "actor-dominant": SEED_ACTOR_DOMINANT,
    "bridge-dominant": SEED_BRIDGE_DOMINANT,
    "balanced": SEED_BALANCED,
    "golden-target": SEED_GOLDEN_TARGET,
    "switching": SEED_SWITCHING,
    "heavy-noise": SEED_HEAVY_NOISE,
}

# Defects cycle through the three channels. None is a missing input.
_DEFECTS: tuple[float | None, ...] = (0.0, -1.0, float("nan"), float("inf"), None)
_CHANNELS = ("observer", "actor", "bridge")


@dataclass(frozen=True)
class Transition:
    """One synthetic next-state draw.

    ``target`` is None when any input was replaced by a defect. That is a
    hold, not a target of 0.0.
    """

    environment: str
    index: int
    observer: float | None
    actor: float | None
    bridge: float | None
    target: float | None
    alpha_star: float
    beta_star: float
    input_undefined: bool


def noise_sigma(name: str) -> float:
    if name == "heavy-noise":
        return HEAVY_NOISE_SIGMA
    if name in ENVIRONMENT_NAMES:
        return LIGHT_NOISE_SIGMA
    raise KeyError(name)


def exponents_at(name: str, index: int) -> tuple[float, float]:
    """True exponents for this environment and time index."""

    if name == "actor-dominant":
        return ACTOR_DOMINANT
    if name == "bridge-dominant":
        return BRIDGE_DOMINANT
    if name in ("balanced", "heavy-noise"):
        return BALANCED
    if name == "golden-target":
        return (ALPHA, BETA)
    if name == "switching":
        regime = (index // SWITCH_BLOCK) % 2
        if regime == 0:
            return ACTOR_DOMINANT
        return BRIDGE_DOMINANT
    raise KeyError(name)


def _apply_defect(
    index: int,
    observer: float,
    actor: float,
    bridge: float,
) -> tuple[float | None, float | None, float | None, bool]:
    if index % HOLD_STRIDE != HOLD_STRIDE - 1:
        return observer, actor, bridge, False
    slot = index // HOLD_STRIDE
    defect = _DEFECTS[slot % len(_DEFECTS)]
    channel = _CHANNELS[(slot // len(_DEFECTS)) % len(_CHANNELS)]
    values: dict[str, float | None] = {
        "observer": observer,
        "actor": actor,
        "bridge": bridge,
    }
    values[channel] = defect
    return values["observer"], values["actor"], values["bridge"], True


def _signal(observer: float, actor: float, bridge: float, alpha: float, beta: float) -> float:
    predicted = oracle(observer, actor, bridge, alpha, beta)
    if predicted is None:
        raise RuntimeError("a positive finite draw produced an undefined signal")
    return predicted


def generate_environment(name: str) -> list[Transition]:
    """Draw ``N_TRANSITIONS`` rows for one named environment.

    Loop order is the transition index. Inputs are drawn before the noise
    term, and both are drawn even on defect rows so the seed stream does
    not depend on the hold. The defect overwrites one channel afterward
    and drops the target.
    """

    if name not in ENVIRONMENT_SEEDS:
        raise KeyError(name)
    generator = random.Random(ENVIRONMENT_SEEDS[name])
    sigma = noise_sigma(name)
    rows: list[Transition] = []
    for index in range(N_TRANSITIONS):
        observer = math.exp(generator.gauss(0.0, INPUT_LOG_SIGMA))
        actor = math.exp(generator.gauss(0.0, INPUT_LOG_SIGMA))
        bridge = math.exp(generator.gauss(0.0, INPUT_LOG_SIGMA))
        alpha, beta = exponents_at(name, index)
        noise = generator.gauss(0.0, sigma)
        observed, acted, linked, undefined = _apply_defect(index, observer, actor, bridge)
        if undefined:
            target = None
        else:
            target = _signal(observer, actor, bridge, alpha, beta) + noise
        rows.append(
            Transition(
                environment=name,
                index=index,
                observer=observed,
                actor=acted,
                bridge=linked,
                target=target,
                alpha_star=alpha,
                beta_star=beta,
                input_undefined=undefined,
            )
        )
    return rows


def generate_all() -> dict[str, list[Transition]]:
    """Generate every preregistered environment in ``ENVIRONMENT_NAMES`` order."""

    return {name: generate_environment(name) for name in ENVIRONMENT_NAMES}
