"""Synthetic drift and null worlds for the emotional-memory ledger.

State tokens are labels. They are not emotions. The outcome of a trial
stays sealed until a prediction digest is supplied.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

WORLD_DRIFT = "drift"
WORLD_NULL = "null"
CONTEXTS = ("c0", "c1", "c2", "c3")
STATES = ("t0", "t1")


class OutcomeSealError(RuntimeError):
    """The outcome was requested before the prediction was frozen."""


@dataclass(frozen=True)
class HiddenOutcome:
    """A sealed Bernoulli outcome. Reveal requires a prediction digest."""

    _value: int

    def reveal(self, prediction_digest: str) -> int:
        if not isinstance(prediction_digest, str) or not prediction_digest.strip():
            raise OutcomeSealError("prediction must be frozen before the outcome is revealed")
        if self._value not in (0, 1):
            raise ValueError("outcome must be 0 or 1")
        return self._value


@dataclass(frozen=True)
class Trial:
    """One synthetic trial. ``hidden`` stays sealed until PREDICT is frozen."""

    index: int
    context: str
    state: str
    true_p: float
    drifted: bool
    hidden: HiddenOutcome


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be an integer")


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _bernoulli(generator: random.Random, probability: float) -> int:
    if probability < 0.0 or probability > 1.0:
        raise ValueError("probability must lie in [0, 1]")
    return 1 if generator.random() < probability else 0


def drift_probability(state: str, drifted: bool, manifest: dict[str, Any]) -> float:
    """Return the frozen drift-world probability for a state token."""

    p0 = _as_float(manifest["pre_drift_p_state0"], "pre_drift_p_state0")
    p1 = _as_float(manifest["pre_drift_p_state1"], "pre_drift_p_state1")
    if state == "t0":
        return (1.0 - p0) if drifted else p0
    if state == "t1":
        return (1.0 - p1) if drifted else p1
    raise ValueError(f"unknown state {state}")


def null_probability(context: str, manifest: dict[str, Any]) -> float:
    """Return the frozen null-world probability for a context."""

    rates = manifest["null_context_p"]
    if not isinstance(rates, list) or len(rates) != len(CONTEXTS):
        raise TypeError("null_context_p must list one rate per context")
    index = CONTEXTS.index(context)
    return _as_float(rates[index], "null_context_p")


def generate_sequence(world: str, seed: int, manifest: dict[str, Any]) -> list[Trial]:
    """Draw one sealed sequence. Loop order is trial index only."""

    if world not in {WORLD_DRIFT, WORLD_NULL}:
        raise ValueError(f"unknown world {world}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    length = _as_int(manifest["sequence_length"], "sequence_length")
    drift_index = _as_int(manifest["drift_index"], "drift_index")
    generator = random.Random(seed)
    trials: list[Trial] = []
    for index in range(length):
        context = CONTEXTS[generator.randrange(len(CONTEXTS))]
        state = STATES[generator.randrange(len(STATES))]
        drifted = world == WORLD_DRIFT and index >= drift_index
        if world == WORLD_DRIFT:
            true_p = drift_probability(state, drifted, manifest)
        else:
            true_p = null_probability(context, manifest)
        outcome = _bernoulli(generator, true_p)
        trials.append(
            Trial(
                index=index,
                context=context,
                state=state,
                true_p=true_p,
                drifted=drifted,
                hidden=HiddenOutcome(outcome),
            )
        )
    return trials


def shuffled_states(trials: list[Trial], seed: int, shuffle_seed: int) -> list[str]:
    """Return the state multiset after a fixed permutation."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int):
        raise TypeError("shuffle_seed must be an integer")
    states = [trial.state for trial in trials]
    random.Random(shuffle_seed + seed).shuffle(states)
    return states


def oracle_brier(true_p: float) -> float:
    """Irreducible Brier score p(1-p) at the known trial probability."""

    if true_p < 0.0 or true_p > 1.0:
        raise ValueError("true_p must lie in [0, 1]")
    return true_p * (1.0 - true_p)
