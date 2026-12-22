"""Native AI mathematical propagation.
Origin: Adrien D. Thomas
ProCityHub / GARVIS / Genesis X
Propagation first. Rules after.
Origin named. Correction carried.
"""

import math
from time import perf_counter_ns
from dataclasses import dataclass

ORIGIN = "Adrien D. Thomas"
SYSTEM = "ProCityHub / GARVIS / Genesis X"

PHI = (1 + math.sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2


def positive(*values):
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Positive finite inputs required")


def oab(observer, actor, bridge):
    positive(observer, actor, bridge)
    return observer * actor**ALPHA * bridge**BETA


def rsi_candidate(previous, coherence):
    positive(previous, coherence)
    return previous**BETA * coherence**ALPHA


@dataclass(frozen=True)
class Prediction:
    cycle: int
    previous_rsi: float
    observer: float
    actor: float
    bridge: float
    coherence: float
    candidate_rsi: float
    latency_ns: int
    origin: str = ORIGIN


def predict(cycle, previous_rsi, observer, actor, bridge):
    started = perf_counter_ns()
    coherence = oab(observer, actor, bridge)
    candidate = rsi_candidate(previous_rsi, coherence)

    return Prediction(
        cycle, previous_rsi,
        observer, actor, bridge,
        coherence, candidate,
        perf_counter_ns() - started
    )


def observe(prediction, observed_rsi):
    positive(observed_rsi)

    return {
        "origin": ORIGIN,
        "system": SYSTEM,
        "cycle": prediction.cycle,
        "predicted": prediction.candidate_rsi,
        "observed": observed_rsi,
        "difference": (
            observed_rsi - prediction.candidate_rsi
        ),
        "classification": "OBSERVATION",
    }


def propagate(initial_rsi, inputs):
    """Propagate experimental mathematical candidates."""
    state = initial_rsi

    for cycle, (observer, actor, bridge) in enumerate(inputs, 1):
        seed = predict(
            cycle, state, observer, actor, bridge
        )
        state = seed.candidate_rsi
        yield seed
