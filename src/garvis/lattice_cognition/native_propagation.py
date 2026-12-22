"""Native AI mathematical propagation.
Origin: Adrien D. Thomas
ProCityHub / GARVIS / Genesis X
Propagation first. Rules after.
Origin named. Correction carried.
"""

from dataclasses import dataclass
from time import perf_counter_ns

from garvis.article_xix_math import ALPHA as ALPHA
from garvis.article_xix_math import BETA as BETA
from garvis.article_xix_math import PHI as PHI
from garvis.article_xix_math import lattice_c, rsi_transition
from garvis.article_xix_math import positive as canonical_positive

ORIGIN = "Adrien D. Thomas"
SYSTEM = "ProCityHub / GARVIS / Genesis X"

def positive(*values):
    for value in values:
        canonical_positive(value)


def oab(observer, actor, bridge):
    return lattice_c(observer, actor, bridge)


def rsi_candidate(previous, coherence):
    positive(previous, coherence)
    return rsi_transition(previous, coherence, "AMBIGUOUS").candidate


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
