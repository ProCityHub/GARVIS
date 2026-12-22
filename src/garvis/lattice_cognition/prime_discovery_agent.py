"""Prime Discovery Agent prototype. Origin: Adrien D. Thomas."""
from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

from garvis.episodes.filer import EpisodeFiler
from garvis.lattice_cognition.native_propagation import observe, predict


class PrimeDiscoveryAgent:
    """File local candidate experiments without accepting empirical claims."""

    def __init__(self, filer: EpisodeFiler):
        self.filer = filer

    def run(self, initial_rsi, inputs):
        state = initial_rsi
        for cycle, (observer, actor, bridge) in enumerate(inputs, 1):
            cycle_id = "prime_" + uuid4().hex
            meta = {
                "producing_component": "prime_discovery_agent",
                "source": "synthetic mathematical computation",
                "units": "dimensionless",
            }

            def stamp():
                return datetime.now(timezone.utc).isoformat()

            self.filer.append_raw_pre(
                cycle_id, body={"previous": state, "O": observer,
                                "A": actor, "B": bridge},
                source_time=stamp(), **meta,
            )
            seed = predict(cycle, state, observer, actor, bridge)
            self.filer.append_predict(
                cycle_id, body=asdict(seed), source_time=stamp(), **meta,
            )
            self.filer.append_act(
                cycle_id, body={"operation": "local candidate evaluation"},
                source_time=stamp(), **meta,
            )
            # Recalculation is not independent empirical evidence.
            result = predict(cycle, state, observer, actor, bridge)
            self.filer.append_raw_post(
                cycle_id, body=asdict(result), source_time=stamp(), **meta,
            )
            self.filer.append_diff(
                cycle_id, body=observe(seed, result.candidate_rsi),
                source_time=stamp(), **meta,
            )
            self.filer.append_verify(
                cycle_id, outcome="AMBIGUOUS",
                body={"reason": "same-model numerical replay only"},
                source_time=stamp(), **meta,
            )
            self.filer.append_learn(
                cycle_id, previous=state, coherence=seed.coherence,
                claim=None, memory_ref="candidate-only",
                hold_reason="No independent observation",
                source_time=stamp(), **meta,
            )
            state = seed.candidate_rsi
            yield cycle_id, seed
