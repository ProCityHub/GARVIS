"""Native Genesis X synthetic heartbeat. Architect: Adrien D. Thomas.
No external actions, empirical verification or persistent RSI promotion.
"""
from .directive666_organs import ORGANS, STAGES, next_stage
from .directive666_math import positive
from .directive666_cognition import brain, will, judgment
from .prime_oab_reciprocal import PHASE_NAMES
from time import monotonic_ns
from .directive666_unified_organs import route_body, validate_contract

def simulate(observer, actor, bridge, previous=None, *, ledger=None, cycle=None):
    """Run an explicitly synthetic, unverified heartbeat and hold RSI."""
    if previous is not None and not positive(previous):
        raise ValueError("invalid previous RSI")
    if (ledger is None) != (cycle is None):
        raise ValueError("ledger and cycle must be supplied together")
    validate_contract()
    start = monotonic_ns()
    records = []
    phases = []
    def phase(name, payload):
        if PHASE_NAMES[len(phases)] != name:
            raise ValueError("invalid cognitive phase")
        phases.append({"phase": name, "payload": payload, "elapsed_ns": monotonic_ns() - start})
        return phases[-1]
    def emit(stage, payload):
        if next_stage(r["stage"] for r in records) != stage:
            raise ValueError("invalid stage")
        routing = route_body(stage, (r["stage"] for r in records), payload)
        now = monotonic_ns()
        elapsed = now - start
        duration = elapsed - (records[-1]["elapsed_ns"] if records else 0)
        if ledger is not None:
            ledger.append(cycle, stage, {**payload, "scope": "SYNTHETIC",
                                        "elapsed_ns": elapsed, "stage_ns": duration, "routing": routing})
        records.append({"stage": stage, "payload": payload,
                        "elapsed_ns": elapsed, "stage_ns": duration})
    phase("RECEIVE", {"scope": "SYNTHETIC"})
    phase("SEGMENT", {"roles": ("O", "A", "B")})
    emit("RAW_PRE", {"observer": observer, "actor": actor, "bridge": bridge, "previous": previous})
    prediction = brain(observer, actor, bridge, previous)
    scalar = prediction.coherence
    phase("PREDICT", {"coherence": scalar})
    phase("VERIFY", {"defined": scalar is not None, "empirical_verified": False})
    phase("SIMULATE", {"candidate": scalar})
    plan = will(prediction)
    phase("PLAN", plan)
    emit("PREDICT", {"coherence": scalar, "cognitive": phases[:6]})
    phase("OUTPUT", {"executed": False})
    emit("ACT", {"executed": False, "cognitive": phases[6:7]})
    emit("RAW_POST", {"observed": False})
    emit("DIFF", {"error": None})
    verdict = judgment(prediction)
    phase("FEEDBACK", verdict)
    emit("VERIFY", {"status": verdict["status"], "cognitive": phases[7:8]})
    phase("CONSOLIDATE", {"next_state": verdict["next_state"]})
    emit("LEARN", {**verdict, "cognitive": phases[8:9]})
    return {"scope": "SYNTHETIC", "organs": tuple(ORGANS),
            "records": records, "cognitive_phases": phases, "total_ns": monotonic_ns() - start}
