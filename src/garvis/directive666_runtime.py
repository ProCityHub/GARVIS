"""Native Genesis X synthetic heartbeat. Architect: Adrien D. Thomas.
No external actions, empirical verification or persistent RSI promotion.
"""
from .directive666_organs import ORGANS, STAGES, next_stage
from .directive666_math import coherence, next_rsi, positive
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
    emit("RAW_PRE", {"observer": observer, "actor": actor, "bridge": bridge, "previous": previous})
    scalar = coherence(observer, actor, bridge)
    emit("PREDICT", {"coherence": scalar})
    emit("ACT", {"executed": False})
    emit("RAW_POST", {"observed": False})
    emit("DIFF", {"error": None})
    emit("VERIFY", {"status": "AMBIGUOUS"})
    emit("LEARN", {"status": "AMBIGUOUS", "next_state": next_rsi(previous, scalar, verification="AMBIGUOUS")})
    return {"scope": "SYNTHETIC", "organs": tuple(ORGANS),
            "records": records, "total_ns": monotonic_ns() - start}
