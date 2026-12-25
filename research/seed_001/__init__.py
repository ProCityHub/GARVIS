"""Research-only GARVIS Seed 001 (Stage 1 — Single Seed).

Runtime modules under src/ must not import this package. Canonical Lattice
Law C_t = O_t · A_t^α · B_t^β stays HYPOTHESIS_UNDER_TEST. The retracted
scalar-phi product (R-003) stays RETRACTED. Nothing here establishes
general intelligence or consciousness. PASS/FAIL apply to software tests
only.
"""

from research.seed_001.seed_001 import (
    EPS_AMB,
    EPS_VER,
    EchoMemory,
    HeartbeatResult,
    Seed,
    Seed001,
    SeedState,
    circular_phase_diff,
    classify_seed_observation,
    explicit_identity_actor_measurement,
    identity_actor,
    initialize_seed,
    predict_next,
    replay_recorded_heartbeat,
    require_positive_oab,
)

__all__ = [
    "EPS_AMB",
    "EPS_VER",
    "EchoMemory",
    "HeartbeatResult",
    "Seed",
    "Seed001",
    "SeedState",
    "circular_phase_diff",
    "classify_seed_observation",
    "explicit_identity_actor_measurement",
    "identity_actor",
    "initialize_seed",
    "predict_next",
    "replay_recorded_heartbeat",
    "require_positive_oab",
]
