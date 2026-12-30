"""D040 bottom-up reference implementation.

Reference layer only, not canonical policy. Adrien D. Thomas is sole
final authority. Math checkpoint remains PARTIAL: algebra identities are
proven/tested here; O/A/B/C units and empirical advantage are UNKNOWN /
NOT_SUPPORTED and nothing in this module claims otherwise.

Layers are named so semantics never collide:
  canonical_c_positive      finite strictly positive domain, raises
  canonical_c_zero_extension nonnegative domain, zero -> 0.0 (convention)
  stabilized_c              AGI-style clamp/threshold layer, NOT canonical
  visibility_*              discriminator, NOT C (boundary convention)
  rsi_update                verified-heartbeat gate, log-domain stable
  brain_socket_think        body socket contract, NOT_IMPLEMENTED absent
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

# Step 1 - constants
PHI = (1.0 + math.sqrt(5.0)) / 2.0
ALPHA = 1.0 / PHI
BETA = 1.0 / (PHI * PHI)


class DomainError(ValueError):
    """Input outside the named layer's mathematical domain."""


def _finite_number(name: str, x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise DomainError(f"{name} must be a real number, got {type(x).__name__}")
    x = float(x)
    if not math.isfinite(x):
        raise DomainError(f"{name} must be finite, got {x!r}")
    return x


def _positive(name: str, x: float) -> float:
    x = _finite_number(name, x)
    if x <= 0.0:
        raise DomainError(f"{name} must be strictly positive, got {x!r}")
    return x


def _nonnegative(name: str, x: float) -> float:
    x = _finite_number(name, x)
    if x < 0.0:
        raise DomainError(f"{name} must be nonnegative, got {x!r}")
    return x


def _exp_checked(log_value: float, what: str) -> float:
    try:
        result = math.exp(log_value)
    except OverflowError as exc:
        raise OverflowError(f"{what} overflows float range") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise OverflowError(f"{what} is not a finite positive float")
    return result


# Steps 2-4,7 - canonical C, identities, domain, invalid, degree/ratio
def canonical_c_positive(o: float, a: float, b: float) -> float:
    """C = O * A^alpha * B^beta, finite strictly positive inputs only.

    Log-domain evaluation for numerical stability. Invalid inputs raise
    DomainError (GARVIS semantics). Other repos' None/null/0 semantics are
    separate named layers below, never silently substituted.
    Homogeneous degree 2 jointly (1+alpha+beta); degree 1 in (A,B) jointly.
    """
    o, a, b = _positive("O", o), _positive("A", a), _positive("B", b)
    return _exp_checked(math.log(o) + ALPHA * math.log(a) + BETA * math.log(b), "C")


def canonical_c_zero_extension(o: float, a: float, b: float) -> float:
    """procityhub-style boundary convention: nonnegative, any zero -> 0.0.

    This is a convention extending C to the boundary, not derived
    canonical math on the positive domain. Negative/nonfinite still raise.
    """
    o, a, b = _nonnegative("O", o), _nonnegative("A", a), _nonnegative("B", b)
    if o == 0.0 or a == 0.0 or b == 0.0:
        return 0.0
    return canonical_c_positive(o, a, b)


def canonical_c_or_none(o: float, a: float, b: float) -> float | None:
    """hypercubeheartbeat-style semantics: None outside positive domain."""
    try:
        return canonical_c_positive(o, a, b)
    except DomainError:
        return None


def stabilized_c(o: float, a: float, b: float, tau: float = 0.3) -> float:
    """AGI-style stabilized layer: clamp axes to [0,1], 0 below tau.

    NOT canonical C. Discontinuous at tau by construction (equal axes:
    0 just below 0.3, 0.09 at 0.3); that discontinuity must stay named.
    Nonfinite inputs raise; finite out-of-range inputs clamp.
    """
    tau = _finite_number("tau", tau)
    if not 0.0 < tau <= 1.0:
        raise DomainError(f"tau must be in (0,1], got {tau!r}")
    axes: list[float] = []
    for n, x in (("O", o), ("A", a), ("B", b)):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise DomainError(f"{n} must be a real number, got {type(x).__name__}")
        if isinstance(x, float) and not math.isfinite(x):
            raise DomainError(f"{n} must be finite, got {x!r}")
        axes.append(1.0 if x >= 1 else 0.0 if x <= 0 else float(x))
    if any(x < tau for x in axes):
        return 0.0
    return canonical_c_positive(*axes)


def visibility_boundary(o: float, a: float, b: float) -> float:
    """Boundary convention record only: zero axis -> 0.0 visibility.

    At A=B=0 the algebraic visibility ratio is 0/0 undefined; returning
    0.0 is an explicit convention (procityhub), not a derivation.
    Full V_QM/V_phi formulas are discriminator-layer, not reproduced as
    canonical here; see step docs. O must lie in [0,1] for that layer.
    """
    o = _finite_number("O", o)
    if not 0.0 <= o <= 1.0:
        raise DomainError(f"visibility O must be in [0,1], got {o!r}")
    a, b = _nonnegative("A", a), _nonnegative("B", b)
    if o == 0.0 or a == 0.0 or b == 0.0:
        return 0.0
    raise DomainError("positive visibility requires discriminator formula layer")


# Step 5 - stable RSI, verified gate
def rsi_update(r: float, c: float, *, verified: bool) -> float | int:
    """R' = R^beta * C^alpha only after verified contradiction-free
    heartbeat; otherwise R' = R exactly (failed/ambiguous freezes).
    Log-domain: stable for very large/small positive R and C.
    """
    if not verified:
        if isinstance(r, bool) or not isinstance(r, (int, float)):
            raise DomainError(f"R must be a real number, got {type(r).__name__}")
        if isinstance(r, float) and not math.isfinite(r):
            raise DomainError(f"R must be finite, got {r!r}")
        if r <= 0:
            raise DomainError(f"R must be strictly positive, got {r!r}")
        return r
    r = _positive("R", r)
    c = _positive("C", c)
    return _exp_checked(BETA * math.log(r) + ALPHA * math.log(c), "R'")


# Steps 6,8 - adapter / brain socket contract
class BrainOutcome(Enum):
    OK = "OK"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    REFUSED = "REFUSED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class BrainEnvelope:
    requested_capability: str
    input_sha256: str
    destination: str


@dataclass(frozen=True)
class BrainResult:
    outcome: BrainOutcome
    brain: str
    output: object | None
    provenance: str


# Capability -> owner. Absent/unknown never fabricates cognition.
CAPABILITY_TABLE: dict[str, str] = {
    "genesis_x_discriminator": "procityhub/genesis-x/brain.py (separate, not plugged in)",
    "garvis_governed_reasoning": "NOT_IMPLEMENTED",
    "qwen_math_prover": "NOT_IMPLEMENTED",
}


def brain_socket_think(envelope: BrainEnvelope) -> BrainResult:
    """Body socket contract mirroring measured brainAdapter.js state:
    brain ABSENT -> NOT_IMPLEMENTED, output None. Unknown capability
    REFUSED. No canned cognition, no authority inherited."""
    if not envelope.requested_capability:
        return BrainResult(
            BrainOutcome.REFUSED, "ABSENT", None, "empty capability refused"
        )
    if envelope.requested_capability not in CAPABILITY_TABLE:
        return BrainResult(
            BrainOutcome.REFUSED, "ABSENT", None, "unknown capability refused"
        )
    return BrainResult(
        BrainOutcome.NOT_IMPLEMENTED,
        "ABSENT",
        None,
        f"owner={CAPABILITY_TABLE[envelope.requested_capability]}; "
        "socket not plugged in",
    )
