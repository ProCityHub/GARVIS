"""Lattice cycle scores.

The journal score calls ``hypercube_brain.core.coherence`` and does not
redefine the product. Outside the positive domain that wrapper is
undefined; this module keeps the historical journal zero for that case.
Positive-domain C is stored separately and stays undefined there.

    C = O^1 * A^(1/phi) * B^(1/phi^2)

The half-exponent control is reported beside it and is not a replacement:

    C_unif = O * A^(1/2) * B^(1/2)

Both are a heuristic (``HYPOTHESIS_UNDER_TEST``). Neither overrides Law 0.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from garvis.claim_status import ClaimStatus
from garvis.raw_observation import raw_observation
from hypercube_brain.core import coherence as coherence

from .shapes import journal_target

FORMULA = "C = O^1 * A^(1/phi) * B^(1/phi^2)"
CONTROL_FORMULA = "C_unif = O * A^(1/2) * B^(1/2)"
HYPOTHESIS = ClaimStatus.HYPOTHESIS_UNDER_TEST.value

_STATE_BY_BITS = {
    "000": "DORMANT",
    "001": "PARTIAL",
    "010": "PARTIAL",
    "011": "PARTIAL",
    "100": "PARTIAL",
    "101": "PARTIAL",
    "110": "FRAGMENTED",
    "111": "INTEGRATED",
}


def _finite01(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    if number < 0.0:
        return 0.0
    if number > 1.0:
        return 1.0
    return number


def _heuristic_axis(value: object) -> float:
    """Clamp a journal axis for the normalized score. The raw value is kept apart."""

    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return _finite01(float(value))


def c_unif(observer: float, actor: float, background: float) -> float:
    """Half-exponent control. Inputs are clamped to [0, 1]."""

    observed = _finite01(observer)
    acted = _finite01(actor)
    linked = _finite01(background)
    score = observed * (acted ** 0.5) * (linked ** 0.5)
    return _finite01(score)


@dataclass(frozen=True)
class ScoreReport:
    o: float
    a: float
    b: float
    c: float
    c_unif: float
    stabilized_c: float
    bit_code: str
    bit_label: str
    state: str
    integrated: bool
    any_axis_below_0_3: bool
    phi_changes_decision: bool
    raw_o: object = None
    raw_a: object = None
    raw_b: object = None
    phase: object = None
    phase_unit: str = "unavailable"
    raw_units: str = "journal_fraction"
    positive_domain_c: float | None = None
    positive_domain_c_status: str = "undefined"
    formula: str = FORMULA
    control_formula: str = CONTROL_FORMULA
    hypothesis: str = HYPOTHESIS

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _bits(observed: float, acted: float, linked: float) -> str:
    return (
        ("1" if observed >= 0.5 else "0")
        + ("1" if acted >= 0.5 else "0")
        + ("1" if linked >= 0.5 else "0")
    )


def score_axes(
    observer: object,
    actor: object,
    background: object,
    *,
    law_zero_ok: bool = True,
    phase: object = None,
    phase_unit: str = "unavailable",
    units: str = "journal_fraction",
    source_time: str | None = None,
) -> ScoreReport:
    """Score one batch and name the state Law 0 still permits.

    ``o``, ``a``, ``b``, and ``c`` remain the normalized journal heuristic.
    The raw inputs, including real zeros and signed errors, are stored beside
    them. Positive-domain C is undefined when an input is missing, zero,
    negative, or nonfinite. Phase is stored so opposite phases with the same
    intensities stay distinguishable.
    """

    observed = _heuristic_axis(observer)
    acted = _heuristic_axis(actor)
    linked = _heuristic_axis(background)
    # Journal axes are already clamped. Undefined canonical C (a zero factor)
    # stays the historical journal zero. That zero is not Article XIX C.
    defined_c = coherence(observed, acted, linked)
    canonical = 0.0 if defined_c is None else defined_c
    control = c_unif(observed, acted, linked)
    bit_code = _bits(observed, acted, linked)
    bit_label = _STATE_BY_BITS[bit_code]
    below = observed < 0.3 or acted < 0.3 or linked < 0.3
    scalar_split = (canonical >= 0.5) != (control >= 0.5)

    if not law_zero_ok:
        state = "NOT_INTEGRATED"
        stabilized = 0.0
        integrated = False
    elif below:
        state = "FRAGMENTED"
        stabilized = 0.0
        integrated = False
    else:
        state = bit_label
        stabilized = canonical
        integrated = state == "INTEGRATED"

    raw = raw_observation(
        observer,
        actor,
        background,
        phase=phase,
        phase_unit=phase_unit,
        units=units,
        source="lattice_body.scoring",
        source_time=source_time,
    )
    defined = raw["positive_domain_c"]
    return ScoreReport(
        o=observed,
        a=acted,
        b=linked,
        c=canonical,
        c_unif=control,
        stabilized_c=stabilized,
        bit_code=bit_code,
        bit_label=bit_label,
        state=state,
        integrated=integrated,
        any_axis_below_0_3=below,
        phi_changes_decision=scalar_split,
        raw_o=raw["raw_o"],
        raw_a=raw["raw_a"],
        raw_b=raw["raw_b"],
        phase=raw["phase"],
        phase_unit=str(raw["phase_unit"]),
        raw_units=str(raw["units"]),
        positive_domain_c=defined if isinstance(defined, float) else None,
        positive_domain_c_status=str(raw["positive_domain_c_status"]),
    )


def axes_from_items(items: list[dict[str, object]]) -> tuple[float, float, float]:
    """Journal axes: evidence opened, verified after a check, linkage."""

    if not items:
        return 0.0, 0.0, 0.0
    total = float(len(items))
    opened = sum(1 for item in items if item.get("evidence_opened") is True)
    verified = sum(1 for item in items if item.get("verified") is True)
    linked = sum(
        1
        for item in items
        if item.get("refs") or journal_target(item)
    )
    return opened / total, verified / total, linked / total
