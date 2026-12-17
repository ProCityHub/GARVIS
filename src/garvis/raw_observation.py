"""Raw observer, actor, bridge, and phase stored beside scalar C.

Article XIX leaves C undefined when an input is missing, zero, negative,
or nonfinite. Nothing here substitutes an epsilon or applies an RSI update.
The journal heuristic in ``lattice_body.scoring`` stays a separate score.
"""

from __future__ import annotations

import math
from typing import Mapping

from garvis.article_xix_math import Measurement, lattice_law

UNAVAILABLE = "unavailable"


def encode_raw_scalar(value: object) -> object:
    """Keep a supplied number, including zero and signed error, in a JSON value.

    Nonfinite inputs become explicit tokens so a later reader can tell
    ``nan``, ``inf``, and ``-inf`` apart. Signed zero is kept as ``-0``.
    """

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return {"invalid_type": type(value).__name__}
    if isinstance(value, int):
        return value
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0.0 else "-inf"
    if number == 0.0 and math.copysign(1.0, number) < 0.0:
        return "-0"
    return number


def _finite_float(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None
    return number


def positive_domain_c(
    observer: object,
    actor: object,
    bridge: object,
    *,
    source: str,
    source_time: str,
    scale: str,
) -> float | None:
    """Return canonical C, or None when any input is outside the positive domain.

    The arithmetic is ``article_xix_math.lattice_law``. This function does not
    restate the formula and does not replace a rejected input with a floor.
    """

    observed = _finite_float(observer)
    acted = _finite_float(actor)
    linked = _finite_float(bridge)
    if observed is None or acted is None or linked is None:
        return None
    try:
        return lattice_law(
            Measurement(observed, "observer", scale, source, source_time),
            Measurement(acted, "actor", scale, source, source_time),
            Measurement(linked, "bridge", scale, source, source_time),
        )
    except (TypeError, ValueError, OverflowError):
        return None


def raw_observation(
    observer: object,
    actor: object,
    bridge: object,
    *,
    phase: object = None,
    phase_unit: str = UNAVAILABLE,
    units: str = UNAVAILABLE,
    source: str,
    source_time: str | None,
) -> dict[str, object]:
    """Record the supplied inputs and phase, with C defined only on that domain."""

    stamped = source_time.strip() if isinstance(source_time, str) and source_time.strip() else UNAVAILABLE
    scale = units.strip() if isinstance(units, str) and units.strip() else UNAVAILABLE
    defined = positive_domain_c(
        observer,
        actor,
        bridge,
        source=source,
        source_time=stamped,
        scale=scale,
    )
    status = "defined" if isinstance(defined, float) and math.isfinite(defined) else "undefined"
    return {
        "raw_o": encode_raw_scalar(observer),
        "raw_a": encode_raw_scalar(actor),
        "raw_b": encode_raw_scalar(bridge),
        "phase": encode_raw_scalar(phase),
        "phase_unit": phase_unit.strip() if isinstance(phase_unit, str) and phase_unit.strip() else UNAVAILABLE,
        "units": scale,
        "source": source,
        "source_time": stamped,
        "positive_domain_c": defined if status == "defined" else None,
        "positive_domain_c_status": status,
    }


def raw_observation_from_measurements(
    measurements: Mapping[str, Measurement] | None,
    *,
    phase: object = None,
    phase_unit: str = UNAVAILABLE,
    source: str,
    source_time: str | None = None,
) -> dict[str, object]:
    """Project sourced measurements into a raw observation, or record them missing."""

    if not measurements:
        return raw_observation(
            None,
            None,
            None,
            phase=phase,
            phase_unit=phase_unit,
            units=UNAVAILABLE,
            source=source,
            source_time=source_time,
        )
    observer = measurements["observer"]
    actor = measurements["actor"]
    bridge = measurements["bridge"]
    return raw_observation(
        observer.value,
        actor.value,
        bridge.value,
        phase=phase,
        phase_unit=phase_unit,
        units=observer.scale,
        source=source,
        source_time=source_time or observer.observed_at,
    )
