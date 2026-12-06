"""Persistent heartbeat RSI boundary (Adrien D. Thomas).

Caller supplies sourced inputs; model acceptance is distinct from empirical verification.
No default initial state or synthetic measurements are substituted.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from .article_xix_math import Measurement, lattice_law, positive, rsi_transition


def freeze_math(
    previous: float | None, measurements: Mapping[str, Measurement] | None
) -> dict[str, Any]:
    if previous is not None:
        previous = positive(previous)
    if measurements is None:
        return {"previous": previous, "measurements": None, "coherence": None}
    if set(measurements) != {"observer", "actor", "bridge"}:
        raise ValueError("explicit observer, actor and bridge measurements required")
    coherence = lattice_law(
        measurements["observer"], measurements["actor"], measurements["bridge"]
    )
    return {
        "previous": previous,
        "measurements": {key: asdict(value) for key, value in measurements.items()},
        "coherence": coherence,
    }


def replay_math(
    previous: float | None, witness: Mapping[str, Any], verified: bool, *, outcome: str | None = None
) -> dict[str, Any]:
    """Recompute frozen arithmetic, never equate arithmetic with evidence."""
    if outcome not in (None, "VERIFIED", "FAILED", "AMBIGUOUS"):
        raise ValueError("unknown outcome")
    status = ("FAILED" if outcome == "FAILED" else
              "VERIFIED" if verified is True and outcome in (None, "VERIFIED") else "AMBIGUOUS")
    hold = {"previous": previous, "candidate": None, "next_state": previous,
            "verification": "FAILED" if status == "FAILED" else "AMBIGUOUS", "updated": False}
    if (previous is None or isinstance(witness.get("previous"), bool)
            or witness.get("previous") != previous):
        return hold
    raw = witness.get("measurements")
    if not isinstance(raw, dict):
        return hold
    try:
        frozen = freeze_math(previous, {k: Measurement(**v) for k, v in raw.items()})
        if frozen != dict(witness):
            return hold
        return asdict(rsi_transition(
            previous, frozen["coherence"], status
        ))
    except (TypeError, ValueError, OverflowError):
        return hold
