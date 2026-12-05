"""Score one cycle by calling the AGI bridge CLI.

The bridge axes are recorded as the CLI printed them. They are not copied
over the body's journal fractions: those two uses of A are different
measurements. Positive-domain C is undefined when an input is missing, zero,
negative, or nonfinite. This module does not apply an RSI transition.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Sequence

from garvis.article_xix_math import positive
from garvis.lattice_contract import validate_bridge_cycle, validate_bridge_hints

from .cli_process import CommandSpec, loads_json_or_none, run_process
from .memory_hints import MemoryHint

_UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class BridgeOutcome:
    status: str
    reason: str
    echo: bool | None
    cycle: dict[str, object] | None
    positive_domain_c: float | None


def positive_domain_c(document: object) -> float | None:
    """Return the bridge-reported C when every input is positive and finite.

    Zero, negative, missing, and nonfinite inputs leave C undefined. No
    epsilon is written in their place, and the value is not recomputed.
    """

    if not isinstance(document, dict):
        return None
    try:
        positive(document["O"])
        positive(document["A"])
        positive(document["B"])
        reported = positive(document["C"])
    except (KeyError, TypeError, ValueError):
        return None
    return reported


def _unavailable(reason: str) -> BridgeOutcome:
    return BridgeOutcome(_UNAVAILABLE, reason, None, None, None)


def score_bridge(
    objective: str,
    hints: Sequence[MemoryHint],
    spec: CommandSpec | None,
    *,
    reason: str = "not-connected",
) -> BridgeOutcome:
    """Call ``lattice:cycle --hints-json --json`` when ``spec`` is set."""

    if spec is None:
        return _unavailable(reason or "not-connected")
    documents: list[dict[str, object]] = []
    for hint in list(hints)[:4]:
        convert = getattr(hint, "as_contract", None)
        if not callable(convert):
            return _unavailable("hints do not match the memory-hint contract")
        document = convert()
        if not isinstance(document, dict):
            return _unavailable("hints do not match the memory-hint contract")
        documents.append(document)
    if validate_bridge_hints(documents):
        return _unavailable("hints do not match the memory-hint contract")

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="lattice-hints-",
        suffix=".json",
        delete=False,
    )
    path = handle.name
    try:
        json.dump(documents, handle)
        handle.close()
        finished = run_process(
            spec,
            ("--hints-json", path, "--json", objective),
        )
    finally:
        handle.close()
        try:
            os.unlink(path)
        except OSError:
            pass
    if finished.reason:
        return _unavailable(finished.reason)
    payload = loads_json_or_none(finished.stdout)
    if not isinstance(payload, dict) or validate_bridge_cycle(payload):
        return _unavailable("bridge output does not match the contract")
    evidence = payload.get("evidence")
    if not isinstance(evidence, dict):
        return _unavailable("bridge output does not match the contract")
    echo = evidence.get("echoLinkedToPriorMemory")
    if not isinstance(echo, bool):
        return _unavailable("bridge output does not match the contract")
    return BridgeOutcome(
        status="scored",
        reason="ok",
        echo=echo,
        cycle=payload,
        positive_domain_c=positive_domain_c(payload),
    )
