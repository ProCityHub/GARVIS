"""Shared readings for hint and journal documents.

Evidence may arrive as one string or as a list of strings. A handoff target
may arrive as ``to`` or as the older ``handoff_to``. Readers accept both.
Writers emit the list and ``to``.
"""

from __future__ import annotations

import math
from typing import Mapping

from garvis.lattice_contract import validate_journal_entry


def evidence_items(value: object) -> list[str]:
    """Return evidence pointers from a string, a list, or nothing."""

    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        items: list[str] = []
        for item in value:
            if isinstance(item, str):
                text = item.strip()
                if text and text not in items:
                    items.append(text)
        return items
    return []


def journal_target(item: Mapping[str, object]) -> str | None:
    """Read the handoff target from ``to`` or the older ``handoff_to``."""

    for key in ("to", "handoff_to"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _confidence_ok(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    return 0.0 <= float(value) <= 1.0


def export_journal_entry(
    item: Mapping[str, object],
    *,
    entry_id: str,
    ts: str,
    agent: str,
    cycle: int,
    confidence: float | None,
) -> dict[str, object] | None:
    """Map one body item onto a journal-entry document.

    ``confidence`` is required from the caller. This function does not invent
    one, and it returns None when the document would not match the schema.
    """

    if confidence is None or not _confidence_ok(confidence):
        return None
    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
        return None
    text = item.get("text")
    kind = item.get("kind")
    verified = item.get("verified")
    if not isinstance(text, str) or not isinstance(kind, str) or not kind.strip():
        return None
    if not isinstance(verified, bool):
        return None
    document: dict[str, object] = {
        "id": entry_id,
        "ts": ts,
        "agent": agent,
        "cycle": cycle,
        "kind": kind,
        "text": text,
        "evidence": evidence_items(item.get("evidence")),
        "refs": evidence_items(item.get("refs")),
        "verified": verified,
        "confidence": float(confidence),
    }
    target = journal_target(item)
    if target is not None:
        document["to"] = target
    if validate_journal_entry(document):
        return None
    return document
