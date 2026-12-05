"""memoryHints retrieval.

Providers return at most four hints. Empty fields are omitted from the body
record. The contract document always carries an evidence list. A contradicted
memory is not re-served as verified.

``MemoriSdkHintProvider`` calls ``python -m memori.lattice.hints`` only when a
command or ``MEMORI_REPO`` is configured. Otherwise the result is
``unavailable`` and the hint list is empty. It does not invent hints and it
does not open a network connection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from garvis.lattice_contract import validate_memory_hint

from .cli_process import memori_db, parse_json_document, resolve_memori_command, run_process
from .redact import redact_text
from .shapes import evidence_items

MAX_HINTS = 4
HINT_WEIGHT = 0.05
HINT_CAP = 0.20


@dataclass(frozen=True)
class MemoryHint:
    text: str
    evidence: str | tuple[str, ...] | list[str] | None = None
    verified: bool | None = None
    source_id: str | None = None
    refs: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        if self.text:
            payload["text"] = self.text
        evidence = self.evidence_list()
        if evidence:
            payload["evidence"] = evidence
        if self.verified is not None:
            payload["verified"] = self.verified
        if self.source_id:
            payload["source_id"] = self.source_id
        if self.refs:
            payload["refs"] = list(self.refs)
        return payload

    def evidence_list(self) -> list[str]:
        return evidence_items(self.evidence)

    def as_contract(self) -> dict[str, object]:
        """Memory-hint document. Verified is false when evidence is empty."""

        evidence = self.evidence_list()
        text = self.text if len(self.text) <= 280 else self.text[:280].rstrip()
        return {
            "text": text,
            "evidence": evidence,
            "verified": bool(self.verified) and bool(evidence),
            "source_id": self.source_id or "",
            "refs": [ref for ref in self.refs if ref],
        }


@dataclass(frozen=True)
class StoredMemory:
    text: str
    evidence: str | None = None
    verified: bool | None = None
    source_id: str | None = None
    refs: tuple[str, ...] = ()
    contradicted: bool = False


def hint_contribution(hints: list[dict[str, object]]) -> float:
    """Bridge credit: 0.05 per non-empty hint, cap 0.20. Echo is not stamped."""

    nonempty = sum(1 for hint in hints if str(hint.get("text") or "").strip())
    return min(HINT_CAP, HINT_WEIGHT * nonempty)


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}


class InMemoryHintProvider:
    """Fixture store. Ranking is token overlap, not a phi score."""

    def __init__(self, memories: list[StoredMemory] | tuple[StoredMemory, ...] = ()):
        self.memories = list(memories)
        self.last_withheld = 0
        self.network_calls = 0

    def retrieve(self, query: str, *, max_hints: int = MAX_HINTS) -> list[MemoryHint]:
        limit = max(0, min(MAX_HINTS, int(max_hints)))
        query_tokens = _tokens(query)
        ranked: list[tuple[int, str, StoredMemory]] = []
        withheld = 0
        for memory in self.memories:
            if memory.contradicted:
                withheld += 1
                continue
            overlap = len(query_tokens & _tokens(memory.text))
            if overlap <= 0:
                continue
            ranked.append((overlap, memory.source_id or "", memory))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        self.last_withheld = withheld
        if limit == 0:
            return []
        hints: list[MemoryHint] = []
        for _overlap, _source, memory in ranked:
            text = redact_text(memory.text).strip()
            if not text:
                continue
            evidence_text = evidence_items(memory.evidence)
            evidence = (
                tuple(item for item in (redact_text(value).strip() for value in evidence_text) if item)
                or None
            )
            hints.append(
                MemoryHint(
                    text=text,
                    evidence=evidence or None,
                    verified=memory.verified,
                    source_id=memory.source_id,
                    refs=memory.refs,
                )
            )
            if len(hints) >= limit:
                break
        return hints


def _hint_from_cli(item: object) -> MemoryHint | None:
    """Read one CLI object, including a legacy string ``evidence`` field."""

    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
        return None
    text = redact_text(item["text"]).strip()
    if not text:
        return None
    if len(text) > 280:
        text = text[:280].rstrip()
    evidence = tuple(
        cleaned
        for cleaned in (redact_text(value).strip() for value in evidence_items(item.get("evidence")))
        if cleaned
    )
    verified = item.get("verified") is True and bool(evidence)
    source = item.get("source_id")
    source_id = redact_text(source).strip() if isinstance(source, str) else ""
    refs = tuple(
        cleaned
        for cleaned in (redact_text(value).strip() for value in evidence_items(item.get("refs")))
        if cleaned
    )
    hint = MemoryHint(
        text=text,
        evidence=evidence or None,
        verified=verified,
        source_id=source_id or None,
        refs=refs,
    )
    if validate_memory_hint(hint.as_contract()):
        return None
    return hint


class MemoriSdkHintProvider:
    """Call ``python -m memori.lattice.hints --query --db --k 4 --json``.

    With no command configured, ``retrieve`` returns no hints and reports
    ``unavailable``. It does not import the Memori package and it does not
    open a network connection.
    """

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        db: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.command = command
        self.db = db
        self.timeout = timeout
        self.last_withheld = 0
        self.network_calls = 0
        self.sdk_calls = 0
        self.status = "unavailable"
        self.status_reason = "not-connected"

    def retrieve(self, query: str, *, max_hints: int = MAX_HINTS) -> list[MemoryHint]:
        limit = max(0, min(MAX_HINTS, int(max_hints)))
        spec, reason = resolve_memori_command(self.command, timeout_override=self.timeout)
        if spec is None:
            self.status = "unavailable"
            self.status_reason = reason or "not-connected"
            self.last_withheld = 0
            return []
        if limit == 0:
            self.status = "ok"
            self.status_reason = "ok"
            self.last_withheld = 0
            return []
        extra = ["--query", query, "--k", str(limit), "--json"]
        database = memori_db(self.db)
        if database:
            extra.extend(["--db", database])
        self.sdk_calls += 1
        finished = run_process(spec, extra)
        status, payload, detail = parse_json_document(finished, accept_codes=frozenset({0}))
        if status != "ok" or not isinstance(payload, list):
            self.status = "unavailable"
            self.status_reason = detail or "unavailable"
            self.last_withheld = 0
            return []
        hints: list[MemoryHint] = []
        invalid = 0
        for item in payload:
            hint = _hint_from_cli(item)
            if hint is None:
                invalid += 1
                continue
            hints.append(hint)
            if len(hints) >= limit:
                break
        if invalid and not hints:
            self.status = "unavailable"
            self.status_reason = "hint payload did not match the memory-hint contract"
            return []
        self.status = "ok"
        self.status_reason = "ok" if not invalid else f"dropped {invalid} invalid hint(s)"
        self.last_withheld = 0
        return hints
