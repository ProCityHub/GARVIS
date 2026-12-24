"""GARVIS native tracing ring (Ring 4) — ProCityHub / Adrien D. Thomas.

The heartbeat ledger is the trace. Append-only entries with provenance
(origin, parent ids, injected-clock timestamps), genealogy queries,
copy/echo marking, JSON export/import roundtrip, and hash-chain
integrity verification with tamper detection. Self-contained: no
vendor SDK is imported and no vendor is named; nothing is exported to
any external tracing service.

Evidence rule: copies and echoes are derived, never independent
evidence. Any entry with ``derived_from`` set — and every copy/echo
entry — carries ``independent_evidence=False``, enforced on append
and re-checked on import, so propagation of a copy can never inflate
the evidence count.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

GENESIS_HASH = "0" * 64
LEDGER_VERSION = 1
_COPY_KINDS = ("copy", "echo")

# Clock: () -> timestamp string. Injected so traces are reproducible.
Clock = Callable[[], str]


def _utc_clock() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _entry_digest(fields: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(fields).encode()).hexdigest()


@dataclass(frozen=True)
class LedgerEntry:
    """One append-only ledger entry. Frozen: history does not edit."""

    entry_id: str
    seq: int
    kind: str
    origin: str
    parent_ids: tuple[str, ...]
    derived_from: str | None
    independent_evidence: bool
    timestamp: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str

    def _hash_fields(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "origin": self.origin,
            "parent_ids": list(self.parent_ids),
            "derived_from": self.derived_from,
            "independent_evidence": self.independent_evidence,
            "timestamp": self.timestamp,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
        }

    def recompute_hash(self) -> str:
        return _entry_digest(self._hash_fields())

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            **self._hash_fields(),
            "entry_hash": self.entry_hash,
        }


class Ledger:
    """Append-only, hash-chained ledger. No update or delete API."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock: Clock = clock or _utc_clock
        self._entries: list[LedgerEntry] = []
        self._by_id: dict[str, LedgerEntry] = {}

    # -- append ------------------------------------------------------------

    def append(
        self,
        *,
        kind: str,
        origin: str,
        payload: dict[str, Any] | None = None,
        parent_ids: Iterable[str] = (),
        derived_from: str | None = None,
        independent_evidence: bool = True,
        timestamp: str | None = None,
    ) -> LedgerEntry:
        if not kind.strip():
            raise ValueError("entry kind required")
        if not origin.strip():
            raise ValueError("entry origin required (provenance)")
        parents = tuple(parent_ids)
        for parent_id in parents:
            if parent_id not in self._by_id:
                raise ValueError(f"unknown parent id: {parent_id!r}")
        if derived_from is not None and derived_from not in self._by_id:
            raise ValueError(f"unknown derived_from id: {derived_from!r}")
        # Copies/echoes are never independent evidence — enforced here,
        # whatever the caller asked for.
        if derived_from is not None or kind in _COPY_KINDS:
            independent_evidence = False
        clean_payload = copy.deepcopy(payload) if payload else {}
        try:
            _canonical(clean_payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"payload must be JSON-serializable: {exc}") from exc

        entry_timestamp = (
            timestamp if timestamp is not None else self._clock()
        )
        seq = len(self._entries)
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        fields = {
            "seq": seq,
            "kind": kind,
            "origin": origin,
            "parent_ids": list(parents),
            "derived_from": derived_from,
            "independent_evidence": independent_evidence,
            "timestamp": entry_timestamp,
            "payload": clean_payload,
            "prev_hash": prev_hash,
        }
        entry_hash = _entry_digest(fields)
        entry = LedgerEntry(
            entry_id=f"e{seq:04d}-{entry_hash[:12]}",
            seq=seq,
            kind=kind,
            origin=origin,
            parent_ids=parents,
            derived_from=derived_from,
            independent_evidence=independent_evidence,
            timestamp=entry_timestamp,
            payload=clean_payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(entry)
        self._by_id[entry.entry_id] = entry
        return entry

    def mark_copy(
        self, source_id: str, *, origin: str, kind: str = "copy",
        timestamp: str | None = None,
    ) -> LedgerEntry:
        """Record a copy/echo of an entry: derived, not independent."""
        if kind not in _COPY_KINDS:
            raise ValueError(f"copy kind must be one of {_COPY_KINDS}")
        source = self.get(source_id)
        return self.append(
            kind=kind,
            origin=origin,
            payload=copy.deepcopy(source.payload),
            parent_ids=(source_id,),
            derived_from=source_id,
            independent_evidence=False,
            timestamp=timestamp,
        )

    def mark_echo(
        self, source_id: str, *, origin: str, timestamp: str | None = None
    ) -> LedgerEntry:
        return self.mark_copy(
            source_id, origin=origin, kind="echo", timestamp=timestamp
        )

    # -- read / genealogy ----------------------------------------------------

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, entry_id: str) -> LedgerEntry:
        try:
            return self._by_id[entry_id]
        except KeyError:
            raise ValueError(f"unknown entry id: {entry_id!r}") from None

    def _lineage_ids(self, entry: LedgerEntry) -> tuple[str, ...]:
        ids = list(entry.parent_ids)
        if entry.derived_from is not None and entry.derived_from not in ids:
            ids.append(entry.derived_from)
        return tuple(ids)

    def children(self, entry_id: str) -> tuple[LedgerEntry, ...]:
        self.get(entry_id)
        return tuple(
            e for e in self._entries if entry_id in self._lineage_ids(e)
        )

    def ancestors(self, entry_id: str) -> tuple[LedgerEntry, ...]:
        """Transitive parents + derived_from chain, oldest first."""
        self.get(entry_id)
        seen: set[str] = set()
        stack = list(self._lineage_ids(self.get(entry_id)))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._lineage_ids(self.get(current)))
        return tuple(e for e in self._entries if e.entry_id in seen)

    def descendants(self, entry_id: str) -> tuple[LedgerEntry, ...]:
        """Transitive children, in ledger order."""
        self.get(entry_id)
        seen: set[str] = set()
        stack = [e.entry_id for e in self.children(entry_id)]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(e.entry_id for e in self.children(current))
        return tuple(e for e in self._entries if e.entry_id in seen)

    def roots(self) -> tuple[LedgerEntry, ...]:
        return tuple(e for e in self._entries if not self._lineage_ids(e))

    def independent_evidence_entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(e for e in self._entries if e.independent_evidence)

    def evidence_count(self) -> int:
        """Independent evidence only; copies/echoes never inflate it."""
        return len(self.independent_evidence_entries())

    # -- integrity -----------------------------------------------------------

    def verify_chain(self) -> bool:
        ok, _errors = self.verify()
        return ok

    def verify(self) -> tuple[bool, list[str]]:
        """Recompute every hash and link; report each break found."""
        errors: list[str] = []
        prev_hash = GENESIS_HASH
        for expected_seq, entry in enumerate(self._entries):
            if entry.seq != expected_seq:
                errors.append(
                    f"{entry.entry_id}: seq {entry.seq} != {expected_seq}"
                )
            if entry.prev_hash != prev_hash:
                errors.append(f"{entry.entry_id}: prev_hash link broken")
            if entry.recompute_hash() != entry.entry_hash:
                errors.append(f"{entry.entry_id}: entry_hash mismatch (tamper)")
            if entry.entry_id != f"e{entry.seq:04d}-{entry.entry_hash[:12]}":
                errors.append(f"{entry.entry_id}: entry_id mismatch")
            if (
                entry.derived_from is not None or entry.kind in _COPY_KINDS
            ) and entry.independent_evidence:
                errors.append(
                    f"{entry.entry_id}: copy/echo marked independent evidence"
                )
            prev_hash = entry.entry_hash
        return (not errors, errors)

    # -- JSON export / import ------------------------------------------------

    def export_json(self) -> str:
        return json.dumps(
            {
                "version": LEDGER_VERSION,
                "entries": [e.to_dict() for e in self._entries],
            },
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def import_json(cls, text: str, clock: Clock | None = None) -> Ledger:
        """Rebuild a ledger from export; tampered chains are rejected."""
        data = json.loads(text)
        if not isinstance(data, dict) or data.get("version") != LEDGER_VERSION:
            raise ValueError("unsupported ledger export version")
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("ledger export missing entries list")
        ledger = cls(clock=clock)
        for raw in raw_entries:
            entry = LedgerEntry(
                entry_id=raw["entry_id"],
                seq=raw["seq"],
                kind=raw["kind"],
                origin=raw["origin"],
                parent_ids=tuple(raw["parent_ids"]),
                derived_from=raw["derived_from"],
                independent_evidence=bool(raw["independent_evidence"]),
                timestamp=raw["timestamp"],
                payload=copy.deepcopy(raw["payload"]),
                prev_hash=raw["prev_hash"],
                entry_hash=raw["entry_hash"],
            )
            ledger._entries.append(entry)
            if entry.entry_id in ledger._by_id:
                raise ValueError(f"duplicate entry id: {entry.entry_id!r}")
            ledger._by_id[entry.entry_id] = entry
        # Provenance must resolve inside the imported ledger.
        for entry in ledger._entries:
            for ref in ledger._lineage_ids(entry):
                if ref not in ledger._by_id:
                    raise ValueError(f"{entry.entry_id}: unknown lineage {ref!r}")
        ok, errors = ledger.verify()
        if not ok:
            raise ValueError(f"ledger integrity check failed: {errors}")
        return ledger
