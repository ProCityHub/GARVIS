"""One-record evidence-to-memory propagation trace using canonical GARVIS interfaces.

This is an in-memory integration trace, not a replacement for persistent payload
filing. MMARecordIndex owns exact (ID, V) addressing; research_routing owns the
non-destructive redirection lifecycle. Raw payload persistence remains separate.

Filing is atomic with respect to concurrent readers and writers of one trace
instance: a single lock serializes file/retrieve/addresses, and the index add
is the commit point, performed before the evidence/route maps are published.
If the index add raises, no map entry is left behind, so a failed filing can
be retried and never leaves orphaned evidence that a later filing overwrites.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from types import MappingProxyType

from garvis.mma_records import UNKNOWN, MMARecord, MMARecordIndex, make_record, verify_integrity
from garvis.research_routing import (
    ResearchRecord,
    RoutingStatus,
    ValidationFamily,
    ValidationResult,
    complete_redirection,
    validate_research_record,
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PropagationEvidence:
    """Frozen evidence captured around one filing operation."""

    ID: str
    V: int
    source: str
    RAW_PRE: bytes
    PREDICT: bytes
    RAW_POST: bytes
    DIFF: tuple[str, ...]
    CONTRADICTION: str
    destination: str

    def __post_init__(self) -> None:
        if not isinstance(self.ID, str) or not self.ID:
            raise ValueError("ID must be a non-empty string")
        if isinstance(self.V, bool) or not isinstance(self.V, int) or self.V < 1:
            raise ValueError("V must be a positive integer")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a non-empty string")
        for name in ("RAW_PRE", "PREDICT", "RAW_POST"):
            if not isinstance(getattr(self, name), bytes) or not getattr(self, name):
                raise ValueError(f"{name} must be non-empty bytes")
        if (
            not isinstance(self.DIFF, tuple)
            or not self.DIFF
            or any(not isinstance(item, str) or not item for item in self.DIFF)
        ):
            raise ValueError("DIFF must be a non-empty tuple of non-empty strings")
        if not isinstance(self.CONTRADICTION, str) or not self.CONTRADICTION:
            raise ValueError("CONTRADICTION must be a non-empty string")
        if not isinstance(self.destination, str) or not self.destination:
            raise ValueError("destination must be a non-empty string")


@dataclass(frozen=True)
class EvidenceReceipt:
    record: MMARecord
    evidence: PropagationEvidence
    redirection: ResearchRecord
    raw_sha256: str
    exact_byte_match: bool


class EvidenceMemoryTrace:
    """File one frozen evidence record, then retrieve it by exact address."""

    def __init__(self) -> None:
        self._index = MMARecordIndex()
        self._evidence: dict[tuple[str, int], PropagationEvidence] = {}
        self._routes: dict[tuple[str, int], ResearchRecord] = {}
        self._lock = threading.RLock()

    def file(self, evidence: PropagationEvidence) -> MMARecord:
        with self._lock:
            return self._file_locked(evidence)

    def _file_locked(self, evidence: PropagationEvidence) -> MMARecord:
        if not isinstance(evidence, PropagationEvidence):
            raise TypeError("evidence must be PropagationEvidence")
        address = (evidence.ID, evidence.V)
        if address in self._evidence:
            raise ValueError(f"evidence address already exists: {address!r}")
        provenance = MappingProxyType(
            {
                "source": evidence.source,
                "raw_pre_sha256": _sha256(evidence.RAW_PRE),
                "prediction_sha256": _sha256(evidence.PREDICT),
                "raw_post_sha256": _sha256(evidence.RAW_POST),
                "prediction_frozen": "PREDICTION_FROZEN=true",
                "diff": " | ".join(evidence.DIFF),
                "contradiction": evidence.CONTRADICTION,
            }
        )
        record = make_record(
            evidence.ID,
            evidence.V,
            provenance,
            evidence.RAW_POST.decode("utf-8"),
            # No explicit validation family applies to this evidence trace;
            # make_record defaults C to 1 when family is None.
            family=None,
            D=0.0,
        )
        route = validate_research_record(
            ResearchRecord(
                id=evidence.ID,
                kind="propagation_evidence",
                validation=ValidationResult(
                    family=ValidationFamily.BINARY64_BOUNDARY,
                    passed=True,
                    detail="frozen prediction and raw post preserved",
                ),
                provenance=provenance,
                payload=evidence.RAW_POST,
            ),
            evidence.destination,
            reason="filed evidence destination",
        )
        route = complete_redirection(route)
        if (
            route.redirection is None
            or route.redirection.status is not RoutingStatus.COMPLETED
        ):
            raise RuntimeError("evidence redirection did not complete")
        # Commit point: index first. If this raises, nothing has been
        # published, so the filing is all-or-nothing and safely retryable.
        # The maps are published before the lock is released, so no reader
        # can observe a partially filed record.
        self._index.add(record)
        self._evidence[address] = evidence
        self._routes[address] = route
        return record

    def retrieve(self, ID: str, V: int) -> EvidenceReceipt | object:
        with self._lock:
            return self._retrieve_locked(ID, V)

    def _retrieve_locked(self, ID: str, V: int) -> EvidenceReceipt | object:
        record = self._index.get(ID, V)
        if record is UNKNOWN:
            return UNKNOWN
        address = (ID, V)
        evidence = self._evidence.get(address)
        route = self._routes.get(address)
        if evidence is None or route is None:
            return UNKNOWN
        raw = evidence.RAW_POST
        integrity = verify_integrity(record)
        digest_matches = _sha256(raw) == record.P["raw_post_sha256"]
        exact = (
            integrity.ok
            and digest_matches
            and raw.decode("utf-8") == record.CONTENT
        )
        return EvidenceReceipt(
            record=record,
            evidence=evidence,
            redirection=route,
            raw_sha256=_sha256(raw),
            exact_byte_match=exact,
        )

    def addresses(self) -> tuple[tuple[str, int], ...]:
        with self._lock:
            return tuple(sorted(self._evidence))


__all__ = [
    "UNKNOWN",
    "EvidenceMemoryTrace",
    "EvidenceReceipt",
    "PropagationEvidence",
    "RoutingStatus",
]
