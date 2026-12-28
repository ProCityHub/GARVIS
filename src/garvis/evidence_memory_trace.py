"""One-record evidence-to-memory propagation trace using canonical GARVIS interfaces.

This is an in-memory integration trace, not a replacement for persistent payload
filing. MMARecordIndex owns exact (ID, V) addressing; research_routing owns the
non-destructive redirection lifecycle. Raw payload persistence remains separate.

Filing is atomic for concurrent readers/writers of one trace instance: one lock
serializes file/retrieve/addresses; maps publish under the lock and roll
back if the index commit fails before the record is stored; that failure
leaves no map entry and is safely retryable. If the index stored the
record and then raised, the maps are retained so the address stays
retrievable: callers must check retrieval after an ambiguous failure
before retrying, and preserved evidence is never overwritten.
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
        if isinstance(self.DIFF, list):
            object.__setattr__(self, "DIFF", tuple(self.DIFF))
        if not isinstance(self.ID, str) or not self.ID.strip():
            raise ValueError("ID must be a non-empty string")
        if type(self.V) is not int or self.V < 1:
            raise ValueError("V must be a positive exact int")
        if not self.source.strip() or not self.destination.strip():
            raise ValueError("source and destination must be non-empty strings")
        for name in ("RAW_PRE", "PREDICT", "RAW_POST"):
            if not isinstance(getattr(self, name), bytes):
                raise TypeError(f"{name} must be immutable bytes")
        if not isinstance(self.DIFF, tuple) or not self.DIFF or any(
            not isinstance(item, str) or not item.strip() for item in self.DIFF
        ):
            raise ValueError("DIFF must preserve at least one explicit comparison")
        if not self.CONTRADICTION.strip():
            raise ValueError("CONTRADICTION must be preserved explicitly")


@dataclass(frozen=True)
class EvidenceReceipt:
    """Exact-address retrieval result with source bytes and route receipt."""

    record: MMARecord
    evidence: PropagationEvidence
    redirection: ValidationResult
    raw_sha256: str
    exact_byte_match: bool


class EvidenceMemoryTrace:
    """Trace adapter over MMARecordIndex; no duplicate persistence engine."""

    def __init__(self) -> None:
        self._index = MMARecordIndex()
        self._evidence: dict[tuple[str, int], PropagationEvidence] = {}
        self._routes: dict[tuple[str, int], ValidationResult] = {}
        self._lock = threading.RLock()
        self._filing = False

    def file(self, evidence: PropagationEvidence) -> MMARecord:
        """File metadata by canonical address and preserve this trace's bytes."""
        with self._lock:
            if self._filing:
                raise RuntimeError("re-entrant evidence filing is not allowed")
            try:
                self._filing = True
                return self._file_locked(evidence)
            finally:
                self._filing = False

    def _file_locked(self, evidence: PropagationEvidence) -> MMARecord:
        if not isinstance(evidence, PropagationEvidence):
            raise TypeError("evidence must be PropagationEvidence")
        address = (evidence.ID, evidence.V)
        # Reject duplicates before publishing anything, still under the lock,
        # so concurrent filings cannot both pass this check.
        if any(a[0] == evidence.ID and a[1] >= evidence.V for a in self._index.addresses()):
            raise ValueError(f"evidence address already exists or is superseded: {address!r}")
        raw_hash = _sha256(evidence.RAW_POST)
        prediction_hash = _sha256(evidence.PREDICT)
        provenance = (
            f"RAW_PRE_SHA256={_sha256(evidence.RAW_PRE)}",
            f"PREDICT_SHA256={prediction_hash}",
            f"RAW_POST_SHA256={raw_hash}",
            f"DIFF={' | '.join(evidence.DIFF)}",
            f"CONTRADICTION={evidence.CONTRADICTION}",
            "PREDICTION_FROZEN=true",
        )
        record = make_record(
            ID=evidence.ID,
            C=None,
            K="observation",
            S="contradiction-preserved",
            V=evidence.V,
            SRC=evidence.source,
            P=provenance,
        )
        research_record = ResearchRecord(
            record_id=evidence.ID,
            payload=MappingProxyType({
                "version": evidence.V,
                "source": evidence.source,
                "raw_post_sha256": raw_hash,
                "prediction_sha256": prediction_hash,
                "contradiction": evidence.CONTRADICTION,
            }),
        )
        proposed = validate_research_record(
            research_record,
            ValidationFamily.DISCOVERY,
            passed=False,
            destination=evidence.destination,
            reason=evidence.CONTRADICTION,
            evidence=(f"RAW_POST_SHA256={raw_hash}", f"PREDICT_SHA256={prediction_hash}"),
        )
        completed = complete_redirection(proposed)
        # Publish under the lock, then commit to the index; on any
        # index failure roll the maps back. No reader can observe a
        # partially filed record.
        self._evidence[address] = evidence
        self._routes[address] = completed
        try:
            self._index.add(record)
        except BaseException:
            # If the index actually committed before raising, keep the maps
            # so the advertised address stays retrievable. Otherwise roll
            # back only this filing's entries, never a reentrant filing's.
            if self._index.retrieve(evidence.ID, evidence.V) is not record:
                if self._evidence.get(address) is evidence:
                    self._evidence.pop(address, None)
                if self._routes.get(address) is completed:
                    self._routes.pop(address, None)
            raise
        return record

    def retrieve(self, ID: str, V: int) -> EvidenceReceipt | str:
        """Return only exact (ID, V); invalid or missing addresses are UNKNOWN."""
        with self._lock:
            return self._retrieve_locked(ID, V)

    def _retrieve_locked(self, ID: str, V: int) -> EvidenceReceipt | str:
        record = self._index.retrieve(ID, V)
        if not isinstance(record, MMARecord):
            return UNKNOWN
        address = (ID, V)
        evidence = self._evidence.get(address)
        route = self._routes.get(address)
        if evidence is None or route is None or not verify_integrity(record):
            return UNKNOWN
        raw_hash = _sha256(evidence.RAW_POST)
        expected_hashes = (
            f"RAW_PRE_SHA256={_sha256(evidence.RAW_PRE)}",
            f"PREDICT_SHA256={_sha256(evidence.PREDICT)}",
            f"RAW_POST_SHA256={raw_hash}",
        )
        if any(item not in record.P for item in expected_hashes):
            return UNKNOWN
        return EvidenceReceipt(
            record=record,
            evidence=evidence,
            redirection=route,
            raw_sha256=raw_hash,
            exact_byte_match=(f"RAW_POST_SHA256={raw_hash}" in record.P),
        )

    def addresses(self) -> tuple[tuple[str, int], ...]:
        """Expose canonical filed addresses without substituting nearby versions."""
        with self._lock:
            return self._index.addresses()


__all__ = [
    "UNKNOWN",
    "EvidenceMemoryTrace",
    "EvidenceReceipt",
    "PropagationEvidence",
    "RoutingStatus",
]
