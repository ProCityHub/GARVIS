"""One-record evidence-to-memory propagation trace using canonical GARVIS interfaces.

This is an in-memory integration trace, not a replacement for persistent payload
filing. MMARecordIndex owns exact (ID, V) addressing; research_routing owns the
non-destructive redirection lifecycle. Raw payload persistence remains separate.

Filing is atomic for concurrent readers/writers of one trace instance: one lock
serializes file/retrieve/addresses, and the index add is the commit point,
performed before the evidence/route maps are published. If the index add
raises, no map entry is left behind, so a failed filing is safely retryable
and never leaves orphaned evidence that a later filing overwrites.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from types import MappingProxyType

from garvis.mma_records import (
    UNKNOWN,
    MMARecord,
    MMARecordIndex,
    make_record,
    verify_integrity,
)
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
            raise ValueError("V must be a positive integer")

        for name in ("source", "destination"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("RAW_PRE", "PREDICT", "RAW_POST"):
            if not isinstance(getattr(self, name), bytes):
                raise TypeError(f"{name} must be bytes")
        if (
            not isinstance(self.DIFF, tuple)
            or not self.DIFF
            or any(
                not isinstance(item, str) or not item.strip() for item in self.DIFF
            )
        ):
            raise ValueError("DIFF must be a non-empty tuple of non-empty strings")
        if not isinstance(self.CONTRADICTION, str) or not self.CONTRADICTION.strip():
            raise ValueError("CONTRADICTION must be a non-empty string")


@dataclass(frozen=True)
class EvidenceReceipt:
    """Exact retrieval result for one filed evidence address."""

    record: MMARecord
    evidence: PropagationEvidence
    redirection: ValidationResult
    raw_sha256: str
    exact_byte_match: bool


class EvidenceMemoryTrace:
    """File frozen evidence and retrieve it only by its exact address."""

    def __init__(self) -> None:
        self._index = MMARecordIndex()
        self._evidence: dict[tuple[str, int], PropagationEvidence] = {}
        self._routes: dict[tuple[str, int], ValidationResult] = {}
        self._lock = threading.RLock()

    def file(self, evidence: PropagationEvidence) -> MMARecord:
        with self._lock:
            return self._file_locked(evidence)

    def _file_locked(self, evidence: PropagationEvidence) -> MMARecord:
        """ACT: file the frozen prediction, observed raw bytes, and contradiction."""
        if not isinstance(evidence, PropagationEvidence):
            raise TypeError("evidence must be PropagationEvidence")
        address = (evidence.ID, evidence.V)
        # Reject duplicates before building or publishing anything, still
        # under the lock, so concurrent filings cannot both pass this check.
        if any(
            existing_id == evidence.ID and existing_version >= evidence.V
            for existing_id, existing_version in self._index.addresses()
        ):
            raise ValueError(
                f"evidence address already exists or is superseded: {address!r}"
            )
        raw_hash = _sha256(evidence.RAW_POST)
        prediction_hash = _sha256(evidence.PREDICT)
        provenance = (
            f"RAW_PRE_SHA256={_sha256(evidence.RAW_PRE)}",
            f"PREDICTION_SHA256={prediction_hash}",
            f"RAW_POST_SHA256={raw_hash}",
            "PREDICTION_FROZEN=true",
            f"DIFF={' | '.join(evidence.DIFF)}",
            f"CONTRADICTION={evidence.CONTRADICTION}",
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
            payload=MappingProxyType(
                {
                    "version": evidence.V,
                    "source": evidence.source,
                    "raw_post_sha256": raw_hash,
                    "prediction_sha256": prediction_hash,
                    "contradiction": evidence.CONTRADICTION,
                }
            ),
        )
        proposed = validate_research_record(
            research_record,
            ValidationFamily.DISCOVERY,
            passed=False,
            destination=evidence.destination,
            reason=evidence.CONTRADICTION,
            evidence=(
                f"RAW_POST_SHA256={raw_hash}",
                f"PREDICTION_SHA256={prediction_hash}",
            ),
        )
        completed = complete_redirection(proposed)
        # Commit point: index first. If this raises, nothing has been
        # published; maps are published before the lock is released, so no
        # reader observes a partially filed record.
        self._index.add(record)
        self._evidence[address] = evidence
        self._routes[address] = completed
        return record

    def retrieve(self, ID: str, V: int) -> EvidenceReceipt | str:
        with self._lock:
            return self._retrieve_locked(ID, V)

    def _retrieve_locked(self, ID: str, V: int) -> EvidenceReceipt | str:
        """Return the exact filed evidence, or UNKNOWN for any wrong address."""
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
            f"PREDICTION_SHA256={_sha256(evidence.PREDICT)}",
            f"RAW_POST_SHA256={raw_hash}",
        )
        if any(expected not in record.P for expected in expected_hashes):
            return UNKNOWN
        return EvidenceReceipt(
            record=record,
            evidence=evidence,
            redirection=route,
            raw_sha256=raw_hash,
            exact_byte_match=f"RAW_POST_SHA256={raw_hash}" in record.P,
        )

    def addresses(self) -> tuple[tuple[str, int], ...]:
        """Return filed addresses in canonical index order."""
        with self._lock:
            return self._index.addresses()


__all__ = [
    "UNKNOWN",
    "EvidenceMemoryTrace",
    "EvidenceReceipt",
    "PropagationEvidence",
    "RoutingStatus",
]
