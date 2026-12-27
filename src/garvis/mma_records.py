"""Exact MMA record identity, integrity, provenance, and retrieval contract.

M = (ID, C, K, S, V, SRC, H, P)

ID is stable identity; C is opaque coordinate metadata and may change.
H is a SHA-256 integrity digest only. It does not establish truth.
Missing exact addresses return UNKNOWN; nearby records are never substituted.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Final

UNKNOWN: Final[str] = "UNKNOWN"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class MMARecord:
    """Immutable version of an MMA-addressed record.

    C is deliberately opaque: this contract assigns no coordinate system.
    K (class) and S (status) are separate values and are never conflated.
    P preserves provenance entries in their original order.
    """

    ID: str
    C: tuple[str, ...] | None
    K: str
    S: str
    V: int
    SRC: str
    H: str
    P: tuple[str, ...]

    def __post_init__(self) -> None:
        # Snapshot mutable caller-owned lists before hashing or storage.
        if isinstance(self.C, list):
            object.__setattr__(self, "C", tuple(self.C))
        if isinstance(self.P, list):
            object.__setattr__(self, "P", tuple(self.P))
        if self.C is not None and not isinstance(self.C, tuple):
            raise TypeError("C must be an opaque tuple of strings or None")
        if not isinstance(self.P, tuple):
            raise TypeError("P must be a tuple of strings")
        if not self.ID.strip():
            raise ValueError("ID must not be empty")
        if self.C is not None and any(not isinstance(item, str) for item in self.C):
            raise TypeError("C must be an opaque tuple of strings or None")
        if not self.K.strip():
            raise ValueError("K must not be empty")
        if not self.S.strip():
            raise ValueError("S must not be empty")
        if type(self.V) is not int or self.V < 1:
            raise ValueError("V must be a positive integer")
        if not self.SRC.strip():
            raise ValueError("SRC must not be empty")
        if not _SHA256.fullmatch(self.H):
            raise ValueError("H must be a lowercase SHA-256 hex digest")
        if any(not isinstance(item, str) for item in self.P):
            raise TypeError("P entries must be strings")


def _integrity_payload(
    *,
    ID: str,
    C: tuple[str, ...] | None,
    K: str,
    S: str,
    V: int,
    SRC: str,
    P: tuple[str, ...],
) -> bytes:
    """Serialize identity and record metadata deterministically for integrity."""
    value = {
        "ID": ID,
        "C": list(C) if C is not None else None,
        "K": K,
        "S": S,
        "V": V,
        "SRC": SRC,
        "P": list(P),
    }
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def calculate_hash(
    *,
    ID: str,
    C: tuple[str, ...] | None,
    K: str,
    S: str,
    V: int,
    SRC: str,
    P: tuple[str, ...],
) -> str:
    """Return a SHA-256 integrity digest; this is not a truth assessment."""
    return hashlib.sha256(
        _integrity_payload(ID=ID, C=C, K=K, S=S, V=V, SRC=SRC, P=P)
    ).hexdigest()


def make_record(
    *,
    ID: str,
    C: tuple[str, ...] | None,
    K: str,
    S: str,
    V: int,
    SRC: str,
    P: tuple[str, ...],
) -> MMARecord:
    """Create one immutable record version with its integrity digest."""
    # Snapshot caller-owned lists before hashing so later mutation cannot
    # invalidate the record's integrity digest.
    if isinstance(C, list):
        C = tuple(C)
    if isinstance(P, list):
        P = tuple(P)
    digest = calculate_hash(ID=ID, C=C, K=K, S=S, V=V, SRC=SRC, P=P)
    return MMARecord(ID=ID, C=C, K=K, S=S, V=V, SRC=SRC, H=digest, P=P)


def verify_integrity(record: MMARecord) -> bool:
    """Check metadata integrity only; never infer factual truth or validity."""
    expected = calculate_hash(
        ID=record.ID,
        C=record.C,
        K=record.K,
        S=record.S,
        V=record.V,
        SRC=record.SRC,
        P=record.P,
    )
    return record.H == expected


class MMARecordIndex:
    """Append-only exact-address index keyed by (ID, V)."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, int], MMARecord] = {}
        self._latest_version: dict[str, int] = {}

    def add(self, record: MMARecord) -> None:
        """Append a verified-integrity version without replacing prior records."""
        if not verify_integrity(record):
            raise ValueError("record integrity mismatch")
        address = (record.ID, record.V)
        if address in self._records:
            raise ValueError(f"record address already exists: {record.ID}@{record.V}")
        latest = self._latest_version.get(record.ID, 0)
        if record.V <= latest:
            raise ValueError(
                f"version must increase for {record.ID}: latest={latest}, received={record.V}"
            )
        self._records[address] = record
        self._latest_version[record.ID] = record.V

    def retrieve(self, ID: str, V: int) -> MMARecord | str:
        """Retrieve only the exact (ID, V) address, otherwise return UNKNOWN."""
        if not ID or type(V) is not int or V < 1:
            return UNKNOWN
        return self._records.get((ID, V), UNKNOWN)

    def addresses(self) -> tuple[tuple[str, int], ...]:
        """Return stored addresses in insertion order."""
        return tuple(self._records)
