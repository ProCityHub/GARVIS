"""Exact-address MMA raw-payload envelopes and append-only JSONL persistence.

The canonical MMA record tuple is unchanged. Q=(ID,V,RAW,PH) binds exact
raw bytes to one record version. PH is payload integrity evidence, not truth.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

UNKNOWN: Final[str] = "UNKNOWN"


@dataclass(frozen=True)
class PayloadEnvelope:
    """Immutable raw payload bound to one exact MMA (ID, V) address."""

    ID: str
    V: int
    RAW: bytes
    PH: str

    def __post_init__(self) -> None:
        if not self.ID.strip():
            raise ValueError("ID must not be empty")
        if self.V < 1:
            raise ValueError("V must be a positive integer")
        if not isinstance(self.RAW, bytes):
            raise TypeError("RAW must be bytes")
        if self.PH != payload_hash(self.RAW):
            raise ValueError("payload integrity mismatch")


def payload_hash(raw: bytes) -> str:
    """Return SHA-256 integrity for exact raw bytes; this does not prove truth."""
    return hashlib.sha256(raw).hexdigest()


def make_payload(ID: str, V: int, RAW: bytes) -> PayloadEnvelope:
    """Create an immutable envelope without decoding or normalizing RAW."""
    return PayloadEnvelope(ID=ID, V=V, RAW=RAW, PH=payload_hash(RAW))


class MMAPayloadStore:
    """Explicit-path append-only JSONL store; exact (ID,V) lookup only."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read_all(self) -> list[PayloadEnvelope]:
        if not self.path.exists():
            return []
        records: list[PayloadEnvelope] = []
        with self.path.open("rb") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError("payload record must be a JSON object")
                    raw = base64.b64decode(item["RAW"], validate=True)
                    envelope = PayloadEnvelope(
                        ID=item["ID"], V=item["V"], RAW=raw, PH=item["PH"]
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"invalid payload record at line {line_number}"
                    ) from exc
                records.append(envelope)
        return records

    def file_location(self) -> str:
        """Return the explicit configured storage path."""
        return str(self.path)

    def file(self, envelope: PayloadEnvelope) -> None:
        """Append one exact address; reject duplicates without replacing data."""
        if envelope.PH != payload_hash(envelope.RAW):
            raise ValueError("payload integrity mismatch")
        existing = self._read_all()
        address = (envelope.ID, envelope.V)
        if any((item.ID, item.V) == address for item in existing):
            raise ValueError(f"payload address already exists: {envelope.ID}@{envelope.V}")
        item = {
            "ID": envelope.ID,
            "V": envelope.V,
            "RAW": base64.b64encode(envelope.RAW).decode("ascii"),
            "PH": envelope.PH,
        }
        encoded = (
            json.dumps(item, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as stream:
            written = stream.write(encoded)
            if written != len(encoded):
                raise OSError("incomplete payload append")
            stream.flush()

    def retrieve(self, ID: str, V: int) -> PayloadEnvelope | str:
        """Retrieve only exact (ID,V); absent ID or version returns UNKNOWN."""
        if not ID or V < 1:
            return UNKNOWN
        for item in self._read_all():
            if item.ID == ID and item.V == V:
                return item
        return UNKNOWN
