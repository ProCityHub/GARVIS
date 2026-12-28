"""Exact-address MMA raw-payload envelopes and append-only JSONL persistence.

The canonical MMA record tuple is unchanged. Q=(ID,V,RAW,PH) binds exact
raw bytes to one record version. PH is payload integrity evidence, not truth.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterator

UNKNOWN: Final[str] = "UNKNOWN"


def _same_file(left: Path, right: Path) -> bool:
    """Compare resolved paths, then device/inode identity for hard links."""
    if left.resolve() == right.resolve():
        return True
    try:
        left_stat = left.stat()
        right_stat = right.stat()
    except OSError:
        return False
    return (
        left_stat.st_dev == right_stat.st_dev
        and left_stat.st_ino == right_stat.st_ino
    )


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
        if type(self.V) is not int or self.V < 1:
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

    _locks_guard = threading.Lock()
    _path_locks: list[tuple[Path, threading.RLock]] = []

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self._locks_guard:
            self._writer_lock = next(
                (
                    lock
                    for registered_path, lock in self._path_locks
                    if _same_file(self.path, registered_path)
                ),
                None,
            )
            if self._writer_lock is None:
                self._writer_lock = threading.RLock()
                self._path_locks.append((self.path, self._writer_lock))
            assert self._writer_lock is not None

    @contextmanager
    def _locked(self, *, exclusive: bool, create: bool = False) -> Iterator[int | None]:
        """Lock and validate the current payload inode before using its fd."""
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        assert self._writer_lock is not None
        with self._writer_lock:
            while True:
                flags = (
                    os.O_RDWR | os.O_APPEND | os.O_CREAT if create else os.O_RDONLY
                )
                try:
                    descriptor = os.open(self.path, flags, 0o600)
                except FileNotFoundError:
                    if not create:
                        yield None
                        return
                    continue
                try:
                    fcntl.flock(
                        descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                    )
                    opened = os.fstat(descriptor)
                    try:
                        current = self.path.stat()
                    except FileNotFoundError:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                        continue
                    if (opened.st_dev, opened.st_ino) != (
                        current.st_dev, current.st_ino
                    ):
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                        continue
                    try:
                        yield descriptor
                    finally:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                    return
                finally:
                    os.close(descriptor)

    def _read_all_unlocked(self, descriptor: int) -> list[PayloadEnvelope]:
        os.lseek(descriptor, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        data = b"".join(chunks)
        # An unterminated tail is not a committed JSONL record. Reads leave it
        # untouched: only the append operation that wrote a known byte suffix
        # may roll that suffix back after its own failed write/flush.
        complete_length = len(data) if not data or data.endswith(b"\n") else data.rfind(b"\n") + 1
        records: list[PayloadEnvelope] = []
        complete_lines = data[:complete_length].split(b"\n")[:-1]
        for line_number, line in enumerate(complete_lines, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("payload record must be a JSON object")
                if type(item.get("V")) is not int:
                    raise ValueError("V must be a positive integer")
                raw = base64.b64decode(item["RAW"], validate=True)
                envelope = PayloadEnvelope(
                    ID=item["ID"], V=item["V"], RAW=raw, PH=item["PH"]
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid payload record at line {line_number}") from exc
            records.append(envelope)
        return records

    def _read_all(self) -> list[PayloadEnvelope]:
        with self._locked(exclusive=False) as descriptor:
            if descriptor is None:
                return []
            return self._read_all_unlocked(descriptor)

    def _write_bytes(self, descriptor: int, encoded: bytes) -> None:
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise OSError("incomplete payload append")
        os.fsync(descriptor)

    def _rollback_owned_append(
        self, descriptor: int, boundary: int, encoded: bytes
    ) -> None:
        """Truncate only the exact suffix written by this failed append."""
        os.lseek(descriptor, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        current = b"".join(chunks)
        prefix, suffix = current[:boundary], current[boundary:]
        if len(prefix) != boundary or suffix != encoded[: len(suffix)]:
            raise OSError(
                "append rollback refused: file tail is not exclusively owned "
                "by this attempted append"
            )
        if len(suffix) == len(encoded) or suffix.endswith(b"\n"):
            raise OSError(
                "append rollback refused: complete record may already be durable"
            )
        if len(suffix) > len(encoded):
            raise OSError("append rollback refused: unexpected bytes after boundary")
        os.ftruncate(descriptor, boundary)
        os.fsync(descriptor)

    def file_location(self) -> str:
        """Return the explicit configured storage path."""
        return str(self.path)

    def file(self, envelope: PayloadEnvelope) -> None:
        """Append one exact address; serialize duplicate check and append."""
        if type(envelope.V) is not int or envelope.V < 1:
            raise ValueError("V must be a positive integer")
        if envelope.PH != payload_hash(envelope.RAW):
            raise ValueError("payload integrity mismatch")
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
        with self._locked(exclusive=True, create=True) as descriptor:
            assert descriptor is not None
            boundary = os.lseek(descriptor, 0, os.SEEK_END)
            if boundary:
                os.lseek(descriptor, -1, os.SEEK_END)
                if os.read(descriptor, 1) != b"\n":
                    raise OSError(
                        "unowned incomplete tail; refusing append or truncation"
                    )
            existing = self._read_all_unlocked(descriptor)
            address = (envelope.ID, envelope.V)
            if any((record.ID, record.V) == address for record in existing):
                raise ValueError(
                    f"payload address already exists: {envelope.ID}@{envelope.V}"
                )
            try:
                self._write_bytes(descriptor, encoded)
            except BaseException:
                self._rollback_owned_append(descriptor, boundary, encoded)
                raise

    def retrieve(self, ID: str, V: int) -> PayloadEnvelope | str:
        """Retrieve only exact (ID,V); absent or mistyped versions return UNKNOWN."""
        if not ID or type(V) is not int or V < 1:
            return UNKNOWN
        with self._locked(exclusive=False) as descriptor:
            if descriptor is None:
                return UNKNOWN
            for item in self._read_all_unlocked(descriptor):
                if item.ID == ID and item.V == V:
                    return item
        return UNKNOWN
