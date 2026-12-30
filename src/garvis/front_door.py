"""Friction-free front-door passport registry for ProCityHub/GARVIS.

This is an in-memory, metadata-only registry. It does not scan filesystems,
call networks, execute engines, authorize actions, or gate workflow stages.
Discovery can be recorded before parents or related objects are registered.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Final

UNKNOWN: Final[str] = "UNKNOWN"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ObjectKind(str, Enum):
    ORGANIZATION = "organization"
    PROGRAM = "program"
    DIVISION = "division"
    PROJECT = "project"
    REPOSITORY = "repository"
    FOLDER = "folder"
    FILE = "file"
    ENGINE = "engine"
    PYTHON_MODULE = "python_module"
    SERVICE = "service"


class PassportStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    DISCOVERED = "DISCOVERED"
    OBSERVED = "OBSERVED"
    DEFINED = "DEFINED"
    VERIFIED = "VERIFIED"
    PROPOSED = "PROPOSED"
    CONTRADICTED = "CONTRADICTED"
    NOT_FOUND = "NOT_FOUND"
    NOT_INSPECTED = "NOT_INSPECTED"
    FILED = "FILED"
    PROPAGATED = "PROPAGATED"


@dataclass(frozen=True)
class FrontDoorPassport:
    """One immutable, versioned description of an observed organization object.

    address is an exact locator, not a transport or proof of availability.
    content_sha256 is optional content-integrity metadata, not proof of
    authorship, truth, authority, or correctness.
    """

    passport_id: str
    object_kind: ObjectKind
    name: str
    address: str
    source: str
    version: int = 1
    status: PassportStatus = PassportStatus.DISCOVERED
    parent_id: str | None = None
    purpose: str | None = None
    owner: str | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    relationships: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    content_sha256: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("inputs", "outputs", "relationships", "evidence_refs"):
            value = getattr(self, field_name)
            if isinstance(value, list):
                object.__setattr__(self, field_name, tuple(value))
            elif not isinstance(value, tuple):
                raise TypeError(f"{field_name} must be a tuple of strings")
            if any(not isinstance(item, str) or not item.strip() for item in value):
                raise ValueError(f"{field_name} entries must be non-empty strings")

        for field_name in ("passport_id", "name", "address", "source"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        if not isinstance(self.object_kind, ObjectKind):
            raise TypeError("object_kind must be an ObjectKind")
        if not isinstance(self.status, PassportStatus):
            raise TypeError("status must be a PassportStatus")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        for field_name in ("parent_id", "purpose", "owner"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} must be None or a non-empty string")
        if self.content_sha256 is not None and not _SHA256.fullmatch(self.content_sha256):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")

    @property
    def address_key(self) -> tuple[str, int]:
        """Return the exact immutable passport address."""
        return (self.passport_id, self.version)

    @property
    def metadata_sha256(self) -> str:
        """Hash this passport's metadata; this is integrity evidence only."""
        payload = {
            "passport_id": self.passport_id,
            "object_kind": self.object_kind.value,
            "name": self.name,
            "address": self.address,
            "source": self.source,
            "version": self.version,
            "status": self.status.value,
            "parent_id": self.parent_id,
            "purpose": self.purpose,
            "owner": self.owner,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "relationships": list(self.relationships),
            "evidence_refs": list(self.evidence_refs),
            "content_sha256": self.content_sha256,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class FrontDoorRegistry:
    """Append-only exact-address registry; unresolved links never block intake."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, int], FrontDoorPassport] = {}
        self._latest: dict[str, int] = {}

    def add(self, passport: FrontDoorPassport) -> None:
        """Append a passport version without replacing earlier evidence."""
        if not isinstance(passport, FrontDoorPassport):
            raise TypeError("passport must be a FrontDoorPassport")
        if passport.address_key in self._entries:
            raise ValueError(
                f"passport address already exists: "
                f"{passport.passport_id}@{passport.version}"
            )
        latest = self._latest.get(passport.passport_id, 0)
        if passport.version <= latest:
            raise ValueError(
                f"version must increase for {passport.passport_id}: "
                f"latest={latest}, received={passport.version}"
            )
        self._entries[passport.address_key] = passport
        self._latest[passport.passport_id] = passport.version

    def retrieve(self, passport_id: str, version: int) -> FrontDoorPassport | str:
        """Retrieve only an exact ID/version pair; never substitute a nearby version."""
        if not passport_id or type(version) is not int or version < 1:
            return UNKNOWN
        return self._entries.get((passport_id, version), UNKNOWN)

    def latest(self, passport_id: str) -> FrontDoorPassport | str:
        """Return the latest recorded version, or UNKNOWN."""
        version = self._latest.get(passport_id)
        if version is None:
            return UNKNOWN
        return self._entries[(passport_id, version)]

    def all(self) -> tuple[FrontDoorPassport, ...]:
        """Return entries in insertion order."""
        return tuple(self._entries.values())

    def children(self, parent_id: str) -> tuple[FrontDoorPassport, ...]:
        """Return currently registered children of a parent identity."""
        return tuple(item for item in self._entries.values() if item.parent_id == parent_id)

    def unresolved_links(self) -> tuple[tuple[str, str], ...]:
        """Report missing parent/relationship targets without blocking registration."""
        known_ids = {passport_id for passport_id, _version in self._entries}
        unresolved: list[tuple[str, str]] = []
        for item in self._entries.values():
            if item.parent_id and item.parent_id not in known_ids:
                unresolved.append((item.passport_id, item.parent_id))
            for related_id in item.relationships:
                if related_id not in known_ids:
                    unresolved.append((item.passport_id, related_id))
        return tuple(unresolved)

    def summary(self) -> dict[str, object]:
        """Return a compact, non-executing inventory summary."""
        counts: dict[str, int] = {}
        for item in self._entries.values():
            counts[item.object_kind.value] = counts.get(item.object_kind.value, 0) + 1
        return {
            "schema": "garvis.front_door_registry.v1",
            "entry_count": len(self._entries),
            "object_counts": dict(sorted(counts.items())),
            "unresolved_links": [list(link) for link in self.unresolved_links()],
            "execution_performed": False,
            "filesystem_scanned": False,
            "network_calls": 0,
            "workflow_gates_added": False,
        }
