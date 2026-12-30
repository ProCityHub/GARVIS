"""Contract tests for the friction-free front-door registry."""

from dataclasses import replace

import pytest

from garvis.front_door import (
    UNKNOWN,
    FrontDoorPassport,
    FrontDoorRegistry,
    ObjectKind,
    PassportStatus,
)


def passport(
    passport_id: str = "garvis",
    *,
    version: int = 1,
    kind: ObjectKind = ObjectKind.PROGRAM,
    parent_id: str | None = None,
    relationships: tuple[str, ...] = (),
    status: PassportStatus = PassportStatus.DISCOVERED,
) -> FrontDoorPassport:
    return FrontDoorPassport(
        passport_id=passport_id,
        object_kind=kind,
        name=passport_id.upper(),
        address=f"github:ProCityHub/GARVIS/{passport_id}",
        source="github:ProCityHub/GARVIS@44db805",
        version=version,
        status=status,
        parent_id=parent_id,
        relationships=relationships,
        evidence_refs=("commit:44db805",),
    )


def test_register_and_retrieve_exact_passport() -> None:
    registry = FrontDoorRegistry()
    item = passport()
    registry.add(item)
    assert registry.retrieve("garvis", 1) is item
    assert registry.latest("garvis") is item


def test_missing_exact_address_returns_unknown_without_substitution() -> None:
    registry = FrontDoorRegistry()
    registry.add(passport(version=1))
    registry.add(passport(version=3))
    assert registry.retrieve("garvis", 2) == UNKNOWN
    assert registry.retrieve("missing", 1) == UNKNOWN


def test_versions_are_append_only_and_prior_version_survives() -> None:
    registry = FrontDoorRegistry()
    first = passport(version=1)
    second = passport(version=2, status=PassportStatus.OBSERVED)
    registry.add(first)
    registry.add(second)
    assert registry.retrieve("garvis", 1) is first
    assert registry.retrieve("garvis", 2) is second
    assert registry.all() == (first, second)


def test_duplicate_address_does_not_overwrite_existing_record() -> None:
    registry = FrontDoorRegistry()
    first = passport()
    registry.add(first)
    with pytest.raises(ValueError, match="already exists"):
        registry.add(replace(first, name="REPLACEMENT"))
    assert registry.retrieve("garvis", 1) is first


def test_non_increasing_version_is_rejected_without_mutation() -> None:
    registry = FrontDoorRegistry()
    registry.add(passport(version=2))
    with pytest.raises(ValueError, match="version must increase"):
        registry.add(passport(version=1))
    latest = registry.latest("garvis")
    assert isinstance(latest, FrontDoorPassport)
    assert latest.version == 2


def test_child_can_be_discovered_before_parent_without_a_gate() -> None:
    registry = FrontDoorRegistry()
    child = passport("engine", kind=ObjectKind.ENGINE, parent_id="garvis")
    registry.add(child)
    assert registry.retrieve("engine", 1) is child
    assert registry.unresolved_links() == (("engine", "garvis"),)
    parent = passport()
    registry.add(parent)
    assert registry.unresolved_links() == ()


def test_unresolved_relationship_does_not_block_registration() -> None:
    registry = FrontDoorRegistry()
    item = passport("file-a", kind=ObjectKind.FILE, relationships=("file-b",))
    registry.add(item)
    assert registry.retrieve("file-a", 1) is item
    assert registry.unresolved_links() == (("file-a", "file-b"),)


def test_children_are_retrieved_by_parent_identity() -> None:
    registry = FrontDoorRegistry()
    registry.add(passport())
    child = passport("module", kind=ObjectKind.PYTHON_MODULE, parent_id="garvis")
    registry.add(child)
    assert registry.children("garvis") == (child,)


def test_metadata_digest_changes_when_metadata_changes() -> None:
    item = passport()
    changed = replace(item, name="DIFFERENT")
    assert item.metadata_sha256 != changed.metadata_sha256
    assert len(item.metadata_sha256) == 64


def test_content_digest_is_optional_and_validated() -> None:
    digest = "a" * 64
    item = replace(passport(), content_sha256=digest)
    assert item.content_sha256 == digest
    with pytest.raises(ValueError, match="SHA-256"):
        replace(item, content_sha256="not-a-digest")


def test_mutable_sequence_inputs_are_snapshotted() -> None:
    relationships = ["other"]
    item = FrontDoorPassport(
        passport_id="x",
        object_kind=ObjectKind.FILE,
        name="x.py",
        address="repo/src/x.py",
        source="repo@commit",
        relationships=relationships,  # type: ignore[arg-type]
    )
    relationships.append("later")
    assert item.relationships == ("other",)


def test_summary_reports_inventory_without_claiming_execution() -> None:
    registry = FrontDoorRegistry()
    registry.add(passport())
    report = registry.summary()
    assert report["entry_count"] == 1
    assert report["execution_performed"] is False
    assert report["filesystem_scanned"] is False
    assert report["network_calls"] == 0
    assert report["workflow_gates_added"] is False


def test_invalid_identity_and_version_are_rejected() -> None:
    with pytest.raises(ValueError, match="passport_id"):
        replace(passport(), passport_id=" ")
    with pytest.raises(ValueError, match="positive integer"):
        replace(passport(), version=0)
