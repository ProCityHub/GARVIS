from typing import cast

import pytest

from garvis.mma_records import MMARecordIndex, UNKNOWN, make_record


def _record(
    *,
    ID: str = "record-1",
    C: tuple[str, ...] | list[str] | None = ("north",),
    K: str = "class-a",
    S: str = "active",
    V: int = 1,
    SRC: str = "source-a",
    P: tuple[str, ...] | list[str] = ("origin-a",),
):
    # Keep list inputs intact at runtime so MMARecord snapshots them before storage.
    return make_record(
        ID=ID,
        C=cast(tuple[str, ...] | None, C),
        K=K,
        S=S,
        V=V,
        SRC=SRC,
        P=cast(tuple[str, ...], P),
    )


def test_list_metadata_is_snapshotted_before_storage_and_digest():
    coordinates = ["north"]
    provenance = ["origin-a"]
    record = _record(C=coordinates, P=provenance)

    coordinates.append("south")
    provenance.append("origin-b")

    assert record.C == ("north",)
    assert record.P == ("origin-a",)

    index = MMARecordIndex()
    index.add(record)
    assert index.retrieve("record-1", 1) is record


@pytest.mark.parametrize("version", [1.5, True, float("inf"), 0, -1])
def test_construction_rejects_non_positive_integer_versions(version):
    with pytest.raises(ValueError, match="positive integer"):
        _record(V=version)


@pytest.mark.parametrize("version", [1.5, True, float("inf"), 0, -1, "1", None])
def test_retrieval_returns_unknown_for_invalid_version_types_or_values(version):
    index = MMARecordIndex()
    assert index.retrieve("record-1", version) == UNKNOWN
