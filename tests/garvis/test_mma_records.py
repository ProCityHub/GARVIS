"""Twelve contract tests for exact MMA record addressing and retrieval."""

import unittest
from dataclasses import replace

from garvis.mma_records import (
    UNKNOWN,
    MMARecord,
    MMARecordIndex,
    make_record,
    verify_integrity,
)


def record(
    ID: str = "record-A",
    *,
    C: tuple[str, ...] | None = ("axis-1",),
    K: str = "observation",
    S: str = "provisional",
    V: int = 1,
    SRC: str = "notebook:entry-1",
    P: tuple[str, ...] = ("captured", "reviewed"),
) -> MMARecord:
    return make_record(ID=ID, C=C, K=K, S=S, V=V, SRC=SRC, P=P)


def exact_record(index: MMARecordIndex, ID: str, V: int) -> MMARecord:
    result = index.retrieve(ID, V)
    if not isinstance(result, MMARecord):
        raise AssertionError(f"expected exact record {ID}@{V}, received {result}")
    return result


class MMARecordAddressingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = MMARecordIndex()

    def test_identical_ids_resolve_to_same_identity(self) -> None:
        first = record()
        moved = record(C=("axis-9",), V=2)
        self.index.add(first)
        self.index.add(moved)
        self.assertEqual(first.ID, moved.ID)
        self.assertIs(exact_record(self.index, first.ID, 1), first)
        self.assertIs(exact_record(self.index, moved.ID, 2), moved)

    def test_different_ids_remain_distinct(self) -> None:
        first = record(ID="record-A")
        second = record(ID="record-B")
        self.index.add(first)
        self.index.add(second)
        self.assertIsNot(
            exact_record(self.index, "record-A", 1),
            exact_record(self.index, "record-B", 1),
        )
        self.assertNotEqual(first.ID, second.ID)

    def test_coordinate_changes_preserve_record_identity(self) -> None:
        original = record(C=("location-A",), V=1)
        moved = record(C=("location-B",), V=2)
        self.index.add(original)
        self.index.add(moved)
        self.assertEqual(original.ID, moved.ID)
        self.assertNotEqual(original.C, moved.C)
        self.assertIs(exact_record(self.index, original.ID, 1), original)
        self.assertIs(exact_record(self.index, moved.ID, 2), moved)

    def test_class_and_status_are_independent_fields(self) -> None:
        item = record(K="hypothesis", S="unknown")
        self.assertEqual(item.K, "hypothesis")
        self.assertEqual(item.S, "unknown")
        self.assertNotEqual(item.K, item.S)

    def test_versions_are_independently_retrievable(self) -> None:
        v1 = record(V=1, S="provisional")
        v2 = record(V=2, S="reviewed")
        self.index.add(v1)
        self.index.add(v2)
        self.assertIs(exact_record(self.index, "record-A", 1), v1)
        self.assertIs(exact_record(self.index, "record-A", 2), v2)

    def test_provenance_survives_record_propagation(self) -> None:
        provenance = ("source-capture", "discovery", "definition", "filing")
        item = record(P=provenance)
        self.index.add(item)
        retrieved = exact_record(self.index, item.ID, item.V)
        self.assertEqual(retrieved.P, provenance)

    def test_hash_detects_record_changes_without_asserting_truth(self) -> None:
        item = record()
        self.assertTrue(verify_integrity(item))
        changed = replace(item, S="verified")
        self.assertFalse(verify_integrity(changed))
        doc = verify_integrity.__doc__
        self.assertIsNotNone(doc)
        if doc is not None:
            self.assertIn("integrity", doc.lower())
            self.assertIn("truth", doc.lower())

    def test_propagation_order_is_preserved(self) -> None:
        provenance = ("RAW_PRE", "PREDICT", "ACT", "RAW_POST", "DIFF")
        item = record(P=provenance)
        self.index.add(item)
        retrieved = exact_record(self.index, item.ID, item.V)
        self.assertEqual(retrieved.P, provenance)

    def test_unknown_round_trips_without_becoming_empty(self) -> None:
        item = record(C=None, S=UNKNOWN)
        self.index.add(item)
        retrieved = exact_record(self.index, item.ID, item.V)
        self.assertEqual(retrieved.S, UNKNOWN)
        self.assertIsNone(retrieved.C)
        self.assertNotEqual(retrieved.S, "")

    def test_missing_exact_address_returns_unknown(self) -> None:
        self.assertEqual(self.index.retrieve("not-present", 1), UNKNOWN)

    def test_retrieval_never_substitutes_another_version(self) -> None:
        v1 = record(V=1)
        v3 = record(V=3)
        self.index.add(v1)
        self.index.add(v3)
        self.assertEqual(self.index.retrieve("record-A", 2), UNKNOWN)
        self.assertIs(exact_record(self.index, "record-A", 3), v3)

    def test_failed_operations_preserve_existing_records(self) -> None:
        original = record()
        self.index.add(original)
        with self.assertRaises(ValueError):
            self.index.add(original)
        tampered = replace(record(V=2), H="0" * 64)
        with self.assertRaises(ValueError):
            self.index.add(tampered)
        self.assertEqual(self.index.addresses(), (("record-A", 1),))
        self.assertIs(exact_record(self.index, "record-A", 1), original)
        self.assertEqual(self.index.retrieve("record-A", 2), UNKNOWN)


if __name__ == "__main__":
    unittest.main()
