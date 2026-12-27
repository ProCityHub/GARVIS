"""Twenty-seven tests for exact MMA payload filing and persistent retrieval."""

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from typing import Any, cast
import unittest
from unittest.mock import patch

from garvis.mma_payloads import (
    UNKNOWN,
    MMAPayloadStore,
    PayloadEnvelope,
    make_payload,
    payload_hash as calculate_payload_hash,
)
from garvis.mma_records import make_record


BLUE_731_RAW = (
    b"PROPAGATION_TEST_001\n"
    b"Source: TEXT\n"
    b"Signal: BLUE-731\n"
    b"Meaning: Test signal only; no external action authorized."
)


def exact_payload(store: MMAPayloadStore, ID: str, V: int) -> PayloadEnvelope:
    result = store.retrieve(ID, V)
    if not isinstance(result, PayloadEnvelope):
        raise AssertionError(f"expected exact payload {ID}@{V}, received {result}")
    return result


def _file_from_process(
    path: str, queue: Any, tmpdir: str | None = None,
    first_read: Any = None, release_first: Any = None, second_read: Any = None,
) -> None:
    if tmpdir is not None:
        import os
        import tempfile

        os.environ["TMPDIR"] = tmpdir
        tempfile.tempdir = None
    store = MMAPayloadStore(path)
    original_read = store._read_all_unlocked
    if first_read is not None:
        def pause_after_read(descriptor: int) -> list[PayloadEnvelope]:
            records = original_read(descriptor)
            first_read.set()
            if release_first is None or not release_first.wait(10):
                raise TimeoutError("first writer was not released")
            return records
        store._read_all_unlocked = pause_after_read  # type: ignore[method-assign]
    elif second_read is not None:
        def signal_after_read(descriptor: int) -> list[PayloadEnvelope]:
            records = original_read(descriptor)
            second_read.set()
            return records
        store._read_all_unlocked = signal_after_read  # type: ignore[method-assign]
    try:
        store.file(make_payload("process-shared", 1, b"one acknowledged filing"))
        queue.put("filed")
    except ValueError:
        queue.put("duplicate")


class MMAPayloadPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "mma-payloads.jsonl"
        self.store = MMAPayloadStore(self.path)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_exact_payload_round_trip(self) -> None:
        envelope = make_payload("record-A", 1, b"raw\x00payload")
        self.store.file(envelope)
        self.assertEqual(self.store.retrieve("record-A", 1), envelope)

    def test_raw_bytes_are_preserved_without_normalization(self) -> None:
        raw = b"Line 1\r\nline 2  \n"
        self.store.file(make_payload("raw-exact", 1, raw))
        retrieved = exact_payload(self.store, "raw-exact", 1)
        self.assertEqual(retrieved.RAW, raw)

    def test_hardlink_paths_share_writer_and_process_lock(self) -> None:
        self.store.file(make_payload("hardlink-lock", 1, b"shared inode"))
        retrieved = self.store.retrieve("hardlink-lock", 1)
        self.assertIsInstance(retrieved, PayloadEnvelope)
        self.assertEqual(retrieved.ID, "hardlink-lock")
        alias = self.path.with_name("hardlink-alias.jsonl")
        alias.hardlink_to(self.path)

        alias_store = MMAPayloadStore(alias)

        self.assertIs(self.store._writer_lock, alias_store._writer_lock)
        self.assertFalse(hasattr(self.store, "_lock_path"))

    def test_missing_file_retrieve_does_not_create_payload_file(self) -> None:
        self.assertEqual(self.store.retrieve("not-created", 1), UNKNOWN)
        self.assertFalse(self.path.exists())

    def test_retrieve_works_with_read_only_file_permissions(self) -> None:
        envelope = make_payload("read-only", 1, b"readable")
        self.store.file(envelope)
        self.path.chmod(0o444)
        try:
            self.assertEqual(self.store.retrieve("read-only", 1), envelope)
        finally:
            self.path.chmod(0o600)

    def test_path_replacement_during_open_retries_current_inode(self) -> None:
        self.store.file(make_payload("old-inode", 1, b"old"))
        replacement = self.path.with_name("replacement.jsonl")
        raw = b"new"
        record = {
            "ID": "new-inode", "V": 1,
            "RAW": base64.b64encode(raw).decode("ascii"),
            "PH": calculate_payload_hash(raw),
        }
        replacement.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        original_open = os.open
        swapped = False
        def replace_after_open(path: Any, flags: int, *args: Any) -> int:
            nonlocal swapped
            descriptor = original_open(path, flags, *args)
            if Path(path) == self.path and not swapped:
                swapped = True
                replacement.replace(self.path)
            return descriptor
        with patch("garvis.mma_payloads.os.open", side_effect=replace_after_open):
            self.assertEqual(
                self.store.retrieve("new-inode", 1),
                make_payload("new-inode", 1, b"new"),
            )
        self.assertTrue(swapped)

    def test_payload_hash_detects_modification(self) -> None:
        envelope = make_payload("hash-test", 1, b"original")
        with self.assertRaises(ValueError):
            replace(envelope, RAW=b"changed")

    def test_payload_hash_is_separate_from_metadata_hash(self) -> None:
        envelope = make_payload("separate-hashes", 1, b"payload")
        metadata = make_record(
            ID="separate-hashes", C=None, K="observation", S="provisional",
            V=1, SRC="test", P=("captured",),
        )
        self.assertNotEqual(envelope.PH, metadata.H)
        self.assertEqual(envelope.PH, calculate_payload_hash(envelope.RAW))

    def test_exact_id_and_version_retrieval(self) -> None:
        envelope = make_payload("exact-address", 2, b"version two")
        self.store.file(envelope)
        self.assertEqual(self.store.retrieve("exact-address", 2), envelope)

    def test_missing_id_returns_unknown(self) -> None:
        self.assertEqual(self.store.retrieve("absent", 1), UNKNOWN)

    def test_missing_version_returns_unknown(self) -> None:
        self.store.file(make_payload("versioned", 1, b"v1"))
        self.assertEqual(self.store.retrieve("versioned", 2), UNKNOWN)

    def test_nearby_version_is_never_substituted(self) -> None:
        v1 = make_payload("no-substitution", 1, b"v1")
        v3 = make_payload("no-substitution", 3, b"v3")
        self.store.file(v1)
        self.store.file(v3)
        self.assertEqual(self.store.retrieve("no-substitution", 2), UNKNOWN)
        self.assertEqual(self.store.retrieve("no-substitution", 3), v3)

    def test_duplicate_filing_preserves_original(self) -> None:
        original = make_payload("duplicate", 1, b"original")
        self.store.file(original)
        with self.assertRaises(ValueError):
            self.store.file(make_payload("duplicate", 1, b"replacement"))
        self.assertEqual(self.store.retrieve("duplicate", 1), original)

    def test_duplicate_check_and_append_are_shared_across_store_instances(self) -> None:
        other_store = MMAPayloadStore(self.path)
        envelope = make_payload("concurrent-duplicate", 1, b"single filing")

        def file_once(store: MMAPayloadStore) -> str:
            try:
                store.file(envelope)
                return "filed"
            except ValueError:
                return "duplicate"

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(file_once, (self.store, other_store)))

        self.assertCountEqual(results, ["filed", "duplicate"])
        self.assertEqual(self.store.retrieve("concurrent-duplicate", 1), envelope)

    def test_failed_write_preserves_existing_records(self) -> None:
        original = make_payload("preserve-on-failure", 1, b"safe")
        self.store.file(original)
        with self.assertRaises(ValueError):
            replace(make_payload("preserve-on-failure", 2, b"bad"), PH="0" * 64)
        self.assertEqual(self.store.retrieve("preserve-on-failure", 1), original)
        self.assertEqual(self.store.retrieve("preserve-on-failure", 2), UNKNOWN)

    def test_version_requires_exact_int(self) -> None:
        envelope = make_payload("strict-version", 1, b"raw")
        self.store.file(envelope)

        for version in (True, 1.0, 1.5):
            with self.subTest(version=version):
                version_arg = cast(int, version)
                with self.assertRaises(ValueError):
                    make_payload("strict-version", version_arg, b"raw")
                self.assertEqual(
                    self.store.retrieve("strict-version", version_arg), UNKNOWN
                )

        self.assertEqual(self.store.retrieve("strict-version", 1), envelope)

    def test_partial_append_failure_rolls_back_and_store_recovers(self) -> None:
        original = make_payload("partial-failure", 1, b"original")
        self.store.file(original)
        attempted = make_payload("partial-failure", 2, b"new filing")

        def partial_then_fail(descriptor: int, encoded: bytes) -> None:
            with self.path.open("ab") as stream:
                stream.write(encoded[: max(1, len(encoded) // 2)])
                stream.flush()
            raise OSError("injected write/flush failure after partial bytes")

        pre_append_size = self.path.stat().st_size
        with unittest.mock.patch.object(self.store, "_write_bytes", side_effect=partial_then_fail):
            with self.assertRaisesRegex(OSError, "injected"):
                self.store.file(attempted)

        # Assert rollback before any read can hide/repair a leftover tail.
        self.assertEqual(self.path.stat().st_size, pre_append_size)
        self.assertEqual(self.store.retrieve("partial-failure", 1), original)
        self.assertEqual(self.store.retrieve("partial-failure", 2), UNKNOWN)
        self.store.file(make_payload("partial-failure", 2, b"recovered"))
        self.assertEqual(
            self.store.retrieve("partial-failure", 2),
            make_payload("partial-failure", 2, b"recovered"),
        )

    def test_complete_record_after_flush_failure_is_not_truncated(self) -> None:
        original = make_payload("flush-ambiguous", 1, b"acknowledged")
        self.store.file(original)
        attempted = make_payload("flush-ambiguous", 2, b"complete but flush failed")

        def write_complete_then_fail(descriptor: int, encoded: bytes) -> None:
            with self.path.open("ab") as stream:
                stream.write(encoded)
                stream.flush()
            raise OSError("injected flush failure after complete record bytes")

        with unittest.mock.patch.object(
            self.store, "_write_bytes", side_effect=write_complete_then_fail
        ):
            with self.assertRaisesRegex(OSError, "complete record may already be durable"):
                self.store.file(attempted)

        self.assertEqual(self.store.retrieve("flush-ambiguous", 1), original)
        self.assertEqual(self.store.retrieve("flush-ambiguous", 2), attempted)

    def test_rollback_refuses_to_truncate_unowned_suffix(self) -> None:
        original = make_payload("rollback-ownership", 1, b"acknowledged")
        self.store.file(original)
        acknowledged_bytes = self.path.read_bytes()
        attempted = make_payload("rollback-ownership", 2, b"partial")
        foreign_suffix = b"external-writer-bytes"

        def append_with_foreign_suffix(descriptor: int, encoded: bytes) -> None:
            with self.path.open("ab") as stream:
                stream.write(encoded[: max(1, len(encoded) // 2)])
                stream.flush()
            with self.path.open("ab") as stream:
                stream.write(foreign_suffix)
                stream.flush()
            raise OSError("injected failure with unowned suffix")

        with unittest.mock.patch.object(
            self.store, "_write_bytes", side_effect=append_with_foreign_suffix
        ):
            with self.assertRaisesRegex(OSError, "append rollback refused"):
                self.store.file(attempted)

        final_bytes = self.path.read_bytes()
        self.assertTrue(final_bytes.startswith(acknowledged_bytes))
        self.assertTrue(final_bytes.endswith(foreign_suffix))
        self.assertEqual(self.store.retrieve("rollback-ownership", 1), original)

    def test_cr_is_not_a_jsonl_record_separator(self) -> None:
        first = make_payload("cr-separator-first", 1, b"first")
        second = make_payload("cr-separator-second", 1, b"second")
        self.store.file(first)
        self.store.file(second)
        original = self.path.read_bytes()
        first_lf = original.index(b"\n")
        cr_separated = original[:first_lf] + b"\r" + original[first_lf + 1 :]
        self.path.write_bytes(cr_separated)

        with self.assertRaisesRegex(ValueError, "invalid payload record at line 1"):
            self.store.retrieve("cr-separator-first", 1)

        self.path.write_bytes(original)
        self.assertEqual(self.store.retrieve("cr-separator-first", 1), first)
        self.assertEqual(self.store.retrieve("cr-separator-second", 1), second)

    def test_cr_only_record_is_incomplete_until_lf_terminator(self) -> None:
        envelope = make_payload("cr-only-tail", 1, b"must wait for LF")
        self.store.file(envelope)
        complete_record = self.path.read_bytes()
        self.path.write_bytes(complete_record[:-1] + b"\r")
        incomplete_size = self.path.stat().st_size

        self.assertEqual(self.store.retrieve("cr-only-tail", 1), UNKNOWN)
        self.assertEqual(self.path.stat().st_size, incomplete_size)
        with self.assertRaisesRegex(OSError, "unowned incomplete tail"):
            self.store.file(make_payload("cr-only-tail", 2, b"no unsafe append"))
        self.assertEqual(self.path.stat().st_size, incomplete_size)

        with self.path.open("ab") as stream:
            stream.write(b"\n")
        self.assertEqual(self.store.retrieve("cr-only-tail", 1), envelope)

    def test_unowned_incomplete_tail_is_never_truncated_or_appended(self) -> None:
        original = make_payload("unowned-tail", 1, b"complete")
        self.store.file(original)
        with self.path.open("ab") as stream:
            stream.write(b'{"ID":"unowned-tail","V":2')
        before = self.path.stat().st_size

        self.assertEqual(self.store.retrieve("unowned-tail", 1), original)
        self.assertEqual(self.store.retrieve("unowned-tail", 2), UNKNOWN)
        self.assertEqual(self.path.stat().st_size, before)
        with self.assertRaisesRegex(OSError, "unowned incomplete tail"):
            self.store.file(make_payload("unowned-tail", 2, b"must not append"))
        self.assertEqual(self.path.stat().st_size, before)

    def test_duplicate_check_and_append_are_shared_across_processes(self) -> None:
        context = multiprocessing.get_context("fork")
        queue: Any = context.Queue()
        processes = [
            context.Process(target=_file_from_process, args=(str(self.path), queue))
            for _ in range(2)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=10)
            self.assertEqual(process.exitcode, 0)

        outcomes = [queue.get(timeout=2) for _ in processes]
        self.assertCountEqual(outcomes, ["filed", "duplicate"])
        self.assertEqual(
            self.store.retrieve("process-shared", 1),
            make_payload("process-shared", 1, b"one acknowledged filing"),
        )

    def test_tmpdir_duplicate_filing_is_serialized_with_forced_overlap(self) -> None:
        context = multiprocessing.get_context("fork")
        queue: Any = context.Queue()
        first_read = context.Event()
        release_first = context.Event()
        second_read = context.Event()
        tmpdirs = [str(self.path.parent / "tmp-a"), str(self.path.parent / "tmp-b")]
        for tmpdir in tmpdirs:
            Path(tmpdir).mkdir()
        first = context.Process(
            target=_file_from_process,
            args=(str(self.path), queue, tmpdirs[0], first_read, release_first, None),
        )
        second = context.Process(
            target=_file_from_process,
            args=(str(self.path), queue, tmpdirs[1], None, None, second_read),
        )
        first.start()
        self.assertTrue(first_read.wait(5), "first writer did not reach read phase")
        second.start()
        self.assertFalse(second_read.wait(0.5), "second writer bypassed inode lock")
        release_first.set()
        first.join(timeout=10)
        second.join(timeout=10)
        self.assertEqual(first.exitcode, 0)
        self.assertEqual(second.exitcode, 0)
        outcomes = [queue.get(timeout=2) for _ in range(2)]
        self.assertCountEqual(outcomes, ["filed", "duplicate"])
        self.assertTrue(second_read.is_set())

    def test_process_duplicate_filing_ignores_different_tmpdirs(self) -> None:
        context = multiprocessing.get_context("fork")
        queue: Any = context.Queue()
        tmpdirs = [str(self.path.parent / "tmp-a"), str(self.path.parent / "tmp-b")]
        for tmpdir in tmpdirs:
            Path(tmpdir).mkdir()
        processes = [
            context.Process(
                target=_file_from_process,
                args=(str(self.path), queue, tmpdir),
            )
            for tmpdir in tmpdirs
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=10)
            self.assertEqual(process.exitcode, 0)

        outcomes = [queue.get(timeout=2) for _ in processes]
        self.assertCountEqual(outcomes, ["filed", "duplicate"])
        self.assertEqual(
            self.store.retrieve("process-shared", 1),
            make_payload("process-shared", 1, b"one acknowledged filing"),
        )

    def test_blue_731_text_deviation_payload_is_filed_exactly(self) -> None:
        envelope = make_payload("PROPAGATION_TEST_001", 1, BLUE_731_RAW)
        self.store.file(envelope)
        retrieved = exact_payload(self.store, "PROPAGATION_TEST_001", 1)
        self.assertEqual(retrieved.RAW, BLUE_731_RAW)
        self.assertIn(b"Source: TEXT", retrieved.RAW)
        self.assertNotIn(b"Source: LIVE", retrieved.RAW)

    def test_blue_731_exact_id_retrieval_has_integrity_receipt(self) -> None:
        envelope = make_payload("PROPAGATION_TEST_001", 1, BLUE_731_RAW)
        self.store.file(envelope)
        retrieved = exact_payload(self.store, "PROPAGATION_TEST_001", 1)
        self.assertEqual(retrieved.ID, "PROPAGATION_TEST_001")
        self.assertEqual(retrieved.V, 1)
        self.assertEqual(retrieved.PH, calculate_payload_hash(BLUE_731_RAW))
        self.assertEqual(retrieved.PH, envelope.PH)
        self.assertEqual(self.store.file_location(), str(self.path))


if __name__ == "__main__":
    unittest.main()
