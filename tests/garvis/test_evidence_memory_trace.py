"""Integration tests for the Build 04 evidence-to-memory trace."""

import hashlib

import pytest

from garvis.evidence_memory_trace import (
    UNKNOWN,
    EvidenceMemoryTrace,
    EvidenceReceipt,
    PropagationEvidence,
    RoutingStatus,
)

# Verbatim condensed historical prediction and observation excerpts from the
# repository's Run 006 source files (data.run005).
RAW_PRE = (
    b"prime-directory/EVIDENCE/run006_predictions.json:data.run005\n"
    b"prime-directory/EVIDENCE/run006_observations.json:data.run005"
)
FROZEN_PREDICTION = (
    b"Expect reductions, both reflection signs positive, QMQ=R1=T2 Q, "
    b"binary64 rel 1e-15 throughout, exact fixed states, six candidate assignments."
)
OBSERVED_RAW = (
    b"Retain n=19,20 reciprocal-power exceptions and "
    b"2\xe2\x86\x921.9999999999999998 rounding. "
    b"R_a T_c=R_(a\xe2\x88\x92c). QMQ=R1=T1 Q. Wrong nested replay 94,98 failures then 0,0. "
    b"Nonempty containers of zero differences were truthy in the initial verification helper. "
    b"Use explicit predicates. Q3/OAB remains HYPOTHESIS."
)
CONTRADICTION = (
    "Frozen prediction states exact fixed states; RAW_POST preserves the recorded "
    "2→1.9999999999999998 binary64 rounding deviation. Retained unresolved; "
    "no after-the-fact prediction rewrite."
)


def real_record() -> PropagationEvidence:
    return PropagationEvidence(
        ID="RUN005-FIXED-STATE-ROUNDING-001",
        V=1,
        source=(
            "prime-directory/EVIDENCE/run006_predictions.json + "
            "prime-directory/EVIDENCE/run006_observations.json"
        ),
        RAW_PRE=RAW_PRE,
        PREDICT=FROZEN_PREDICTION,
        RAW_POST=OBSERVED_RAW,
        DIFF=(
            "PREDICT: exact fixed states",
            "RAW_POST: 2→1.9999999999999998 rounding",
        ),
        CONTRADICTION=CONTRADICTION,
        destination="docs/research/PROPAGATION_CORRECTION_LEDGER.md",
    )


def test_one_real_record_propagates_and_retrieves_exactly() -> None:
    memory = EvidenceMemoryTrace()
    evidence = real_record()

    # RAW_PRE -> PREDICT is frozen before filing/ACT.
    frozen_prediction = evidence.PREDICT
    assert frozen_prediction == FROZEN_PREDICTION
    record = memory.file(evidence)
    receipt = memory.retrieve(evidence.ID, evidence.V)

    assert isinstance(receipt, EvidenceReceipt)
    assert receipt.record is record
    assert receipt.evidence.PREDICT == frozen_prediction
    assert receipt.evidence.RAW_PRE == RAW_PRE
    assert receipt.evidence.RAW_POST == OBSERVED_RAW
    assert receipt.evidence.DIFF == evidence.DIFF
    assert receipt.evidence.CONTRADICTION == CONTRADICTION
    assert receipt.redirection.redirection is not None
    assert receipt.redirection.redirection.status is RoutingStatus.COMPLETED
    assert receipt.redirection.redirection.destination == evidence.destination
    assert receipt.raw_sha256 == hashlib.sha256(OBSERVED_RAW).hexdigest()
    assert receipt.exact_byte_match is True
    assert receipt.record.P == record.P
    assert "PREDICTION_FROZEN=true" in receipt.record.P
    assert memory.addresses() == ((evidence.ID, 1),)


@pytest.mark.parametrize(
    ("ID", "V"),
    [
        ("wrong-ID", 1),
        ("RUN005-FIXED-STATE-ROUNDING-001", 2),
        ("RUN005-FIXED-STATE-ROUNDING-001", True),
        ("RUN005-FIXED-STATE-ROUNDING-001", 1.0),
        ("RUN005-FIXED-STATE-ROUNDING-001", 1.5),
        ("RUN005-FIXED-STATE-ROUNDING-001", None),
        ("", 1),
    ],
)
def test_wrong_or_incomplete_address_returns_unknown(ID: str, V: object) -> None:
    memory = EvidenceMemoryTrace()
    memory.file(real_record())
    assert memory.retrieve(ID, V) == UNKNOWN  # type: ignore[arg-type]


def test_duplicate_address_is_rejected_without_overwrite() -> None:
    memory = EvidenceMemoryTrace()
    original = real_record()
    memory.file(original)

    replacement = PropagationEvidence(
        ID=original.ID,
        V=original.V,
        source=original.source,
        RAW_PRE=original.RAW_PRE,
        PREDICT=original.PREDICT,
        RAW_POST=b"replacement must not overwrite original",
        DIFF=("replacement",),
        CONTRADICTION="replacement contradiction",
        destination=original.destination,
    )
    with pytest.raises(ValueError, match="already exists"):
        memory.file(replacement)

    receipt = memory.retrieve(original.ID, original.V)
    assert isinstance(receipt, EvidenceReceipt)
    assert receipt.evidence.RAW_POST == OBSERVED_RAW
    assert receipt.raw_sha256 == hashlib.sha256(OBSERVED_RAW).hexdigest()


def test_incomplete_evidence_cannot_be_filed() -> None:
    with pytest.raises(ValueError, match="CONTRADICTION"):
        PropagationEvidence(
            ID="incomplete",
            V=1,
            source="test",
            RAW_PRE=b"pre",
            PREDICT=b"frozen",
            RAW_POST=b"post",
            DIFF=("observed difference",),
            CONTRADICTION="",
            destination="docs/research/PROPAGATION_CORRECTION_LEDGER.md",
        )



def test_failed_index_commit_leaves_no_partial_evidence(monkeypatch) -> None:
    memory = EvidenceMemoryTrace()
    evidence = real_record()

    def failing_add(record) -> None:
        raise RuntimeError("index commit failed")

    monkeypatch.setattr(memory._index, "add", failing_add)
    with pytest.raises(RuntimeError, match="index commit failed"):
        memory.file(evidence)
    assert memory._evidence == {}
    assert memory._routes == {}
    assert memory.addresses() == ()
    assert memory.retrieve(evidence.ID, evidence.V) == UNKNOWN
    monkeypatch.undo()
    memory.file(evidence)
    receipt = memory.retrieve(evidence.ID, evidence.V)
    assert isinstance(receipt, EvidenceReceipt)
    assert receipt.evidence.RAW_POST == OBSERVED_RAW
    assert receipt.exact_byte_match is True


def test_concurrent_duplicate_filing_has_exactly_one_winner(monkeypatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    memory = EvidenceMemoryTrace()
    evidence = real_record()
    entered = threading.Event()
    release = threading.Event()
    original_add = memory._index.add
    calls: list[object] = []

    def gated_add(record) -> None:
        calls.append(record)
        if len(calls) == 1:
            entered.set()
            assert release.wait(timeout=5)
        original_add(record)

    monkeypatch.setattr(memory._index, "add", gated_add)

    def attempt() -> str:
        try:
            memory.file(evidence)
        except ValueError:
            return "rejected"
        return "filed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(attempt)
        assert entered.wait(timeout=5)
        second = pool.submit(attempt)
        release.set()
        assert first.result(timeout=5) == "filed"
        assert second.result(timeout=5) == "rejected"
    assert memory.addresses() == ((evidence.ID, evidence.V),)
    receipt = memory.retrieve(evidence.ID, evidence.V)
    assert isinstance(receipt, EvidenceReceipt)
    assert receipt.evidence.RAW_POST == OBSERVED_RAW


def test_concurrent_distinct_filings_and_reads_are_consistent() -> None:
    from concurrent.futures import ThreadPoolExecutor

    memory = EvidenceMemoryTrace()
    base = real_record()
    records = [
        PropagationEvidence(
            ID=f"CONCURRENT-{index:02d}",
            V=1,
            source=base.source,
            RAW_PRE=base.RAW_PRE,
            PREDICT=base.PREDICT,
            RAW_POST=base.RAW_POST,
            DIFF=base.DIFF,
            CONTRADICTION=base.CONTRADICTION,
            destination=base.destination,
        )
        for index in range(32)
    ]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(memory.file, records))
        receipts = list(pool.map(lambda item: memory.retrieve(item.ID, item.V), records))
    assert len(memory.addresses()) == 32
    for receipt in receipts:
        assert isinstance(receipt, EvidenceReceipt)
        assert receipt.exact_byte_match is True



def test_reentrant_filing_is_rejected_without_corrupting_outer(monkeypatch) -> None:
    memory = EvidenceMemoryTrace()
    evidence = real_record()
    original_add = memory._index.add

    def reentrant_add(record) -> None:
        with pytest.raises(RuntimeError, match="re-entrant"):
            memory.file(evidence)
        original_add(record)

    monkeypatch.setattr(memory._index, "add", reentrant_add)
    memory.file(evidence)
    receipt = memory.retrieve(evidence.ID, evidence.V)
    assert isinstance(receipt, EvidenceReceipt)
    assert receipt.evidence.RAW_POST == OBSERVED_RAW
