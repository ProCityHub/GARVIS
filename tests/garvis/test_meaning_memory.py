"""Synthetic glossary tests with equal values to prevent role inference from magnitudes."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from garvis.article_xix_learning import freeze_math
from garvis.article_xix_math import Measurement
from garvis.meaning_memory import MeaningMemory


def fixture(role="observer", word="sensor"):
    return freeze_math(
        None,
        {
            k: Measurement(
                1.0, word if k == role else k, "unit", "synthetic", "2026-01-01T00:00:00Z"
            )
            for k in ("observer", "actor", "bridge")
        },
    )


def write(m, word="sensor", role="observer", status="VERIFIED"):
    return m.annotate(
        word, role=role, witness=fixture(role, word), verification=status, source="fixture"
    )


def test_learn_after_missing(tmp_path: Path):
    m = MeaningMemory(tmp_path)
    a = m.annotate("Sensor", role=None, witness=None, verification="AMBIGUOUS", source="first")
    assert a["coherence"] is None and m.recall("sensor") is None
    b = write(m)
    assert a["number"] == b["number"] and a["revision"] < b["revision"]
    restart = MeaningMemory(tmp_path)
    assert restart.recall("SENSOR") == "observer" and restart.history(a["number"]) == [a, b]


@pytest.mark.parametrize("term,role", [("O", "observer"), ("A", "actor"), ("B", "bridge")])
def test_reserved(tmp_path, term, role):
    m = MeaningMemory(tmp_path)
    assert write(m, term, role)["outcome"] == "CANONICAL"
    assert write(m, term, "actor" if role != "actor" else "observer")["outcome"] == "PROTECTED"
    assert m.recall(term) == role


@pytest.mark.parametrize("status", ["AMBIGUOUS", "FAILED"])
def test_unverified(tmp_path, status):
    m = MeaningMemory(tmp_path)
    assert write(m, status=status)["outcome"] == "UNVERIFIED"
    assert m.recall("sensor") is None


@pytest.mark.parametrize(
    "case", ["tamper", "role", "duplicate", "missing", "zero", "source", "unknown"]
)
def test_no_guessing(tmp_path, case):
    m = MeaningMemory(tmp_path)
    w = fixture()
    if case == "tamper":
        w["coherence"] = 2
    if case == "duplicate":
        w["measurements"]["bridge"]["definition"] = "sensor"
    if case == "missing":
        del w["measurements"]["bridge"]
    if case == "zero":
        w["measurements"]["observer"]["value"] = 0
    if case == "source":
        w["measurements"]["observer"]["source"] = ""
    x = m.annotate(
        "sensor",
        role={"role": "actor", "unknown": None}.get(case, "observer"),
        verification="VERIFIED",
        witness=w,
        source="fixture",
    )
    assert x["outcome"] == "UNVERIFIED" and m.recall("sensor") is None


def test_conflict(tmp_path):
    m = MeaningMemory(tmp_path)
    assert write(m)["outcome"] == "LINKED"
    assert write(m, role="bridge")["outcome"] == "CONFLICT"
    assert write(m)["outcome"] == "CONFLICT" and m.recall("sensor") is None


def test_threads(tmp_path):
    m = MeaningMemory(tmp_path)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda _: write(m), range(12)))
    assert len({x["number"] for x in rows}) == 1 and len(m.history(rows[0]["number"])) == 12


@pytest.mark.parametrize("statement", ["DELETE FROM journal", "UPDATE journal SET role='actor'"])
def test_history(tmp_path, statement):
    m = MeaningMemory(tmp_path)
    old = write(m)
    with (
        closing(sqlite3.connect(tmp_path / "meaning-memory.sqlite3")) as db,
        pytest.raises(sqlite3.IntegrityError),
    ):
        db.execute(statement)
    assert m.history(old["number"]) == [old]


def test_propose_then_verify_then_recall(tmp_path):
    m = MeaningMemory(tmp_path)
    first = m.propose("sensor", witness=fixture(), source="unreviewed fixture")
    assert first["outcome"] == "UNVERIFIED" and first["proposed_role"] == "observer"
    assert m.recall("sensor") is None
    approved = write(m)
    missing = m.propose("sensor", witness=None, source="reading unavailable")
    assert missing["proposed_role"] == "observer" and missing["coherence"] is None
    assert missing["outcome"] == "UNVERIFIED"
    assert m.history(first["number"]) == [first, approved, missing]


def test_conflict_blocks_recall(tmp_path):
    m = MeaningMemory(tmp_path)
    write(m)
    write(m, role="actor")
    assert m.propose("sensor", witness=None, source="new")["proposed_role"] is None


def test_unlabelled_values_do_not_create_a_role(tmp_path):
    m = MeaningMemory(tmp_path)
    result = m.propose("unknown", witness=fixture(), source="fixture")
    assert result["coherence"] == 1 and result["proposed_role"] is None


def test_empty_name(tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        MeaningMemory(tmp_path).recall("  ")


def test_no_redirect(tmp_path):
    (tmp_path / "meaning-memory.sqlite3").symlink_to(tmp_path / "other.db")
    with pytest.raises(ValueError, match="dedicated"):
        MeaningMemory(tmp_path)
    assert not (tmp_path / "other.db").exists()


def test_unsupported_status(tmp_path):
    with pytest.raises(ValueError, match="verification"):
        write(MeaningMemory(tmp_path), status="MAYBE")
