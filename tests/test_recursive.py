import copy
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from garvis.article_xix_learning import freeze_math, replay_math
from garvis.article_xix_math import Measurement
from garvis.knowledge_map import blob_id
from garvis.knowledge_persistence import KnowledgeLedger
from garvis.recursive_research import ModelReplayJournal, propagate

ROOT = Path(__file__).resolve().parents[1] / "src" / "garvis"


def witness(previous=1.0):
    return freeze_math(
        previous,
        {
            k: Measurement(v, "synthetic fixture", "dimensionless", "test_recursive.py", "fixture")
            for k, v in [("observer", 0.8), ("actor", 4.0), ("bridge", 1.0)]
        },
    )


@pytest.mark.parametrize("outcome", ["FAILED", "AMBIGUOUS"])
def test_hold(outcome):
    r = replay_math(1.0, witness(), True, outcome=outcome)
    assert r["verification"] == outcome
    assert not r["updated"] and r["next_state"] == 1.0 and r["candidate"] > 1.0


def test_strict():
    result = replay_math(1.0, witness(), 1, outcome="VERIFIED")  # type: ignore[arg-type]
    assert result["verification"] == "AMBIGUOUS"
    assert result["updated"] is False
    assert result["next_state"] == 1.0
    assert replay_math(1.0, witness(), True)["updated"]
    bad = copy.deepcopy(witness())
    bad["coherence"] += 1
    assert not replay_math(1.0, bad, True, outcome="VERIFIED")["updated"]


def test_recovery(tmp_path):
    p = tmp_path / "model.sqlite"
    j = ModelReplayJournal(p, 1.0)
    w = witness()
    first = j.apply("a", w, "VERIFIED", model_verified=True)
    assert first["updated"]
    assert j.current() == first["next_state"]
    j = ModelReplayJournal(p, 1.0)
    assert j.apply("a", w, "VERIFIED", model_verified=True) == first
    assert j.current() == first["next_state"]
    with pytest.raises(ValueError):
        j.apply("a", w, "FAILED", model_verified=True)
    for outcome in ["FAILED", "AMBIGUOUS"]:
        result = j.apply(outcome, witness(j.current()), outcome, model_verified=True)
        assert result["verification"] == outcome and not result["updated"]
    assert j.current() == first["next_state"]


def test_real_source(tmp_path):
    names = ["article_xix_learning", "article_xix_math", "body_brain_evaluator"]
    pins = {n: blob_id((ROOT / (n + ".py")).read_bytes()) for n in names}
    assert pins["article_xix_math"] == "d966909e56cc8d05f631ed8c8fe9d8d1979af1a3"
    assert pins["body_brain_evaluator"] == "f7ba5e03d47208a263160038d81b7c944d6d3797"
    path = tmp_path / "knowledge.sqlite"
    result = propagate(ROOT, "article_xix_learning", pins, path)
    assert result["reports"] and result["reports"][0]["status"] == "VERIFIED_SOURCE"
    assert KnowledgeLedger(path).recover() == result["reports"]
    assert not result["rsi_updated"]


def test_pin_failure(tmp_path):
    p = tmp_path / "knowledge.sqlite"
    result = propagate(ROOT, "article_xix_learning", {"article_xix_learning": "wrong"}, p)
    assert not result["reports"]
    assert KnowledgeLedger(p).recover()[0]["status"] == "AMBIGUOUS"


def test_atomic_rollback(tmp_path):
    p = tmp_path / "model.sqlite"
    j = ModelReplayJournal(p, 1.0)
    with sqlite3.connect(p) as db:
        db.execute(
            "CREATE TRIGGER injected_failure BEFORE INSERT ON model_events "
            "BEGIN SELECT RAISE(ABORT,'test rollback'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        j.apply("rollback", witness(), "VERIFIED", model_verified=True)
    assert j.current() == 1.0
    with sqlite3.connect(p) as db:
        assert db.execute("SELECT count(*) FROM model_events").fetchone()[0] == 0
        db.execute("DROP TRIGGER injected_failure")
    assert j.apply("rollback", witness(), "VERIFIED", model_verified=True)["updated"]


def test_concurrent_duplicate(tmp_path):
    p = tmp_path / "model.sqlite"
    j = ModelReplayJournal(p, 1.0)
    w = witness()
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(
            pool.map(lambda _: j.apply("same", w, "VERIFIED", model_verified=True), range(8))
        )
    assert all(r == reports[0] for r in reports) and j.current() == reports[0]["next_state"]
    with sqlite3.connect(p) as db:
        assert db.execute("SELECT count(*) FROM model_events").fetchone()[0] == 1
