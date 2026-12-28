import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import github_sensor as g  # noqa: E402


def test_canonical_math():
    assert abs(g.ALPHA + g.BETA - 1) < 1e-12
    assert abs(g.PHI - 1.618033988749895) < 1e-12


def test_skipped_is_not_success():
    s = g.classify({"name": "lint", "status": "completed",
                    "conclusion": "skipped", "id": 1})
    assert s["execution"] == "SKIPPED"


def test_unknown_is_not_fail():
    s = g.classify({"name": "x"})
    assert s["execution"] == "UNKNOWN"
    assert s["reporting"] == "NOT_REPORTED"


def test_dimensions_separate():
    s = g.classify({"name": "guard", "status": "completed",
                    "conclusion": "failure", "id": 2})
    assert s["requirement"] == "UNKNOWN_UNTIL_RULESET_READ"


def test_failed_read_is_unknown_not_empty(monkeypatch):
    monkeypatch.setattr(g, "api", lambda p: (500, {"error": "x"}, {}))
    ok, items = g.api_all("/repos/x/y/pulls")
    assert ok is False and items == []


def test_pagination_followed(monkeypatch):
    pages = {
        "/a": (200, [{"n": 1}],
               {"Link": '<https://api.github.com/b>; rel="next"'}),
        "/b": (200, [{"n": 2}], {}),
    }
    monkeypatch.setattr(g, "api", lambda p: pages[p])
    assert g.api_all("/a") == (True, [{"n": 1}, {"n": 2}])
    pages["/b"] = (500, {}, {})
    assert g.api_all("/a") == (False, [{"n": 1}])


def test_envelope_key_required(monkeypatch):
    monkeypatch.setattr(g, "api", lambda p: (200, {}, {}))
    ok, _ = g.api_all("/x", key="check_runs")
    assert ok is False


def test_malformed_rows_unknown(monkeypatch):
    monkeypatch.setattr(g, "api", lambda p: (200, [1, 2], {}))
    ok, _ = g.api_all("/x")
    assert ok is False


def test_bad_check_suite_not_reported():
    s = g.classify({"name": "x", "id": 1, "check_suite": "bad"})
    assert s["reporting"] == "NOT_REPORTED"
    assert s["check_suite_id"] is None


def test_sha_validation():
    assert g.is_sha("a" * 40)
    assert not g.is_sha("not-a-sha")
    assert not g.is_sha(None)
