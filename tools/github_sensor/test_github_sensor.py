import github_sensor as g


def test_canonical_math():
    assert abs(g.ALPHA + g.BETA - 1) < 1e-12
    assert abs(g.PHI - 1.618033988749895) < 1e-12


def test_skipped_is_not_success():
    s = g.classify({"name": "lint", "status": "completed",
                    "conclusion": "skipped", "id": 1})
    assert s["execution"] == "SKIPPED" and s["observation"] == "skipped"


def test_unknown_is_not_fail():
    s = g.classify({"name": "x"})
    assert s["execution"] == "UNKNOWN" and s["reporting"] == "NOT_REPORTED"


def test_dimensions_separate():
    s = g.classify({"name": "guard", "status": "completed",
                    "conclusion": "failure", "id": 2})
    assert s["requirement"] == "UNKNOWN_UNTIL_RULESET_READ"
    assert "adjust" in s["next_adjustment"]


def test_action_required_is_specific():
    s = g.classify({"name": "guard", "status": "completed",
                    "conclusion": "action_required", "id": 3})
    assert "specific authorization" in s["next_adjustment"]
