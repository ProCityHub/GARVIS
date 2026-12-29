"""Validate the checks front-door placement registry (PCH-ORG-009, Job C).

Every workflow file must be classified exactly once: respected
organization/subsection/engine, what it actually checks, front-door or
leaving-boundary placement, passport/reuse eligibility, protective-stop
reason, and duplicate status. No check may claim a placement between the
lines (inside a respected subsection's allowed propagation).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "docs" / "checks" / "front-door-registry.json"
WORKFLOWS = ROOT / ".github" / "workflows"

REQUIRED_FIELDS = {
    "id",
    "file",
    "status",
    "organization",
    "subsection",
    "engine",
    "actually_checks",
    "placement",
    "passport_reuse",
    "protective_stop_reason",
    "duplicate_status",
    "required",
}

ALLOWED_PLACEMENTS = {
    "front_door_leaving_branch_entering_main",
    "sensor_at_front_door_not_a_gate",
    "not_a_check_repair_automation_after_front_door",
    "leaving_boundary_publication",
    "experiment_boundary_report_evidence",
    "front_door_issue_intake_not_code_gate",
    "subsection_boundary_automation",
    "disabled_leaving_boundary_not_active",
    "disabled_not_active",
    "front_door_dependency_intake",
}


def load_registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def test_every_workflow_file_is_classified_exactly_once():
    registry = load_registry()
    registered = [c["file"] for c in registry["checks"]]
    assert len(registered) == len(set(registered)), "duplicate registry entries"
    on_disk = {
        f".github/workflows/{p.name}" for p in WORKFLOWS.iterdir() if p.is_file()
    }
    classified = {f for f in registered if f.startswith(".github/workflows/")}
    assert classified == on_disk, (
        f"unclassified workflows: {sorted(on_disk - classified)}; "
        f"stale registry entries: {sorted(classified - on_disk)}"
    )


def test_every_check_declares_placement_passport_and_stop_reason():
    for check in load_registry()["checks"]:
        assert REQUIRED_FIELDS <= set(check), check["id"]
        for field in REQUIRED_FIELDS - {"required"}:
            assert isinstance(check[field], str) and check[field].strip(), (
                check["id"],
                field,
            )
        assert check["placement"] in ALLOWED_PLACEMENTS, check["id"]


def test_no_check_measures_between_the_lines():
    for check in load_registry()["checks"]:
        placement = check["placement"]
        assert "between" not in placement and "internal" not in placement


def test_required_checks_are_preserved_not_weakened():
    registry = load_registry()
    assert registry["required_checks_observed_issue_222"] == [
        "Repository guard",
        "garvis-tests",
        "typecheck",
        "lint",
        "tests",
        "garvis-package",
        "build-docs",
        "old_versions",
    ]
    by_id = {c["id"]: c for c in registry["checks"]}
    assert by_id["tests"]["required"] is True
    assert by_id["guard"]["required"] is True
    # Sensors measure; they never gate or replace a required check.
    sensor = by_id["core-quality-observe"]
    assert sensor["required"] is False
    assert sensor["placement"] == "sensor_at_front_door_not_a_gate"


def test_disabled_checks_are_classified_disabled():
    for check in load_registry()["checks"]:
        if check["file"].endswith(".disabled"):
            assert check["status"] == "disabled"
            assert check["required"] is False


ALLOWED_PLACEMENTS.add("advisory_authority_pilot_not_a_gate")


def test_dependabot_and_total_inventory():
    checks = load_registry()["checks"]
    assert len(checks) == 13
    dependabot = [c for c in checks if c["file"] == ".github/dependabot.yml"]
    assert len(dependabot) == 1
    assert dependabot[0]["placement"] == "front_door_dependency_intake"
    assert (ROOT / ".github" / "dependabot.yml").is_file()


def test_required_check_identity_mapping():
    mapping = load_registry()["required_check_identity_mapping"]
    assert set(mapping) == {
        "Repository guard", "garvis-tests", "typecheck", "lint",
        "tests", "garvis-package", "build-docs", "old_versions",
    }
    for identity, target in mapping.items():
        path, _, job = target.partition(" job ")
        text = (ROOT / path).read_text(encoding="utf-8")
        assert f"{job}:" in text, (identity, target)


def test_passport_unknown_without_job_b_evidence():
    for check in load_registry()["checks"]:
        assert "unresolved_unknown" in check["passport_reuse"], check["id"]
        assert "eligible" not in check["passport_reuse"], check["id"]
    by_id = {c["id"]: c for c in load_registry()["checks"]}
    assert by_id["dependabot"]["passport_reuse"].startswith("not_applicable")
    assert "report_only" in by_id["core-quality-observe"]["passport_reuse"]
    assert by_id["publish-disabled"]["status"] == "disabled"
    authority = by_id["independent-authority"]
    assert authority["required"] is False
    assert authority["placement"] == "advisory_authority_pilot_not_a_gate"
