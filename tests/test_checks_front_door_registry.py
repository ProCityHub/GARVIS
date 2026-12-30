"""Validate the checks front-door placement registry (PCH-ORG-009, Job C)."""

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
    "advisory_authority_pilot_not_a_gate",
    "not_a_check_repair_automation_after_front_door",
    "leaving_boundary_publication",
    "experiment_boundary_report_evidence",
    "front_door_issue_intake_not_code_gate",
    "subsection_boundary_automation",
    "disabled_leaving_boundary_not_active",
    "disabled_not_active",
    "front_door_dependency_intake",
}

# Exact passport status per entry while Job B bindings are UNKNOWN.
EXPECTED_PASSPORT = {
    "tests": "unresolved_unknown",
    "guard": "unresolved_unknown",
    "core-quality-observe": "unresolved_unknown_report_only_evidence",
    "independent-authority": "unresolved_unknown",
    "ci-fix-bot": "not_applicable_automation_unresolved_unknown",
    "docs": "unresolved_unknown",
    "genesis-endurance": "unresolved_unknown_report_only_evidence",
    "heartbeat-propagation": "unresolved_unknown_report_only_evidence",
    "issues": "not_applicable_automation_unresolved_unknown",
    "town-square": "not_applicable_automation_unresolved_unknown",
    "publish-disabled": "unresolved_unknown_while_disabled",
    "update-docs-disabled": "unresolved_unknown_while_disabled",
    "dependabot": "not_applicable_automation_unresolved_unknown",
}

TESTS_JOBS = [
    "garvis-tests",
    "typecheck",
    "lint",
    "tests",
    "garvis-package",
    "build-docs",
    "old_versions",
]


def load_registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def test_every_workflow_file_is_classified_exactly_once():
    checks = load_registry()["checks"]
    registered = [c["file"] for c in checks]
    assert len(checks) == 13
    assert len(registered) == len(set(registered))
    on_disk = {f".github/workflows/{p.name}" for p in WORKFLOWS.iterdir() if p.is_file()}
    classified = {f for f in registered if f.startswith(".github/workflows/")}
    assert classified == on_disk
    dependabot = [c for c in checks if c["file"] == ".github/dependabot.yml"]
    assert len(dependabot) == 1
    assert dependabot[0]["placement"] == "front_door_dependency_intake"
    assert (ROOT / ".github" / "dependabot.yml").is_file()


def test_every_check_declares_placement_and_stop_reason():
    for check in load_registry()["checks"]:
        assert REQUIRED_FIELDS <= set(check), check["id"]
        for field in REQUIRED_FIELDS - {"required"}:
            assert isinstance(check[field], str) and check[field].strip()
        assert check["placement"] in ALLOWED_PLACEMENTS, check["id"]
        assert "between" not in check["placement"]
        assert "internal" not in check["placement"]


def test_passport_statuses_exact_while_bindings_unknown():
    by_id = {c["id"]: c for c in load_registry()["checks"]}
    assert set(by_id) == set(EXPECTED_PASSPORT)
    for entry_id, expected in EXPECTED_PASSPORT.items():
        assert by_id[entry_id]["passport_reuse"] == expected, entry_id


def test_required_checks_and_seven_job_identities():
    registry = load_registry()
    assert registry["required_checks_observed_issue_222"] == [
        "Repository guard",
        *TESTS_JOBS,
    ]
    mapping = registry["required_check_identity_mapping"]
    assert set(mapping) == {"Repository guard", *TESTS_JOBS}
    tests_targets = [mapping[job] for job in TESTS_JOBS]
    assert len(set(tests_targets)) == 7  # seven distinct job-level records
    for identity, target in mapping.items():
        path, _, job = target.partition(" job ")
        assert f"{job}:" in (ROOT / path).read_text(encoding="utf-8"), identity
    by_id = {c["id"]: c for c in registry["checks"]}
    assert by_id["tests"]["required"] is True
    assert by_id["guard"]["required"] is True
    assert by_id["core-quality-observe"]["required"] is False
    authority = by_id["independent-authority"]
    assert authority["required"] is False
    assert authority["placement"] == "advisory_authority_pilot_not_a_gate"


def test_disabled_checks_classified_disabled():
    for check in load_registry()["checks"]:
        if check["file"].endswith(".disabled"):
            assert check["status"] == "disabled"
            assert check["required"] is False


def test_seven_tests_targets_point_to_tests_workflow():
    mapping = load_registry()["required_check_identity_mapping"]
    for job in TESTS_JOBS:
        assert mapping[job] == f".github/workflows/tests.yml job {job}", job
    assert mapping["Repository guard"] == ".github/workflows/guard.yml job guard"


# disabled exclusion asserted in combined test below


def test_disabled_and_dependabot_consistency():
    registry = load_registry()
    by_id = {c["id"]: c for c in registry["checks"]}
    entry = by_id["dependabot"]
    assert entry["file"] == ".github/dependabot.yml"
    assert entry["required"] is False
    assert entry["passport_reuse"] == "not_applicable_automation_unresolved_unknown"
    assert (ROOT / entry["file"]).is_file()
    registry = load_registry()
    disabled = [c for c in registry["checks"] if c["file"].endswith(".disabled")]
    assert {c["id"] for c in disabled} == {"publish-disabled", "update-docs-disabled"}
    targets = set(registry["required_check_identity_mapping"].values())
    for check in disabled:
        assert check["required"] is False
        assert check["status"] == "disabled"
        assert check["passport_reuse"] == "unresolved_unknown_while_disabled"
        assert not any(check["file"] in target for target in targets)


def test_registry_hardening_no_promotion():
    registry = load_registry()
    assert registry["schema"] == "garvis.checks.front-door-registry.v1"
    assert registry["blueprint"] == "PCH-ORG-009"
    checks = registry["checks"]
    assert len({c["id"] for c in checks}) == len(checks) == 13
    assert len({c["file"] for c in checks}) == 13
    required = registry["required_checks_observed_issue_222"]
    assert len(required) == len(set(required)) == 8
    mapping = registry["required_check_identity_mapping"]
    assert set(mapping) == set(required)
    assert len(set(mapping.values())) == 8
    assert registry["passport_evidence_state"].startswith("UNKNOWN")
    assert registry["proposals"]
    for check in checks:
        assert isinstance(check["required"], bool), check["id"]


def test_placement_doc_consistency():
    doc = (ROOT / "docs/checks/front-door-placement.md").read_text(encoding="utf-8")
    for phrase in (
        "PCH-ORG-009",
        "Merge held",
        "UNKNOWN",
        "#222",
        "#240",
        "13 entries",
    ):
        assert phrase in doc, phrase


def test_checkout_version_consistent_active_workflows():
    versions = set()
    for check in load_registry()["checks"]:
        path = check["file"]
        if not path.endswith((".yml", ".yaml")):
            continue
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
            for token in line.replace("'", " ").replace('"', " ").split():
                if token.startswith("actions/checkout@v"):
                    versions.add(token.split(".")[0])
                elif token.startswith("actions/checkout@"):
                    # SHA-pinned checkout: version is in the trailing comment.
                    comment = line.split("#", 1)[-1].strip()
                    assert comment.startswith("v"), line
                    versions.add("actions/checkout@" + comment.split(".")[0])
    assert len(versions) == 1, versions
    assert versions


def test_registry_top_level_and_audited_main():
    registry = load_registry()
    assert registry["audited_main"] == "cc6554b"
    assert registry["audited_on"] == "2026-12-28"
    assert "checks" in registry and "proposals" in registry
