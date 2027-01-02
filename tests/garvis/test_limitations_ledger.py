"""Software tests for the Chapter 52 limitations claims ledger."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from research.limitations_ledger.ledger import (
    FORBIDDEN_OUTPUT_MARKERS,
    build_ledger,
    canonical_json,
    discover_real_studies,
    find_runner,
    hash_tree,
    render_summary,
    rerun_study,
    scan_forbidden_markers,
    wilson_interval,
)
from research.limitations_ledger.run_ledger import main as run_main

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "limitations_ledger"
_RESEARCH = _REPO / "research"
_RESULTS = _PKG / "results.json"
_SUMMARY = _PKG / "SUMMARY.txt"


def _fixture_report() -> dict[str, Any]:
    return build_ledger(_REPO, rerun=False, fixtures_only=True)


def test_positive_control_treatment_wins() -> None:
    report = _fixture_report()
    row = next(item for item in report["studies"] if item["study"] == "positive")
    assert row["claim_status"] == "TREATMENT_WINS"
    assert row["hash_status"] == "PASS"


def test_negative_control_baseline_matches_or_beats() -> None:
    report = _fixture_report()
    row = next(item for item in report["studies"] if item["study"] == "negative")
    assert row["claim_status"] == "BASELINE_MATCHES_OR_BEATS"
    assert row["hash_status"] == "PASS"


def test_null_control_identical_arms() -> None:
    report = _fixture_report()
    row = next(item for item in report["studies"] if item["study"] == "null")
    assert row["claim_status"] == "BASELINE_MATCHES_OR_BEATS"
    assert row["hash_status"] == "PASS"


def test_tamper_control_hash_fail() -> None:
    report = _fixture_report()
    row = next(item for item in report["studies"] if item["study"] == "tamper")
    assert row["hash_status"] == "FAIL"


def test_determinism_two_fixture_ledger_runs() -> None:
    first = canonical_json(_fixture_report())
    second = canonical_json(_fixture_report())
    assert first == second


def test_real_scan_excludes_fixtures_and_this_study() -> None:
    names = {path.name for path in discover_real_studies(_RESEARCH)}
    assert "limitations_ledger" not in names
    assert "positive" not in names
    assert "negative" not in names
    assert "null" not in names
    assert "tamper" not in names
    report = build_ledger(_REPO, rerun=False, fixtures_only=False)
    scanned = {row["study"] for row in report["studies"]}
    assert "limitations_ledger" not in scanned
    assert scanned.isdisjoint({"positive", "negative", "null", "tamper"})
    assert "autonomous_objectives" in scanned


def test_ledger_does_not_change_other_study_files() -> None:
    before = hash_tree(_RESEARCH, exclude_names={"limitations_ledger"})
    build_ledger(_REPO, rerun=False, fixtures_only=False)
    after = hash_tree(_RESEARCH, exclude_names={"limitations_ledger"})
    assert before == after


def test_controls_and_protocol_integrity_on_fixture_ledger() -> None:
    report = _fixture_report()
    assert report["controls"]["all_controls_pass"] is True
    assert report["protocol_integrity"] == "PASS"


def test_outputs_contain_no_composite_or_intelligence_ranking_phrase() -> None:
    report = build_ledger(_REPO, rerun=False, fixtures_only=False)
    blob = canonical_json(report) + render_summary(report)
    lowered = blob.lower()
    for marker in FORBIDDEN_OUTPUT_MARKERS:
        assert marker not in lowered
    assert scan_forbidden_markers(report) == []
    if _RESULTS.is_file():
        committed = _RESULTS.read_text(encoding="utf-8").lower()
        summary = _SUMMARY.read_text(encoding="utf-8").lower()
        for marker in FORBIDDEN_OUTPUT_MARKERS:
            assert marker not in committed
            assert marker not in summary
        payload = json.loads(_RESULTS.read_text(encoding="utf-8"))
        assert scan_forbidden_markers(payload) == []
        assert "composite_score" not in payload
        assert "agi_percentage" not in payload


def test_committed_results_schema_when_present() -> None:
    if not _RESULTS.is_file():
        return
    payload = json.loads(_RESULTS.read_text(encoding="utf-8"))
    assert payload["study_id"] == "P-LIM-052"
    aggregate = payload["aggregate"]
    for key in (
        "r",
        "r_wilson_low",
        "r_wilson_high",
        "h1_label",
        "h2_label",
        "h3_label",
        "claim_counts",
    ):
        assert key in aggregate
    allowed = {
        "TREATMENT_WINS",
        "BASELINE_MATCHES_OR_BEATS",
        "NOT_RUN",
        "NO_PREREG_BASELINE",
    }
    for row in payload["studies"]:
        assert row["claim_status"] in allowed
        assert "hash_status" in row
        assert "reproduce_status" in row
    summary = _SUMMARY.read_text(encoding="utf-8")
    assert "study_id: P-LIM-052" in summary
    assert "general_intelligence: NOT_ESTABLISHED" in summary


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(3, 6)
    assert 0.18 < low < 0.20
    assert 0.80 < high < 0.82


def test_package_does_not_import_native_propagate() -> None:
    for path in (_PKG / "ledger.py", _PKG / "run_ledger.py", _PKG / "__init__.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "native_propagation" not in node.module
                assert "propagate" not in (node.module or "")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "native_propagation" not in alias.name


def test_sha256sums_match_when_present() -> None:
    sums = _PKG / "SHA256SUMS"
    if not sums.is_file():
        return
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        target = _PKG / name.lstrip("*").strip()
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == digest, name


def test_report_paths_are_repository_relative() -> None:
    report = build_ledger(_REPO, rerun=False, fixtures_only=False)
    for row in report["studies"]:
        assert not str(row["path"]).startswith("/")
        assert str(row["path"]).startswith("research/")
        for detail in row["hash_details"]["details"]:
            assert not str(detail["path"]).startswith("/")


def test_cli_refuses_symlink_output_into_another_study(tmp_path: Path) -> None:
    target = _RESEARCH / "autonomous_objectives" / "results.json"
    before = target.read_bytes()
    link = tmp_path / "results.json"
    link.symlink_to(target)
    (tmp_path / "SUMMARY.txt").write_text("placeholder\n", encoding="utf-8")
    try:
        run_main(["--no-rerun", "--write", "--out-dir", str(tmp_path)])
    except SystemExit as exc:
        assert "symlink" in str(exc) or "another study" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
    assert target.read_bytes() == before


def test_cli_refuses_to_write_into_another_study() -> None:
    target = _RESEARCH / "autonomous_objectives"
    before = (target / "SUMMARY.txt").read_bytes()
    try:
        run_main(["--no-rerun", "--write", "--out-dir", str(target)])
    except SystemExit as exc:
        assert "another study" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
    assert (target / "SUMMARY.txt").read_bytes() == before


def test_push_pull_emotion_run_py_is_a_deterministic_runner() -> None:
    study_dir = _RESEARCH / "push_pull_emotion"
    runner = find_runner(study_dir)
    assert runner is not None
    assert runner.name == "run.py"
    assert (study_dir / "results.json").is_file()
    report = build_ledger(_REPO, rerun=False, fixtures_only=False)
    row = next(item for item in report["studies"] if item["study"] == "push_pull_emotion")
    assert row["has_results_json"] is True
    assert row["has_runner"] is True
    reason = str(row["reproduce_details"]["reason"])
    assert "lacks committed results.json or a deterministic runner" not in reason
    unmapped = rerun_study(_REPO, "push_pull_emotion", study_dir)
    assert unmapped["reproduce_status"] == "UNMAPPED"
    assert "primary-metric mapping" in str(unmapped["reason"])


def test_cli_fixtures_only_write(tmp_path: Path) -> None:
    code = run_main(
        [
            "--fixtures-only",
            "--no-rerun",
            "--write",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    payload = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert payload["scan_kind"] == "fixtures"
    assert payload["controls"]["all_controls_pass"] is True
