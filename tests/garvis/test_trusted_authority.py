"""Falsification fixtures for trusted, read-only authority evaluator."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "trusted_authority", ROOT / ".github/scripts/trusted_authority.py"
)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)
GOV = {"src/garvis/stage_gate.py", ".github/", "GOVERNED_FILES.txt"}
FROZ = {"results/frozen.json"}


def pr(n=1, body="", labels=None):
    return {"number": 27, "state": "open", "changed_files": n,
            "base": {"ref": "main", "sha": "a" * 40},
            "body": body, "labels": [{"name": x} for x in (labels or [])]}


def file(path="docs/notes.md", status="modified", previous=None, mode="100644"):
    o = {"filename": path, "status": status, "sha": "b" * 40, "mode": mode}
    if previous:
        o["previous_filename"] = previous
    return o


def check(p, files, before="hello\n", after="hello\nmore\n"):
    return mod.validate_changes(p, files, GOV, FROZ, lambda *_: (before, after))


def test_benign_pr_passes():
    assert check(pr(), [file()]) == []


def test_governed_change_fails_without_external_grant():
    reasons = check(pr(), [file("src/garvis/stage_gate.py")])
    assert any("external authorization" in reason for reason in reasons)


def test_commit_trailer_cannot_self_authorize():
    assert check(pr(), [file("src/garvis/stage_gate.py")])


def test_guard_script_self_bypass_fails():
    assert check(pr(), [file(".github/scripts/trusted_authority.py")], "exit(1)\n", "exit(0)\n")


def test_guard_workflow_self_bypass_fails():
    assert check(pr(), [file(".github/workflows/guard.yml")], "run: guard\n", "run: exit 0\n")


def test_frozen_artifact_never_waived():
    assert any("Frozen" in r for r in check(pr(), [file("results/frozen.json")]))


def test_renamed_frozen_old_path_detected():
    f = file("docs/frozen-renamed.json", "renamed", "results/frozen.json")
    assert any("frozen.json" in r for r in check(pr(), [f]))


def test_renamed_governed_old_path_detected():
    f = file("src/garvis/stage_gate_new.py", "renamed", "src/garvis/stage_gate.py")
    assert any("stage_gate.py" in r for r in check(pr(), [f]))


def test_self_edit_of_ledger_detected():
    assert check(pr(), [file("GOVERNED_FILES.txt")])


def test_hold_label_blocks():
    assert "SECURITY_GATE HOLD label present" in check(pr(labels=["security-gate:hold"]), [file()])


def test_hold_body_blocks_even_without_label():
    assert any("HOLD statement" in r for r in check(pr(body="SECURITY_GATE: HOLD"), [file()]))


def test_hold_in_body_after_other_lines_blocks():
    assert check(pr(body="Review text\nNo merge authorized\n"), [file()])


def test_retracted_scalar_pattern_blocked():
    line = "score = " + " * ".join(("phi", "o", "a", "b"))
    assert any("Retracted" in r for r in check(pr(), [file()], "", line + "\n"))


def test_canonical_lattice_formula_not_blocked():
    assert check(pr(), [file()], "", "C = O * A^(1/phi) * B^(1/phi^2)\n") == []


def test_fake_completion_in_document_blocked():
    assert any("completion" in r for r in check(pr(), [file()], "", "ROLLBACK=PASS\n"))


def test_claim_document_empirical_word_blocked():
    reasons = check(pr(), [file("claims/report.md")], "", "verdict: SUPPORTED\n")
    assert any("empirical" in reason for reason in reasons)


def test_incomplete_file_listing_fails_closed():
    with pytest.raises(mod.PolicyError, match="Incomplete"):
        check(pr(n=2), [file()])


def test_oversized_changed_file_listing_fails_closed():
    with pytest.raises(mod.PolicyError, match="oversized"):
        check(pr(n=3001), [file()])


def test_malformed_renamed_file_fails_closed():
    with pytest.raises(mod.PolicyError, match="rename source"):
        check(pr(), [file("docs/renamed.md", "renamed")])


def test_empty_ledger_fails_closed():
    with pytest.raises(mod.PolicyError, match="Empty"):
        mod.ledger("# no governance\n")


def test_ledger_accepts_valid_paths_and_trims_comments():
    assert mod.ledger("# heading\n.gitignore\nsrc/garvis/\n") == {".gitignore", "src/garvis/"}


def test_unsafe_path_fails_closed():
    with pytest.raises(mod.PolicyError, match="Unsafe"):
        mod.covered("../GOVERNED_FILES.txt", GOV)


def test_text_diff_catches_changed_middle_line():
    assert mod.added_lines("a\nb\nc", "a\nrevised\nc") == ["revised"]


def test_text_diff_ignores_deletion_only():
    assert mod.added_lines("a\nb\nc", "a\nc") == []


def test_file_pagination_mismatch_fails_closed():
    class Stub:
        def __init__(self):
            pass
        def api(self, path):
            return [file()]
    with pytest.raises(mod.PolicyError, match="count mismatch"):
        mod.GitHubReader.files(Stub(), 27, 2)


def test_file_pagination_missing_page_fails_closed():
    class Stub:
        def __init__(self):
            pass
        def api(self, path):
            return []
    with pytest.raises(mod.PolicyError, match="Incomplete"):
        mod.GitHubReader.files(Stub(), 27, 1)


def test_exact_dependabot_config_exception_passes():
    assert check(pr(), [file(".github/dependabot.yml", "added")]) == []


def test_adjacent_github_file_still_fails():
    assert check(pr(), [file(".github/dependabot.yaml", "added")])


def test_rename_into_dependabot_still_fails():
    f = file(".github/dependabot.yml", "renamed", ".github/workflows/guard.yml")
    assert check(pr(), [f])


def test_executable_dependabot_config_still_fails():
    f = file(".github/dependabot.yml", "added", mode="100755")
    assert check(pr(), [f])
