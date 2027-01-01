"""Deterministic tests for the P-EMO-058 emotional-memory ledger study."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

from garvis.article_xix_math import lattice_c, rsi_transition
from garvis.episodes.filer import STAGES as FILER_STAGES
from research.emotional_memory_ledger.ledger import (
    ARM_CONFIRM,
    ARM_CONTEXT,
    ARM_LAPLACE,
    PRIOR,
    STAGES,
    LedgerOrderError,
    RecursiveLedger,
    confirmations_forecast,
    laplace_forecast,
    run_cycle,
)
from research.emotional_memory_ledger.run_harness import (
    HASHED_FILES,
    brier_score,
    build_report,
    h3_invariant,
    h4_invariant,
    load_manifest,
    verify_sha256sums,
)
from research.emotional_memory_ledger.worlds import (
    CONTEXTS,
    WORLD_DRIFT,
    WORLD_NULL,
    HiddenOutcome,
    OutcomeSealError,
    generate_sequence,
    shuffled_states,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "emotional_memory_ledger"
_OTHER = _REPO / "research" / "push_pull_emotion"
_FORBIDDEN_OUTPUT = re.compile(
    r"emotion[_-]?score|agi[_-]?percent|agi%|\bjoules?\b|\bwatts?\b|\bkcal\b|\bkwh\b",
    re.IGNORECASE,
)


def test_filer_stage_order_is_followed() -> None:
    assert STAGES == FILER_STAGES
    assert STAGES == (
        "RAW_PRE",
        "PREDICT",
        "ACT",
        "RAW_POST",
        "DIFF",
        "VERIFY",
        "LEARN",
    )


def test_prediction_is_frozen_before_outcome() -> None:
    sealed = HiddenOutcome(1)
    with pytest.raises(OutcomeSealError):
        sealed.reveal("")
    ledger = RecursiveLedger(ARM_LAPLACE, 4)
    ledger.begin_trial("c1", "c0", "t0")
    with pytest.raises(LedgerOrderError):
        ledger.append_act("c1")
    predict = ledger.freeze_predict("c1")
    digest = str(predict["sha256"])
    assert digest
    assert sealed.reveal(digest) == 1
    ledger.append_act("c1")
    ledger.append_raw_post("c1", 1)
    frozen = ledger.frozen_predict("c1")
    assert frozen is not None
    assert frozen["sha256"] == digest
    assert frozen["body"]["prediction"] == PRIOR


def test_outcome_cannot_enter_the_prediction_body() -> None:
    ledger = RecursiveLedger(ARM_LAPLACE, 4)
    predict = run_cycle(ledger, "c1", "c0", "t0", 1)
    assert "outcome" not in predict["body"]
    raw_post = [record for record in ledger.records if record["stage"] == "RAW_POST"][0]
    assert raw_post["body"]["outcome"] == 1
    assert raw_post["body"]["prediction_sha256"] == predict["sha256"]


def test_laplace_counts_contradictions_and_confirmations_only_does_not() -> None:
    assert laplace_forecast(0, 0) == 0.5
    assert confirmations_forecast(0) == 0.5
    laplace = RecursiveLedger(ARM_LAPLACE, 0)
    confirm = RecursiveLedger(ARM_CONFIRM, 0)
    for index in range(8):
        run_cycle(laplace, f"l{index}", "c0", "t0", 1)
        run_cycle(confirm, f"k{index}", "c0", "t0", 1)
    for index in range(8, 16):
        run_cycle(laplace, f"l{index}", "c0", "t0", 0)
        run_cycle(confirm, f"k{index}", "c0", "t0", 0)
    laplace_p, _, laplace_n = laplace.forecast("c0", "t0")
    confirm_p, _, confirm_k = confirm.forecast("c0", "t0")
    assert laplace_n == 16
    assert confirm_k == 8
    assert laplace_p == pytest.approx(9 / 18)
    assert confirm_p == pytest.approx(9 / 10)
    assert confirm_p > laplace_p


def test_deletion_and_correction_return_to_the_prior() -> None:
    manifest = load_manifest()
    seeds = [int(manifest["tuning_seeds"][0])]
    report = h4_invariant(seeds, manifest)
    assert report["check"] == "PASS"
    assert report["n_failures"] == 0
    ledger = RecursiveLedger(ARM_CONTEXT, 4)
    for index, outcome in enumerate((1, 1, 0, 1)):
        run_cycle(ledger, f"d{index}", "c0", "t0", outcome)
    assert ledger.context_forecast("c0") != PRIOR
    ledger.delete_context("c0")
    assert ledger.context_forecast("c0") == PRIOR
    assert ledger.totals()["n"] == 0
    assert ledger.totals()["s"] == 0
    assert "c0" not in ledger.totals()["by_context"]
    originals = [
        record
        for record in ledger.records
        if record["stage"] == "LEARN" and not record.get("corrects")
    ]
    assert originals
    voided = RecursiveLedger(ARM_LAPLACE, 4)
    for index, outcome in enumerate((1, 0, 1)):
        run_cycle(voided, f"v{index}", "c1", "t1", outcome)
    voided.void_context("c1")
    assert voided.context_forecast("c1") == PRIOR
    assert voided.totals()["n"] == 0


def test_h3_stream_is_bit_identical_with_and_without_the_ledger() -> None:
    manifest = load_manifest()
    report = h3_invariant([int(manifest["tuning_seeds"][0])], manifest)
    assert report["check"] == "PASS"
    assert report["bit_identical"] is True
    assert report["n_diffs"] == 0
    observer, actor, bridge = 0.7, 0.8, 0.9
    coherence = lattice_c(observer, actor, bridge)
    transition = rsi_transition(1.1, coherence, "VERIFIED")
    assert transition.updated is True
    held = rsi_transition(1.1, coherence, "FAILED")
    assert held.next_state == 1.1
    assert held.updated is False


def test_worlds_are_deterministic_and_states_shuffle() -> None:
    manifest = load_manifest()
    seed = int(manifest["held_out_seeds"][0])
    first = generate_sequence(WORLD_DRIFT, seed, manifest)
    second = generate_sequence(WORLD_DRIFT, seed, manifest)
    assert [trial.context for trial in first] == [trial.context for trial in second]
    assert [trial.state for trial in first] == [trial.state for trial in second]
    digest = "a" * 64
    assert [trial.hidden.reveal(digest) for trial in first] == [
        trial.hidden.reveal(digest) for trial in second
    ]
    shuffled = shuffled_states(first, seed, int(manifest["seeds"]["shuffle"]))
    assert sorted(shuffled) == sorted(trial.state for trial in first)
    null_trials = generate_sequence(WORLD_NULL, seed, manifest)
    assert {trial.context for trial in null_trials} <= set(CONTEXTS)
    assert all(trial.drifted is False for trial in null_trials)
    drift_index = int(manifest["drift_index"])
    assert first[drift_index - 1].drifted is False
    assert first[drift_index].drifted is True


def test_tuning_and_held_out_seeds_are_disjoint() -> None:
    manifest = load_manifest()
    tuning = set(manifest["tuning_seeds"])
    held = set(manifest["held_out_seeds"])
    assert tuning.isdisjoint(held)
    assert len(held) == 30
    assert manifest["h1_brier_margin"] == 0.02
    assert manifest["h2_leakage_margin"] == 0.01
    assert manifest["lattice_law_status"] == "HYPOTHESIS_UNDER_TEST"
    assert manifest["scalar_phi_status"] == "RETRACTED"


def test_sha256sums_lock_the_harness() -> None:
    verify_sha256sums(_PKG)
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    names = [line.split(maxsplit=1)[1].strip() for line in listing.splitlines() if line.strip()]
    assert tuple(names) == HASHED_FILES
    assert listing.endswith("\n")
    assert "\r" not in listing


def test_preregistration_states_the_frozen_rules() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "P-EMO-058" in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "58058101" in text
    assert "0.02" in text
    assert "0.01" in text
    reserved = re.compile(r"\b(SUPPORTED|NOT_SUPPORTED)\b")
    assert reserved.search(text) is None


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "emotional_memory_ledger" not in source


def test_study_does_not_share_files_with_push_pull_emotion() -> None:
    ours = {path.name for path in _PKG.glob("*") if path.is_file()}
    assert "emotional_memory_ledger" not in str(_OTHER)
    if _OTHER.exists():
        theirs = {path.name for path in _OTHER.glob("*") if path.is_file()}
        shared_paths = set(_PKG.rglob("*")) & set(_OTHER.rglob("*"))
        assert not shared_paths
        assert ours.isdisjoint({"generator.py", "arms.py", "run.py", "config.json"})
        _ = theirs
    for path in _PKG.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "push_pull_emotion" not in source
        assert "research.push_pull_emotion" not in source


def test_harness_imports_article_xix_read_only_and_stays_offline() -> None:
    source = (_PKG / "run_harness.py").read_text(encoding="utf-8")
    assert "from garvis.article_xix_math import lattice_c, rsi_transition" in source
    forbidden = ("requests", "urllib", "socket", "http.client", "numpy")
    for path in _PKG.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            imported = ""
            if isinstance(node, ast.Import):
                imported = " ".join(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported = node.module or ""
            else:
                continue
            for token in forbidden:
                assert token not in imported
            if path.name != "run_harness.py":
                assert "garvis" not in imported
                assert "article_xix" not in imported


def test_brier_of_prior_on_balanced_outcomes() -> None:
    assert brier_score([0.5, 0.5], [0, 1]) == pytest.approx(0.25)


def _walk_strings(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.append(str(key))
            found.extend(_walk_strings(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_walk_strings(item))
    return found


def test_committed_outputs_have_no_forbidden_scores() -> None:
    results_path = _PKG / "results.json"
    summary_path = _PKG / "SUMMARY.txt"
    readme_path = _PKG / "README.md"
    blobs: list[str] = []
    if results_path.exists():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        blobs.extend(_walk_strings(payload))
        blobs.append(results_path.read_text(encoding="utf-8"))
        assert payload["preregistration_id"] == "P-EMO-058"
        assert payload["pooled"] is False
        assert payload["epistemic_status"]["emotion_recognition"] == "NOT_CLAIMED"
        assert payload["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
        assert payload["h3"]["check"] in {"PASS", "FAIL"}
        assert payload["h4"]["check"] in {"PASS", "FAIL"}
        assert payload["h1"]["outcome"] in {"SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE"}
        assert payload["h2"]["outcome"] in {"SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE"}
    if summary_path.exists():
        blobs.append(summary_path.read_text(encoding="utf-8"))
    if readme_path.exists():
        blobs.append(readme_path.read_text(encoding="utf-8"))
    for blob in blobs:
        assert _FORBIDDEN_OUTPUT.search(blob) is None
        lowered = blob.lower()
        assert "emotion score" not in lowered
        assert "agi percentage" not in lowered


def test_full_harness_matches_committed_results_when_present() -> None:
    results_path = _PKG / "results.json"
    if not results_path.exists():
        pytest.skip("held-out results are committed after the preregistration lock")
    report = build_report()
    committed = json.loads(results_path.read_text(encoding="utf-8"))
    assert report["h1"]["outcome"] == committed["h1"]["outcome"]
    assert report["h2"]["outcome"] == committed["h2"]["outcome"]
    assert report["h3"]["check"] == committed["h3"]["check"]
    assert report["h4"]["check"] == committed["h4"]["check"]
    assert report["h1"]["mean"] == committed["h1"]["mean"]
