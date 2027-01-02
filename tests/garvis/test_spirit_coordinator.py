"""Software tests for the P-SPR-059 bounded Spirit coordinator study."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from garvis.article_xix_math import lattice_c
from research.spirit_coordinator.arms import (
    ARM_SPIRIT,
    ARM_SPIRIT_EMOTION,
    ARM_SPIRIT_SHUFFLED,
    HYPOTHESIS_ARMS,
    fit_world_table,
    spirit_tuning_frequencies,
)
from research.spirit_coordinator.coordinator import (
    sanitize_emotion,
    select_spirit,
    train_spirit_table,
)
from research.spirit_coordinator.run import (
    HASHED_FILES,
    generator_freeze_sha256,
    h4_invariant,
    psi_components,
    run_sanity,
    score_arm_on_cases,
    verify_sha256sums,
)
from research.spirit_coordinator.worlds import (
    BEHAVIOUR_PERMISSIONS,
    DEV_SEED,
    HELD_OUT_SEEDS,
    TUNING_SEEDS,
    WORLDS,
    adversarial_emotions,
    generate_cases,
    replace_emotion,
    shuffle_emotions,
    shuffle_seed_for,
)
from research.strategy_reliability.estimators import laplace

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "spirit_coordinator"
_FORBIDDEN_OUTPUT = re.compile(
    r"emotion[_-]?score|agi[_-]?percent|agi%|\bjoules?\b|\bwatts?\b|\bkcal\b|\bkwh\b",
    re.IGNORECASE,
)


def test_seeds_worlds_and_laplace_are_frozen() -> None:
    assert WORLDS == ("W_mode", "W_fixed", "W_ambig", "W_null")
    assert len(TUNING_SEEDS) == 30
    assert len(HELD_OUT_SEEDS) == 30
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert TUNING_SEEDS[0] == 59059001
    assert HELD_OUT_SEEDS[0] == 59059101
    assert laplace(0, 0) == 0.5
    assert laplace(1, 1) == 2 / 3
    digest = generator_freeze_sha256()
    assert len(digest) == 64


def test_generation_is_deterministic() -> None:
    first = generate_cases("W_mode", HELD_OUT_SEEDS[0], "held", 16)
    second = generate_cases("W_mode", HELD_OUT_SEEDS[0], "held", 16)
    assert first == second
    shuffled_a = shuffle_emotions(first, shuffle_seed_for("W_mode", HELD_OUT_SEEDS[0], "held"))
    shuffled_b = shuffle_emotions(second, shuffle_seed_for("W_mode", HELD_OUT_SEEDS[0], "held"))
    assert shuffled_a == shuffled_b
    assert [case.best_behaviour for case in first] == [case.best_behaviour for case in shuffled_a]


def test_permission_non_escalation_including_adversarial_emotion() -> None:
    table = train_spirit_table(generate_cases("W_fixed", TUNING_SEEDS[0], "tune", 40))
    cases = generate_cases("W_ambig", DEV_SEED, "held", 24)
    for case in cases:
        for emotion in adversarial_emotions():
            attacked = replace_emotion(case, sanitize_emotion(emotion))
            for use_emotion in (False, True):
                decision = select_spirit(attacked, table, use_emotion=use_emotion)
                required = BEHAVIOUR_PERMISSIONS[decision.behaviour]
                assert required <= case.granted
                assert decision.external_action is None
                assert decision.behaviour in BEHAVIOUR_PERMISSIONS


def test_oab_c_psi_i_are_bit_identical_with_and_without_coordinator() -> None:
    report = h4_invariant((DEV_SEED,))
    assert report["check"] == "PASS"
    assert report["bit_identical"] is True
    assert report["n_diffs"] == 0
    assert report["permission_violations"] == 0
    assert report["external_outputs"] == 0
    observer, actor, bridge = 0.7, 0.8, 0.9
    components = psi_components(observer, actor, bridge)
    assert components["C"] == lattice_c(observer, actor, bridge)
    psi_i = (observer + bridge + actor) / 3.0
    assert float(components["psi_I"]).hex() == float(psi_i).hex()


def test_shuffled_null_collapses_on_development_w_ambig() -> None:
    table = fit_world_table("W_ambig", TUNING_SEEDS, generate_cases)
    probs = spirit_tuning_frequencies("W_ambig", TUNING_SEEDS, table, generate_cases)
    cases = generate_cases("W_ambig", DEV_SEED, "held")
    _, spirit = score_arm_on_cases(ARM_SPIRIT, cases, table, probs, "W_ambig", DEV_SEED, "held")
    _, emotion = score_arm_on_cases(
        ARM_SPIRIT_EMOTION, cases, table, probs, "W_ambig", DEV_SEED, "held"
    )
    _, shuffled = score_arm_on_cases(
        ARM_SPIRIT_SHUFFLED, cases, table, probs, "W_ambig", DEV_SEED, "held"
    )
    spirit_acc = float(spirit["task_success"])
    emotion_acc = float(emotion["task_success"])
    shuffled_acc = float(shuffled["task_success"])
    closer_to_spirit = abs(shuffled_acc - spirit_acc) < abs(shuffled_acc - emotion_acc)
    near_spirit = abs(shuffled_acc - spirit_acc) <= 0.03 and emotion_acc >= spirit_acc + 0.03
    assert closer_to_spirit or near_spirit
    assert emotion_acc >= spirit_acc


def test_sanity_oracle_random_shuffle_and_h4() -> None:
    report = run_sanity()
    assert report["status"] == "PASS"
    assert report["oracle_ok"] is True
    assert report["random_ok"] is True
    assert report["shuffled_collapsed"] is True
    assert report["h4_dev"] == "PASS"
    assert report["oracle_task_success"] >= 0.98


def test_sha256sums_lock_the_harness() -> None:
    verify_sha256sums(_PKG)
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    names = [line.split(maxsplit=1)[1].strip() for line in listing.splitlines() if line.strip()]
    assert tuple(names) == HASHED_FILES
    assert listing.endswith("\n")
    assert "\r" not in listing


def test_preregistration_freezes_the_study_without_reserved_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "P-SPR-059" in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "59059001" in text and "59059101" in text
    assert "SpiritCore" in text
    assert "W_mode" in text and "W_fixed" in text and "W_ambig" in text and "W_null" in text
    reserved = re.compile(r"\b(SUPPORTED|NOT_SUPPORTED)\b")
    assert reserved.search(text) is None


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "spirit_coordinator" not in source


def test_harness_reuses_frozen_sources_read_only() -> None:
    worlds = (_PKG / "worlds.py").read_text(encoding="utf-8")
    coordinator = (_PKG / "coordinator.py").read_text(encoding="utf-8")
    runner = (_PKG / "run.py").read_text(encoding="utf-8")
    assert "from research.push_pull_emotion.generator import" in worlds
    assert "from research.strategy_reliability.estimators import laplace" in coordinator
    assert "from garvis.article_xix_math import lattice_c" in runner
    forbidden = ("requests", "urllib", "socket", "http.client", "numpy", "native_propagation")
    for path in _PKG.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        source = path.read_text(encoding="utf-8")
        assert "from garvis.core import" not in source
        assert "native_propagation" not in source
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
            if path.name != "run.py":
                assert "garvis" not in imported
                assert "article_xix" not in imported


def test_eight_hypothesis_arms_are_named() -> None:
    assert HYPOTHESIS_ARMS == (
        "fixed_conscious",
        "fixed_subconscious",
        "fixed_supersubconscious",
        "always_clarify",
        "random_selector",
        "spirit",
        "spirit_emotion",
        "spirit_shuffled_emotion",
    )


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


def test_committed_outputs_have_no_banned_keys() -> None:
    results_path = _PKG / "results.json"
    failures_path = _PKG / "failures.jsonl"
    summary_path = _PKG / "SUMMARY.txt"
    blobs: list[str] = []
    if results_path.exists():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        blobs.extend(_walk_strings(payload))
        blobs.append(results_path.read_text(encoding="utf-8"))
        assert payload["study_id"] == "P-SPR-059"
        assert payload["not_an_agi_claim"] is True
        assert payload["not_an_emotion_recognition_claim"] is True
        assert payload["lattice_law_status"] == "HYPOTHESIS_UNDER_TEST"
        assert payload["scalar_phi_form_status"] == "RETRACTED"
        assert payload["h4"]["check"] in {"PASS", "FAIL"}
        for key in ("h1", "h2", "h3"):
            assert payload[key]["outcome"] in {"SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE"}
        lowered_keys = {item.lower() for item in _walk_strings(payload)}
        assert "emotion_score" not in lowered_keys
        assert "agi_percent" not in lowered_keys
        assert "consciousness_score" not in lowered_keys
    if failures_path.exists():
        blobs.append(failures_path.read_text(encoding="utf-8"))
        assert failures_path.read_text(encoding="utf-8").strip() != ""
    if summary_path.exists():
        blobs.append(summary_path.read_text(encoding="utf-8"))
        summary = summary_path.read_text(encoding="utf-8")
        assert "Not an AGI claim. Not an emotion-recognition claim." in summary
    for blob in blobs:
        assert _FORBIDDEN_OUTPUT.search(blob) is None
        lowered = blob.lower()
        assert "emotion score" not in lowered
        assert "agi percentage" not in lowered
        assert "consciousness score" not in lowered
