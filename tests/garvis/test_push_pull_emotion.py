"""Software tests for the P-EMO-060 push-pull synthetic study."""

from __future__ import annotations

import ast
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from research.push_pull_emotion.arms import (
    ARM_D,
    ARM_PP,
    ARM_SHUFFLED,
    feature_names_for,
    raw_features,
)
from research.push_pull_emotion.generator import (
    HELD_OUT_SEEDS,
    IDENTITY_D,
    IDENTITY_H,
    IDENTITY_P,
    IDENTITY_Q,
    TUNING_SEEDS,
    WORLDS,
    ambivalence,
    generate_latents,
    generate_split,
    identities_hold,
    identity_example,
    net_direction,
    shuffle_push_pull,
    shuffle_seed_for,
)
from research.push_pull_emotion.run import (
    HASHED_FILES,
    run_sanity,
    verify_sha256sums,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "push_pull_emotion"


def test_identities_including_book_example() -> None:
    assert identities_hold()
    d_value, h_value = identity_example()
    assert math.isclose(d_value, IDENTITY_D, abs_tol=1e-12)
    assert math.isclose(h_value, IDENTITY_H, abs_tol=1e-12)
    assert math.isclose(net_direction(IDENTITY_P, IDENTITY_Q), 0.1, abs_tol=1e-12)
    assert math.isclose(ambivalence(IDENTITY_P, IDENTITY_Q), 1.5, abs_tol=1e-12)
    assert math.isclose(net_direction(0.4, 0.1), 0.3, abs_tol=1e-12)
    assert math.isclose(ambivalence(0.4, 0.1), 0.5, abs_tol=1e-12)


def test_worlds_and_seeds_are_frozen_and_disjoint() -> None:
    assert WORLDS == ("W_H", "W_D", "W_ctx")
    assert len(TUNING_SEEDS) == 30
    assert len(HELD_OUT_SEEDS) == 30
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert TUNING_SEEDS[0] == 60060001
    assert HELD_OUT_SEEDS[0] == 60061001


def test_generation_is_deterministic() -> None:
    first = generate_split("W_H", "mcar", HELD_OUT_SEEDS[0], "test", 12)
    second = generate_split("W_H", "mcar", HELD_OUT_SEEDS[0], "test", 12)
    assert first == second
    latents = generate_latents("W_H", "mcar", HELD_OUT_SEEDS[0], "test", 12)
    assert [row.choice for row in first] == [latent.choice for latent in latents]


def test_shuffle_moves_pair_and_missingness_together() -> None:
    rows = generate_split("W_H", "mnar", TUNING_SEEDS[0], "test", 40)
    shuffled = shuffle_push_pull(rows, shuffle_seed_for("W_H", "mnar", TUNING_SEEDS[0], "test"))
    original_pairs = [(row.p, row.q, row.miss_p, row.miss_q) for row in rows]
    shuffled_pairs = [(row.p, row.q, row.miss_p, row.miss_q) for row in shuffled]
    assert Counter(original_pairs) == Counter(shuffled_pairs)
    assert [row.choice for row in rows] == [row.choice for row in shuffled]
    assert [row.context for row in rows] == [row.context for row in shuffled]
    assert original_pairs != shuffled_pairs


def test_push_pull_features_keep_p_and_q_separate() -> None:
    row = generate_split("W_D", "mcar", TUNING_SEEDS[1], "train", 1)[0]
    names = feature_names_for(ARM_PP)
    assert "P" in names and "Q" in names
    assert "D" not in names
    d_names = feature_names_for(ARM_D)
    assert "D" in d_names
    assert "P" not in d_names
    values = raw_features(ARM_PP, row)
    assert len(values) == len(names)
    shuffled_names = feature_names_for(ARM_SHUFFLED)
    assert shuffled_names == names


def test_sanity_oracle_shuffle_and_identities() -> None:
    report = run_sanity()
    assert report["status"] == "PASS"
    assert report["identity_ok"] is True
    assert report["oracle_pass"] is True
    assert report["shuffled_collapsed"] is True
    assert report["oracle_accuracy"] >= 0.99
    assert report["oracle_log_loss"] <= 0.05


def test_sha256sums_lock_the_harness() -> None:
    verify_sha256sums(_PKG)
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    names = [line.split(maxsplit=1)[1].strip() for line in listing.splitlines() if line.strip()]
    assert tuple(names) == HASHED_FILES


def test_preregistration_freezes_the_study() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "P-EMO-060" in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "60060001" in text and "60061001" in text
    assert "0.8" in text and "0.7" in text
    assert "W_H" in text and "W_D" in text and "W_ctx" in text
    assert "missing-as-missing" in text
    readme = (_PKG / "README.md").read_text(encoding="utf-8")
    assert "Not an AGI claim. Not an emotion-recognition claim." in readme


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "push_pull_emotion" not in source


def test_harness_does_not_import_runtime_or_network() -> None:
    forbidden = (
        "article_xix",
        "lattice_constants",
        "garvis",
        "requests",
        "urllib",
        "socket",
        "http",
        "numpy",
    )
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


def test_memory_lifecycle_missing_arousal_default_is_unchanged() -> None:
    text = (_REPO / "src" / "garvis" / "memory_lifecycle.py").read_text(encoding="utf-8")
    assert "arousal: float = 0.0" in text


def test_committed_results_if_present() -> None:
    results_path = _PKG / "results.json"
    failures_path = _PKG / "failures.jsonl"
    results_exist = results_path.exists()
    failures_exist = failures_path.exists()
    if not results_exist and not failures_exist:
        return
    assert results_exist and failures_exist
    report: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    blob = results_path.read_text(encoding="utf-8") + failures_path.read_text(encoding="utf-8")
    lowered = blob.lower()
    assert "emotion_score" not in lowered
    assert "emotion score" not in lowered
    assert "joule" not in lowered
    assert "newton" not in lowered
    assert "agi_percent" not in lowered
    assert "agi percent" not in lowered
    assert report["protocol_integrity"] in {"PASS", "FAIL"}
    for key in ("h1", "h2", "h3", "h4"):
        assert report[key]["outcome"] in {"SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE"}
    assert report["not_an_agi_claim"] is True
    assert report["not_an_emotion_recognition_claim"] is True
    assert report["lattice_law_status"] == "HYPOTHESIS_UNDER_TEST"
    assert report["scalar_phi_form_status"] == "RETRACTED"
    assert failures_path.read_text(encoding="utf-8").strip() != ""
