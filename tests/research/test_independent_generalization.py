"""Deterministic tests for the Chapter 47 independent generalization study."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from research.dimensional_symbolic.si_dimensions import identities_exact, identity_report
from research.independent_generalization.analysis import (
    bootstrap_mean_ci,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    paired_family_diffs,
    wilcoxon_signed_rank,
)
from research.independent_generalization.arms import (
    ARM_NAMES,
    run_arm,
    verified_development_library,
)
from research.independent_generalization.run_experiment import (
    HASHED_FILES,
    prediction_digest,
    verify_sha256sums,
)
from research.independent_generalization.tasks import (
    B_EQUAL,
    DEV_TASKS,
    HELD_OUT_SEEDS,
    LOCKED_REPRESENTABLE,
    LOCKED_TASKS,
    LOCKED_UNREPRESENTABLE,
    HiddenReference,
    bounds_are_disjoint,
    make_trial,
    reference_in_grammar,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "independent_generalization"
_LABELS = {"PASS", "FAIL", "NOT_SUPPORTED", "NO_RESONANT_ESTIMATE"}


def test_si_identities_are_exact() -> None:
    report = identity_report()
    assert report["all_exact"] is True
    assert identities_exact()


def test_locked_families_and_bounds() -> None:
    assert len(DEV_TASKS) == 6
    assert len(LOCKED_REPRESENTABLE) == 12
    assert len(LOCKED_UNREPRESENTABLE) == 6
    assert len(LOCKED_TASKS) == 18
    assert len(HELD_OUT_SEEDS) == 30
    domains = {spec.domain for spec in LOCKED_REPRESENTABLE}
    assert domains == {"mechanics", "fluid", "thermal_wave", "orbital"}
    for spec in DEV_TASKS + LOCKED_TASKS:
        assert bounds_are_disjoint(spec)
        assert spec.noise_scale == 1e-4
    for spec in DEV_TASKS + LOCKED_REPRESENTABLE:
        assert reference_in_grammar(spec)
    for spec in LOCKED_UNREPRESENTABLE:
        assert spec.reference is None
        assert not reference_in_grammar(spec)


def test_sealed_reference_blocks_held_out_targets() -> None:
    visible, hidden = make_trial(LOCKED_REPRESENTABLE[0], HELD_OUT_SEEDS[0])
    assert hidden.sealed is True
    with pytest.raises(RuntimeError, match="sealed"):
        _ = hidden.y_test
    with pytest.raises(RuntimeError, match="sealed"):
        _ = hidden.test_rows
    with pytest.raises(RuntimeError, match="sealed"):
        _ = hidden.canonical
    assert not hasattr(visible, "y_test")
    assert not hasattr(visible, "test_rows")
    digest = prediction_digest("dim_symbolic_abstain", visible.seed, visible.task_id, "x", 1.0)
    hidden.unlock(digest)
    assert hidden.sealed is False
    assert len(hidden.y_test) == 32
    assert len(hidden.test_rows) == 32


def test_unlock_requires_a_digest() -> None:
    hidden = HiddenReference(
        task_id="x",
        task_index=0,
        canonical_name="c",
        coefficient=1.0,
        test_rows=(),
        y_test=(),
        role="representable",
        monomial=True,
    )
    with pytest.raises(RuntimeError):
        hidden.unlock("short")


def test_budget_cap_and_no_test_leakage_on_one_trial() -> None:
    library = verified_development_library()
    visible, hidden = make_trial(LOCKED_REPRESENTABLE[0], HELD_OUT_SEEDS[0])
    for arm in ARM_NAMES:
        source = visible
        if arm == "shuffled_target_control":
            source, hidden = make_trial(
                LOCKED_REPRESENTABLE[0],
                HELD_OUT_SEEDS[0],
                shuffle_targets=True,
            )
        prediction = run_arm(arm, source, 0.05, library)
        assert prediction.evaluations <= B_EQUAL
        assert hidden.sealed is True
        digest = prediction_digest(
            arm,
            source.seed,
            source.task_id,
            prediction.canonical,
            prediction.coefficient,
        )
        assert len(digest) == 64
        hidden.unlock(digest)
        hidden = make_trial(LOCKED_REPRESENTABLE[0], HELD_OUT_SEEDS[0])[1]


def test_unrepresentable_and_shuffled_controls_abstain_on_one_seed() -> None:
    library = verified_development_library()
    tau = 0.05
    for spec in LOCKED_UNREPRESENTABLE:
        visible, hidden = make_trial(spec, HELD_OUT_SEEDS[0])
        dim = run_arm("dim_symbolic_abstain", visible, tau, library)
        ridge = run_arm("log_linear_ridge_abstain", visible, tau, library)
        always = run_arm("always_predict_no_abstain", visible, tau, library)
        assert dim.abstained is True
        assert ridge.abstained is True
        assert always.abstained is False
        digest = prediction_digest(
            dim.arm, visible.seed, visible.task_id, dim.canonical, dim.coefficient
        )
        hidden.unlock(digest)
    visible, hidden = make_trial(
        LOCKED_REPRESENTABLE[0],
        HELD_OUT_SEEDS[0],
        shuffle_targets=True,
    )
    shuffled = run_arm("shuffled_target_control", visible, tau, library)
    assert shuffled.abstained is True
    digest = prediction_digest(
        shuffled.arm,
        visible.seed,
        visible.task_id,
        shuffled.canonical,
        shuffled.coefficient,
    )
    hidden.unlock(digest)


def test_cluster_level_ci_sanity() -> None:
    family = [0.4, 0.5, 0.3, 0.6, 0.45, 0.55, 0.35, 0.5, 0.4, 0.48, 0.52, 0.47]
    interval = bootstrap_mean_ci(family, seed=47047901)
    assert interval["n"] == 12
    assert interval["ci_low"] is not None and interval["ci_high"] is not None
    mean = interval["mean"]
    low = interval["ci_low"]
    high = interval["ci_high"]
    assert mean is not None and low is not None and high is not None
    assert low < mean < high
    assert low > 0.0
    empty = bootstrap_mean_ci([], seed=1)
    assert empty["mean"] is None
    wilcoxon = wilcoxon_signed_rank(family)
    assert wilcoxon["n"] == 12
    assert wilcoxon["p_two_sided"] is not None
    assert wilcoxon["p_two_sided"] < 0.05


def test_outcome_rules() -> None:
    above = {"mean": 0.4, "ci_low": 0.2, "ci_high": 0.6}
    below = {"mean": -0.2, "ci_low": -0.4, "ci_high": -0.1}
    empty = {"mean": None, "ci_low": None, "ci_high": None}
    assert outcome_h1(above, 0.8, 0.5) == "PASS"
    assert outcome_h1(below, 0.8, 0.5) == "FAIL"
    assert outcome_h1(above, 0.4, 0.5) == "FAIL"
    assert outcome_h1(empty, 0.8, 0.5) == "NO_RESONANT_ESTIMATE"
    assert outcome_h2(0.95, 0.92, 0.05, 0.08, 1.0) == "PASS"
    assert outcome_h2(0.80, 0.92, 0.20, 0.08, 1.0) == "FAIL"
    assert outcome_h3(below, {"mean": -1.0, "ci_low": -2.0, "ci_high": 0.0}) == "NOT_SUPPORTED"
    assert outcome_h3(above, {"mean": -1.0, "ci_low": -2.0, "ci_high": 0.0}) == "PASS"
    assert outcome_h3(above, {"mean": 3.0, "ci_low": 1.0, "ci_high": 4.0}) == "NOT_SUPPORTED"


def test_preregistration_states_rules_without_reserved_support_words() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "47047001" in text and "47047010" in text
    assert "47047201" in text and "47047230" in text
    assert "1e-4" in text
    assert "1e-2" in text
    assert "B_EQUAL = 320" in text
    assert "joules" in text
    assert "Batch 08 remains an open research stage" in text


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "independent_generalization" not in source


def test_harness_does_not_import_runtime_or_network() -> None:
    forbidden = (
        "article_xix",
        "lattice_constants",
        "garvis",
        "requests",
        "urllib",
        "socket",
        "http",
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


def test_sha256sums_lock_the_harness() -> None:
    verify_sha256sums(_PKG)
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    names = [line.split(maxsplit=1)[1].strip() for line in listing.splitlines() if line.strip()]
    assert tuple(names) == HASHED_FILES


def test_committed_results_if_present() -> None:
    results_path = _PKG / "results.json"
    summary_path = _PKG / "SUMMARY.txt"
    if not results_path.exists() or not summary_path.exists():
        pytest.skip("held-out results are committed after preregistration")
    report: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    summary = summary_path.read_text(encoding="utf-8")
    assert report["protocol_integrity"] in {"PASS", "FAIL"}
    assert f"protocol_integrity: {report['protocol_integrity']}" in summary
    for key in ("h1", "h2", "h3"):
        outcome = report[key]["outcome"]
        assert outcome in _LABELS
        assert f"{key}_outcome: {outcome}" in summary
        if outcome != "PASS":
            assert report[key]["text"] in summary
    assert "cluster_adjusted" in report["h1"]["knn_contrast"]
    assert "naive_trial_level" in report["h1"]["knn_contrast"]
    assert "h1_ridge_cluster_ci_low:" in summary
    assert "h1_ridge_naive_ci_low:" in summary
    assert "h3_naive_ci_low:" in summary
    assert "h3_waste_cluster_ci_low:" in summary
    assert "h3_waste_naive_ci_low:" in summary
    assert "h3_locked_representable_families_with_offered_primitive:" in summary
    for arm in ARM_NAMES:
        block = report["arms"][arm]
        assert "error_distribution_non_abstained" in block
        assert "latency" in block
        assert "wasted" in block
        assert block["max_evaluations"] <= B_EQUAL
    assert report["measured_joules"] is None
    assert "joule" not in summary.lower()
    assert report["shuffled_false_prediction"] <= 0.02 or report["protocol_integrity"] == "FAIL"


def test_family_pairing_uses_independent_families() -> None:
    from research.independent_generalization.analysis import TrialRecord

    left = [
        TrialRecord(
            "a",
            1,
            10,
            "pendulum_period",
            "representable",
            True,
            False,
            True,
            0.0,
            10,
            1.0,
            "a" * 64,
            False,
        ),
        TrialRecord(
            "a",
            2,
            10,
            "pendulum_period",
            "representable",
            True,
            False,
            True,
            0.0,
            10,
            1.0,
            "b" * 64,
            False,
        ),
        TrialRecord(
            "a",
            1,
            11,
            "spring_frequency",
            "representable",
            True,
            False,
            False,
            0.2,
            10,
            1.0,
            "c" * 64,
            True,
        ),
    ]
    right = [
        TrialRecord(
            "b",
            1,
            10,
            "pendulum_period",
            "representable",
            True,
            True,
            False,
            None,
            10,
            1.0,
            "d" * 64,
            True,
        ),
        TrialRecord(
            "b",
            2,
            10,
            "pendulum_period",
            "representable",
            True,
            True,
            False,
            None,
            10,
            1.0,
            "e" * 64,
            True,
        ),
        TrialRecord(
            "b",
            1,
            11,
            "spring_frequency",
            "representable",
            True,
            True,
            False,
            None,
            10,
            1.0,
            "f" * 64,
            True,
        ),
    ]
    diffs = paired_family_diffs(left, right, value="selective")
    assert diffs == [1.0, 0.0]
