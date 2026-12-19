"""Deterministic tests for the Chapter 36 recursive invention experiment."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from research.dimensional_symbolic.grammar import binary, canonical, unary, var
from research.dimensional_symbolic.si_dimensions import identities_exact, identity_report
from research.recursive_invention.analysis import (
    bootstrap_mean_ci,
    outcome_h1,
    outcome_h2,
    outcome_h3,
)
from research.recursive_invention.library import (
    expanded_canonical,
    primitive_expr,
    rewrite_exp,
    shuffled_macro,
)
from research.recursive_invention.run_experiment import (
    HASHED_FILES,
    build_report,
    render_report,
    render_summary,
    verify_sha256sums,
    verify_stage1,
)
from research.recursive_invention.schedules import B_MAX, largest_remainder, static_schedule
from research.recursive_invention.tasks import (
    HELD_OUT_SEEDS,
    STAGE1_TASKS,
    STAGE2_TASKS,
    TUNING_SEEDS,
    bounds_are_disjoint,
    make_trial,
    reference_skeleton,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "recursive_invention"
_LABELS = {"VERIFIED", "NOT_SUPPORTED", "NO_RESONANT_ESTIMATE"}


def _interval(mean: float, low: float, high: float) -> dict[str, float]:
    return {"mean": mean, "ci_low": low, "ci_high": high}


def _empty() -> dict[str, None]:
    return {"mean": None, "ci_low": None, "ci_high": None}


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    verify_sha256sums(_PKG)
    first = build_report()
    second = build_report()
    assert render_report(first) == render_report(second)
    rendered = render_report(first)
    assert rendered.endswith("\n")
    assert json.loads(rendered) == first
    return first


def test_si_identities_are_exact() -> None:
    report = identity_report()
    assert report["all_exact"] is True
    assert identities_exact()
    assert report["base_order"] == ["L", "M", "T", "I", "Theta", "N", "J"]


def test_schedules_sum_to_the_cap() -> None:
    for name in ("Fixed", "Linear", "Fib", "Exp"):
        chunks = static_schedule(name, B_MAX)
        assert sum(chunks) == B_MAX
        assert len(chunks) == 10
        assert all(chunk >= 1 for chunk in chunks)
    assert sum(largest_remainder((1, 2, 3), 10)) == 10


def test_exp_rewrite_matches_the_rc_skeleton() -> None:
    decay = STAGE2_TASKS[1].reference
    alias = binary("div", var("V0"), unary("exp", primitive_expr("P5")))
    assert expanded_canonical(alias, {"P5": primitive_expr("P5")}) == reference_skeleton(
        STAGE2_TASKS[1]
    )
    assert canonical(rewrite_exp(alias)) == canonical(rewrite_exp(decay))


def test_stage1_verifies_on_a_tuning_seed() -> None:
    macros, ledger, problems = verify_stage1(TUNING_SEEDS[0])
    assert problems == []
    assert len(macros) == 5
    assert [entry.status for entry in ledger] == ["VERIFIED"] * 5
    assert ledger[0].previous_hash == "0" * 64
    assert ledger[1].previous_hash == ledger[0].entry_hash


def test_c5_offers_no_stage1_macro() -> None:
    from research.recursive_invention.library import macros_for_task, primitive_macro

    spec = next(item for item in STAGE2_TASKS if item.task_id == "C5")
    primitives = tuple(primitive_macro(name) for name in ("P1", "P2", "P3", "P4", "P5"))
    offered = macros_for_task(spec.variables, primitives)
    assert spec.variables == ("V", "R")
    assert offered == ()


def test_bounds_and_seed_split() -> None:
    for spec in (*STAGE1_TASKS, *STAGE2_TASKS):
        assert bounds_are_disjoint(spec)
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert len(HELD_OUT_SEEDS) >= 30
    visible, hidden = make_trial(STAGE2_TASKS[0], TUNING_SEEDS[0])
    assert visible.task_id == hidden.task_id
    assert not hasattr(visible, "canonical")


def test_shuffled_macros_match_dimension_and_differ() -> None:
    spec = STAGE2_TASKS[0]
    from research.dimensional_symbolic.si_dimensions import ENERGY, same

    shuffled = shuffled_macro("P3", spec.variables, spec.env())
    assert shuffled.macro_id == "S3"
    assert same(shuffled.dimension, ENERGY)
    assert expanded_canonical(shuffled.expr, {}) != expanded_canonical(primitive_expr("P3"), {})


def test_preregistration_states_rules_without_outcome_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "36036001" in text and "36036010" in text
    assert "36036201" in text and "36036230" in text
    assert "1500" in text
    assert "joules" in text


def test_src_does_not_import_the_harness_or_change_the_canonical_score() -> None:
    scoring = (_REPO / "src" / "garvis" / "lattice_body" / "scoring.py").read_text(encoding="utf-8")
    article = (_REPO / "src" / "garvis" / "article_xix_math.py").read_text(encoding="utf-8")
    assert 'FORMULA = "C = O^1 * A^(1/phi) * B^(1/phi^2)"' in scoring
    assert "PHI = (1 + sqrt(5)) / 2" in article
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "recursive_invention" not in source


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


def test_outcome_rules() -> None:
    above = _interval(0.4, 0.2, 0.6)
    below = _interval(-0.5, -0.8, -0.2)
    crosses = _interval(0.1, -0.1, 0.2)
    empty = _empty()
    assert outcome_h1(above, below, below, above) == "VERIFIED"
    assert outcome_h1(crosses, below, below, above) == "VERIFIED"
    assert outcome_h1(crosses, crosses, below, above) == "NOT_SUPPORTED"
    assert outcome_h1(above, below, empty, above) == "NO_RESONANT_ESTIMATE"
    assert outcome_h2(0.0, 0.0) == "VERIFIED"
    assert outcome_h2(0.03, 0.0) == "NOT_SUPPORTED"
    assert outcome_h2(None, 0.0) == "NO_RESONANT_ESTIMATE"
    wins_r = [above, above, above, above]
    wins_e = [below, below, below, below]
    assert outcome_h3(wins_r, wins_e) == "VERIFIED"
    assert outcome_h3([above, above, above, crosses], wins_e) == "NOT_SUPPORTED"
    assert outcome_h3(wins_r, [below, below, below, empty]) == "NO_RESONANT_ESTIMATE"
    assert bootstrap_mean_ci([], seed=1)["mean"] is None


def test_sha256sums_lock_the_harness() -> None:
    verify_sha256sums(_PKG)
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    names = [line.split(maxsplit=1)[1].strip() for line in listing.splitlines() if line.strip()]
    assert tuple(names) == HASHED_FILES


def test_held_out_report(report: dict[str, Any]) -> None:
    assert report["status"] == "HYPOTHESIS_UNDER_TEST"
    assert report["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert report["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert report["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert report["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert report["epistemic_status"]["energy_savings"] == "NOT_CLAIMED"
    assert report["epistemic_status"]["fibonacci_superiority"] == "NOT_CLAIMED"
    assert report["epistemic_status"]["unrestricted_mathematical_invention"] == "NOT_CLAIMED"
    assert report["energy_conversion"] == "NOT_PERFORMED"
    assert report["wall_clock"]["included_in_this_json"] is False
    assert report["wall_clock"]["unit"] == "seconds"
    assert report["canonical_modified"] is False
    assert report["network_calls"] is False
    assert report["runtime_import"] is False
    sanity = report["sanity"]
    assert sanity["identity_check"] == "PASS"
    assert sanity["instrument_check"] == "PASS"
    assert sanity["hash_before_unseal_check"] == "PASS"
    assert sanity["budget_conservation_check"] == "PASS"
    assert sanity["oracle_check"] == "PASS"
    assert sanity["shuffled_target_check"] == "PASS"
    assert sanity["valid"] is True
    assert report["hypotheses_reported"] is True
    assert sanity["instrument_problems"] == []
    summary = render_summary(report, 1.25)
    assert "wall_clock_seconds: 1.250000" in summary
    assert "energy_conversion: not_performed" in summary
    assert "joule" not in summary.lower()
    for key in ("h1", "h2", "h3"):
        outcome = report[key]["outcome"]
        assert outcome in _LABELS
        assert f"{key}_outcome: {outcome}" in summary
    rendered = json.dumps(report)
    assert "to_joules" not in rendered
    assert "watt" not in rendered.lower()
