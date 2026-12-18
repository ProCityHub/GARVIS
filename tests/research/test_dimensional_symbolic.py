"""Deterministic tests for the Chapter 37 + 35 dimensional symbolic study."""

from __future__ import annotations

import ast
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from research.dimensional_symbolic.analysis import (
    bootstrap_mean_ci,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
)
from research.dimensional_symbolic.grammar import (
    binary,
    canonical,
    compile_expr,
    dimension_of,
    eval_code,
    task_admissible,
    unary,
    var,
)
from research.dimensional_symbolic.run_experiment import (
    HASHED_FILES,
    build_report,
    render_report,
    render_summary,
    verify_sha256sums,
)
from research.dimensional_symbolic.si_dimensions import (
    CAPACITANCE,
    CURRENT,
    ENERGY,
    FREQUENCY,
    INDUCTANCE,
    RESISTANCE,
    TIME,
    VOLTAGE,
    ZERO,
    identities_exact,
    identity_report,
    multiply,
    power,
    same,
)
from research.dimensional_symbolic.tasks import (
    HELD_OUT_SEEDS,
    PHYSICAL_TASKS,
    TASKS,
    TUNING_SEEDS,
    bounds_are_disjoint,
    cap_for,
    reference_index,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "dimensional_symbolic"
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
    assert report["inductance"] == ["2", "1", "-2", "-2", "0", "0", "0"]
    assert report["capacitance"] == ["-2", "-1", "4", "2", "0", "0", "0"]
    lc = multiply(INDUCTANCE, CAPACITANCE)
    assert same(lc, power(TIME, Fraction(2)))
    assert same(power(lc, Fraction(-1, 2)), FREQUENCY)
    cv2 = multiply(CAPACITANCE, power(VOLTAGE, Fraction(2)))
    li2 = multiply(INDUCTANCE, power(CURRENT, Fraction(2)))
    assert same(cv2, ENERGY)
    assert same(li2, ENERGY)
    assert same(multiply(RESISTANCE, CAPACITANCE), TIME)
    assert all(isinstance(component, Fraction) for component in lc)


def test_operation_gates() -> None:
    env = {"t": TIME, "L": INDUCTANCE, "C": CAPACITANCE}
    assert dimension_of(binary("add", var("L"), var("C")), env) is None
    assert dimension_of(unary("exp", var("t")), env) is None
    assert dimension_of(unary("log", var("t")), env) is None
    assert dimension_of(unary("sin", var("t")), env) is None
    assert dimension_of(unary("cos", var("t")), env) is None
    assert dimension_of(unary("exp", binary("div", var("t"), var("t"))), env) == ZERO
    assert dimension_of(unary("log", binary("div", var("t"), var("t"))), env) == ZERO
    ratio = binary("div", var("t"), binary("mul", var("R"), var("C")))
    rc_env = {"t": TIME, "R": RESISTANCE, "C": CAPACITANCE, "V0": VOLTAGE}
    assert dimension_of(ratio, rc_env) == ZERO
    decay = binary("mul", var("V0"), unary("exp", unary("neg", ratio)))
    assert dimension_of(decay, rc_env) == VOLTAGE


def test_sqrt_of_square_keeps_the_absolute_value() -> None:
    signed = binary("sub", var("x"), var("y"))
    absolute = unary("sqrt", unary("square", signed))
    assert canonical(signed) != canonical(absolute)
    assert canonical(absolute).startswith("abs(")


def test_reference_skeletons_match_algebraic_aliases() -> None:
    energy = TASKS[1].reference
    alias = binary("div", var("V"), unary("inv", binary("mul", var("C"), var("V"))))
    negated = binary("mul", unary("neg", binary("mul", var("V"), var("V"))), var("C"))
    assert canonical(energy) == canonical(alias) == canonical(negated)
    resonance = TASKS[0].reference
    swapped = unary("sqrt", unary("inv", binary("mul", var("C"), var("L"))))
    assert canonical(resonance) == canonical(swapped)
    row = {"L": 1.5, "C": 1.25, "R": 1.2, "t": 1.1}
    skeleton = eval_code(compile_expr(resonance), row)
    assert skeleton is not None
    assert skeleton == pytest.approx((row["L"] * row["C"]) ** -0.5)


def test_cap_separates_reference_from_the_unconstrained_prefix() -> None:
    for spec in PHYSICAL_TASKS:
        index = reference_index(spec)
        cap = cap_for(spec.task_index)
        assert index is not None
        assert cap > 0
        assert index >= cap
        assert task_admissible(spec.reference, spec.env(), spec.target)
        assert bounds_are_disjoint(spec)
    assert reference_index(TASKS[4]) is None
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert len(HELD_OUT_SEEDS) >= 30


def test_preregistration_states_rules_without_outcome_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "37037001" in text and "37037010" in text
    assert "37037201" in text and "37037230" in text
    assert "1e-3" in text
    assert "1e-6" in text
    assert "0.10" in text
    assert "tanh" in text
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
        assert "dimensional_symbolic" not in source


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
    assert outcome_h1(above, below, 1.0, 0.0, 1.0, 0.0) == "VERIFIED"
    assert outcome_h1(crosses, below, 1.0, 0.0, 1.0, 0.0) == "NOT_SUPPORTED"
    assert outcome_h1(above, below, 0.2, 0.2, 1.0, 0.0) == "NOT_SUPPORTED"
    assert outcome_h1(empty, below, 1.0, 0.0, 1.0, 0.0) == "NO_RESONANT_ESTIMATE"
    assert outcome_h2(above, above, below, below) == "VERIFIED"
    assert outcome_h2(above, crosses, below, below) == "NOT_SUPPORTED"
    assert outcome_h2(above, above, empty, below) == "NO_RESONANT_ESTIMATE"
    assert outcome_h3(0.0, 0.0, 1.0, 1.0) == "VERIFIED"
    assert outcome_h3(0.1, 0.0, 1.0, 1.0) == "NOT_SUPPORTED"
    assert outcome_h3(0.0, 0.0, 1.0, None) == "NO_RESONANT_ESTIMATE"
    assert outcome_h4(30, 30) == "VERIFIED"
    assert outcome_h4(30, 29) == "NOT_SUPPORTED"
    assert outcome_h4(29, 29) == "NO_RESONANT_ESTIMATE"
    assert outcome_h4(30, None) == "NO_RESONANT_ESTIMATE"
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
    assert report["energy_conversion"] == "NOT_PERFORMED"
    assert report["wall_clock"]["included_in_this_json"] is False
    assert report["wall_clock"]["unit"] == "seconds"
    assert report["canonical_modified"] is False
    assert report["network_calls"] is False
    assert report["runtime_import"] is False
    sanity = report["sanity"]
    assert sanity["identity_check"] == "PASS"
    assert sanity["instrument_check"] == "PASS"
    assert sanity["oracle_check"] == "PASS"
    assert sanity["shuffled_target_check"] == "PASS"
    assert sanity["valid"] is True
    assert report["hypotheses_reported"] is True
    assert sanity["instrument_problems"] == []
    summary = render_summary(report, 1.25)
    assert "wall_clock_seconds: 1.250000" in summary
    assert "energy_conversion: not_performed" in summary
    assert "joule" not in summary.lower()
    for key in ("h1", "h2", "h3", "h4"):
        outcome = report[key]["outcome"]
        assert outcome in _LABELS
        assert f"{key}_outcome: {outcome}" in summary
    h1 = report["h1"]
    assert h1["outcome"] == outcome_h1(
        h1["recovery"],
        h1["nrmse"],
        h1["resonance_recovery_d"],
        h1["resonance_recovery_u"],
        h1["rc_recovery_d"],
        h1["rc_recovery_u"],
    )
    h2 = report["h2"]
    assert h2["outcome"] == outcome_h2(
        h2["recovery_r"],
        h2["recovery_s"],
        h2["evals_r"],
        h2["evals_s"],
    )
    h3 = report["h3"]
    assert h3["outcome"] == outcome_h3(
        h3["recovery_d"],
        h3["recovery_u"],
        h3["retention_d"],
        h3["retention_u"],
    )
    assert h3["recovery_d"] == 0.0
    assert h3["recovery_u"] == 0.0
    assert h3["retention_d"] == 1.0
    assert h3["retention_u"] == 1.0
    h4 = report["h4"]
    assert h4["outcome"] == outcome_h4(h4["n_seeds"], h4["n_pass"])
    assert h4["n_seeds"] == 30
    for spec in TASKS:
        block = next(item for item in report["design"]["tasks"] if item["task_id"] == spec.task_id)
        assert block["reference_in_grammar"] is (spec.role != "negative_a")
        if spec.role == "physical":
            assert block["reference_index"] >= block["cap"]
    rendered = json.dumps(report)
    assert "to_joules" not in rendered
    assert "watt" not in rendered.lower()
