"""Deterministic tests for the Chapter 34 cross-domain transfer experiment."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from research.cross_domain_transfer.analysis import (
    TaskScore,
    auroc,
    bootstrap_mean_ci,
    brier_score,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    youden_table,
)
from research.cross_domain_transfer.arms import (
    exhaustive_still_contains,
    library_without,
    oracle_search,
    transfer_search,
)
from research.cross_domain_transfer.families import (
    LIMITED_FAMILIES,
    MEMORY_FAMILIES,
    VisibleTask,
    mean_relative_error,
    predict,
    solve_linear_system,
)
from research.cross_domain_transfer.run_transfer import (
    HASHED_FILES,
    build_report,
    render_report,
    render_summary,
    verify_sha256sums,
)
from research.cross_domain_transfer.tasks import (
    HELD_OUT_SEEDS,
    N_PER_SEED,
    SOURCE_DOMAINS,
    SOURCE_SEEDS,
    TARGET_DOMAINS,
    TASKS_PER_ARM,
    TUNING_SEEDS,
    HiddenReference,
    family_for,
    generate_task,
    prediction_digest,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "cross_domain_transfer"
_LABELS = {"VERIFIED", "NOT_SUPPORTED", "NO_RESONANT_ESTIMATE"}


def _score(**overrides: Any) -> TaskScore:
    base: dict[str, Any] = {
        "arm": "T",
        "seed": 1,
        "task_index": 0,
        "family": "reciprocal",
        "in_memory": True,
        "recovered": True,
        "candidates": 1,
        "candidates_to_first_correct": 1,
        "held_out_error": 0.01,
        "abstained": False,
        "gate_score": 0.01,
        "stage": "transfer",
        "prediction_hash": "ab" * 32,
    }
    base.update(overrides)
    return TaskScore(**base)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    first = build_report()
    second = build_report()
    assert render_report(first) == render_report(second)
    rendered = render_report(first)
    assert rendered.endswith("\n")
    assert json.loads(rendered) == first
    return first


def test_preregistration_states_rules_without_outcome_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "34034001" in text and "34034010" in text
    assert "34034101" in text and "34034110" in text
    assert "34034201" in text and "34034210" in text
    assert "0.08" in text
    assert "60%" in text
    assert "0.80" in text
    assert "inverse_sqrt" in text
    assert SOURCE_SEEDS == tuple(range(34034001, 34034011))
    assert TUNING_SEEDS == tuple(range(34034101, 34034111))
    assert HELD_OUT_SEEDS == tuple(range(34034201, 34034211))
    assert set(SOURCE_SEEDS).isdisjoint(TUNING_SEEDS)
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert set(SOURCE_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert len(HELD_OUT_SEEDS) >= 10
    assert TASKS_PER_ARM == N_PER_SEED * len(HELD_OUT_SEEDS) >= 2000
    source_hi = [domain.hi for domain in SOURCE_DOMAINS]
    target_lo = [domain.lo for domain in TARGET_DOMAINS]
    assert max(source_hi) < min(target_lo)


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "cross_domain_transfer" not in source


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


def test_package_does_not_name_an_energy_unit() -> None:
    banned = ("joule", "watt", "kcal")
    for path in _PKG.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".txt", ".json"}:
            continue
        text = path.read_text(encoding="utf-8").lower()
        for word in banned:
            assert word not in text, path.name


def test_hashes_match_the_lock() -> None:
    verify_sha256sums()
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    assert "\r" not in listing
    assert listing.endswith("\n")
    names = [line.split(maxsplit=1)[1] for line in listing.splitlines() if line.strip()]
    assert names == list(HASHED_FILES)


def test_mixture_counts_and_domain_windows() -> None:
    counts = {name: 0 for name in (*MEMORY_FAMILIES, "damped_sinusoid", "logistic")}
    for index in range(N_PER_SEED):
        counts[family_for(index)] += 1
    assert counts == {
        "reciprocal": 48,
        "inverse_sqrt": 40,
        "power": 32,
        "linear": 24,
        "log": 16,
        "damped_sinusoid": 20,
        "logistic": 20,
    }
    windows = [(domain.lo, domain.hi) for domain in SOURCE_DOMAINS + TARGET_DOMAINS]
    for left, right in zip(windows, windows[1:], strict=False):
        assert left[1] <= right[0]


def test_reference_stays_hidden_until_the_prediction_hash() -> None:
    with pytest.raises(RuntimeError, match="hidden"):
        HiddenReference("reciprocal", (1.0,), "src_rad", "rad", True, (1.0,), (1.0,)).reveal("nope")
    task = generate_task(SOURCE_SEEDS[0], 0, SOURCE_DOMAINS)
    visible = task.visible()
    assert not hasattr(visible, "family")
    parameters = inspect.signature(transfer_search).parameters
    assert "family" not in parameters
    assert "params" not in parameters
    blinded = transfer_search(visible, ("reciprocal",))
    digest = prediction_digest(
        "T",
        SOURCE_SEEDS[0],
        0,
        blinded.abstained,
        blinded.family,
        blinded.params,
    )
    revealed = task.seal().reveal(digest)
    assert revealed.family == "reciprocal"
    assert revealed.y_test not in visible


def test_noiseless_reciprocal_is_recovered_by_its_own_family() -> None:
    xs = tuple(0.2 + 0.01 * index for index in range(16))
    ys = tuple(2.5 / x for x in xs)
    task = VisibleTask(xs, ys, xs, ys, xs, 0.05, 0.45)
    found = oracle_search(task, "reciprocal")
    assert found.abstained is False
    assert found.family == "reciprocal"
    assert found.params[0] == pytest.approx(2.5)
    assert mean_relative_error(found.y_hat, ys) < 1e-9


def test_transfer_cannot_emit_a_removed_family() -> None:
    order = library_without("inverse_sqrt", MEMORY_FAMILIES)
    assert "inverse_sqrt" not in order
    assert exhaustive_still_contains("inverse_sqrt")
    assert "inverse_sqrt" not in LIMITED_FAMILIES
    task = generate_task(HELD_OUT_SEEDS[0], 50, TARGET_DOMAINS)
    found = transfer_search(task.visible(), order)
    assert found.family != "inverse_sqrt"


def test_solver_and_outcome_rules() -> None:
    assert solve_linear_system([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0]) == pytest.approx((1.0, 2.0))
    assert solve_linear_system([[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0]) is None
    curve = predict("linear", (1.0, 2.0), (0.0, 1.0), 0.0, 1.0)
    assert curve == pytest.approx((1.0, 3.0))
    assert auroc([0.1, 0.9], [0, 1]) == pytest.approx(1.0)
    assert auroc([0.1, 0.9], [1, 0]) == pytest.approx(0.0)
    assert auroc([0.2], [1]) is None
    assert brier_score([0.5], [1]) == pytest.approx(0.25)
    assert brier_score([], []) is None
    threshold, table = youden_table([0.01, 0.02, 0.4, 0.5], [0, 0, 1, 1], (0.05, 0.10, 0.30))
    assert threshold == pytest.approx(0.30)
    assert len(table) == 3
    above = {"mean": 0.1, "ci_low": 0.02, "ci_high": 0.2}
    inside = {"mean": 0.0, "ci_low": -0.01, "ci_high": 0.01}
    outside = {"mean": 0.05, "ci_low": 0.03, "ci_high": 0.08}
    empty = {"mean": None, "ci_low": None, "ci_high": None}
    assert outcome_h1(inside, 50, 100) == "VERIFIED"
    assert outcome_h1(inside, 70, 100) == "NOT_SUPPORTED"
    assert outcome_h1(outside, 50, 100) == "NOT_SUPPORTED"
    assert outcome_h1(empty, 50, 100) == "NO_RESONANT_ESTIMATE"
    assert outcome_h2(inside, inside, above, above) == "VERIFIED"
    assert outcome_h2(inside, inside, inside, above) == "NOT_SUPPORTED"
    assert outcome_h2(inside, inside, empty, empty) == "NOT_SUPPORTED"
    assert outcome_h2(outside, inside, above, above) == "NO_RESONANT_ESTIMATE"
    assert outcome_h2(empty, inside, above, above) == "NO_RESONANT_ESTIMATE"
    assert outcome_h3(above, inside, 0.80, 30, 30) == "VERIFIED"
    assert outcome_h3(above, {"mean": 0.0, "ci_low": -0.01, "ci_high": 0.03}, 0.90, 30, 30) == (
        "NOT_SUPPORTED"
    )
    assert outcome_h3(inside, inside, 0.90, 30, 30) == "NOT_SUPPORTED"
    assert outcome_h3(above, inside, 0.79, 30, 30) == "NOT_SUPPORTED"
    assert outcome_h3(above, inside, None, 30, 30) == "NO_RESONANT_ESTIMATE"
    assert outcome_h3(above, inside, 0.99, 29, 100) == "NO_RESONANT_ESTIMATE"
    assert outcome_h4(0, {"reciprocal": 10, "log": 4}) == "VERIFIED"
    assert outcome_h4(1, {"reciprocal": 10}) == "NOT_SUPPORTED"
    assert outcome_h4(0, {"reciprocal": 0}) == "NO_RESONANT_ESTIMATE"
    blank = bootstrap_mean_ci([], n_resamples=20, seed=1)
    assert blank["mean"] is None
    point = bootstrap_mean_ci([0.2, 0.2], n_resamples=20, seed=1)
    assert point["ci_low"] == pytest.approx(0.2)
    assert point["ci_high"] == pytest.approx(0.2)


def test_full_run_keeps_protocol_invariants(report: dict[str, Any]) -> None:
    assert report["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert report["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert report["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert report["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert report["epistemic_status"]["fibonacci_superiority"] == "NOT_CLAIMED"
    assert report["network_calls"] is False
    assert report["runtime_import"] is False
    assert report["canonical_modified"] is False
    assert report["energy_conversion"] == "NOT_PERFORMED"
    assert report["costs_are_not_energy"] is True
    assert report["wall_clock"]["included_in_this_json"] is False
    assert report["wall_clock"]["separate_from_recovery"] is True
    assert report["sanity"]["oracle_check"] == "PASS"
    assert report["sanity"]["shuffled_target_check"] == "PASS"
    assert report["sanity"]["valid"] is True
    assert report["hypotheses_reported"] is True
    assert report["limited_search"]["used_in_contrasts"] is False
    assert "inverse_sqrt" not in report["design"]["limited_families"]
    assert set(report["source_ranking"]["order"]) == set(MEMORY_FAMILIES)
    by_name = {payload["arm"]: payload for payload in report["arms"]}
    assert set(by_name) == {"T", "TG", "E", "S", "R", "L", "oracle", "shuffled_target"}
    for payload in report["arms"]:
        assert payload["n"] == TASKS_PER_ARM
        assert "recovery_rate" in payload
        assert "candidates_evaluated" in payload["costs"]
        assert "recovery_rate" not in payload["costs"]
        assert "wall_clock_seconds" not in payload
        assert "wall_clock_seconds" not in payload["costs"]
    assert by_name["L"]["contrast_role"] == "reported_only"
    assert by_name["L"]["superiority_claim"] is False
    ratio = report["h1"]["candidates_t"] / report["h1"]["candidates_e"]
    assert report["h1"]["candidate_ratio"] == pytest.approx(ratio)
    assert report["h1"]["contrast"] == "recovery T minus E"
    assert "L" not in report["h1"]["contrast"]
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        assert isinstance(block, dict)
        assert block["outcome"] in _LABELS
    assert report["h1"]["outcome"] == outcome_h1(
        report["h1"]["interval"],
        report["h1"]["candidates_t"],
        report["h1"]["candidates_e"],
    )
    assert report["h2"]["outcome"] == outcome_h2(
        report["h2"]["recovery_t_minus_s"],
        report["h2"]["recovery_t_minus_r"],
        report["h2"]["cost_s_minus_t"],
        report["h2"]["cost_r_minus_t"],
    )
    gate = report["h3"]["gate"]
    assert report["h3"]["outcome"] == outcome_h3(
        report["h3"]["error_t_minus_e"],
        report["h3"]["error_tg_minus_e"],
        gate["auroc"],
        gate["n_memory_wrong"],
        gate["n_memory_right"],
    )
    assert "brier" in gate
    assert report["h4"]["transfer_attributable_recoveries"] == 0
    assert report["h4"]["outcome"] == outcome_h4(
        report["h4"]["transfer_attributable_recoveries"],
        {family: counts["n"] for family, counts in report["h4"]["by_family"].items()},
    )
    summary = render_summary(report, 1.25)
    assert "joule" not in summary.lower()
    assert "wall_clock_seconds: 1.250000" in summary
    assert "energy_conversion: not_performed" in summary
    assert "lattice_law: HYPOTHESIS_UNDER_TEST" in summary
    assert "scalar_phi_formula: RETRACTED" in summary
    assert "limited_search_used_in_contrasts: false" in summary
    wall_line = next(
        line for line in summary.splitlines() if line.startswith("wall_clock_seconds:")
    )
    recovery_line = next(line for line in summary.splitlines() if line.startswith("recovery_T:"))
    assert wall_line != recovery_line
