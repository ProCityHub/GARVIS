"""Deterministic tests for the Chapter 17 golden-weighting benchmark."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest

from garvis.article_xix_math import ALPHA, BETA, lattice_c
from research.golden_weighting import estimators
from research.golden_weighting.environments import (
    BALANCED,
    CHAPTER_ENVIRONMENTS,
    EVIDENCE_ENVIRONMENTS,
    N_TRANSITIONS,
    NULL_K,
    generate_environment,
)
from research.golden_weighting.estimators import (
    OnlineLogLeastSquares,
    a_only,
    b_only,
    equal,
    golden,
    null_exponent_pairs,
    o_only,
    oracle,
    reversed_golden,
)
from research.golden_weighting.run_benchmark import (
    HASHED_FILES,
    bootstrap_mean_ci,
    build_report,
    render_report,
    squared_errors,
    verify_sha256sums,
)

_REPO = Path(__file__).resolve().parents[2]
_BENCH = _REPO / "research" / "golden_weighting"
_FORBIDDEN_RETYPES = ("sqrt(5)", "1.618", "0.6180339887", "0.3819660112")


@pytest.fixture(scope="module")
def identical_reports() -> dict[str, Any]:
    first = render_report(build_report())
    second = render_report(build_report())
    assert first == second
    assert first.endswith("\n")
    loaded = json.loads(first)
    assert isinstance(loaded, dict)
    return loaded


def test_seeded_reports_are_byte_identical(identical_reports: dict[str, Any]) -> None:
    rendered = render_report(identical_reports)
    loaded = json.loads(rendered)
    assert isinstance(loaded, dict)
    assert rendered == render_report(loaded)
    assert rendered.endswith("\n")


def test_undefined_prediction_is_a_hold_and_not_zero() -> None:
    invalid_inputs = (0.0, -1.0, float("nan"), float("inf"), None, True)
    for invalid in invalid_inputs:
        assert golden(invalid, 1.5, 1.5) is None
        assert golden(1.5, invalid, 1.5) is None
        assert golden(1.5, 1.5, invalid) is None
        assert equal(invalid, 1.5, 1.5) is None
        assert reversed_golden(1.5, invalid, 1.5) is None
        assert a_only(1.5, 1.5, invalid) is None
        assert b_only(invalid, 1.5, 1.5) is None
        assert o_only(1.5, invalid, 1.5) is None
        assert oracle(1.5, 1.5, invalid, 0.5, 0.5) is None

    errors, holds = squared_errors([None], [0.0])
    assert errors == []
    assert holds == 1
    assert squared_errors([None], [0.0])[0] != [0.0]
    defined_zero, defined_holds = squared_errors([0.0], [0.0])
    assert defined_zero == [0.0]
    assert defined_holds == 0
    mixed, mixed_holds = squared_errors([None, 2.0], [5.0, 2.0])
    assert mixed == [0.0]
    assert mixed_holds == 1
    # Scoring the undefined row as a prediction of 0.0 against 5.0 would add 25.
    assert math.fsum(mixed) == 0.0


def test_golden_reads_lattice_c_and_does_not_retype_phi(monkeypatch: pytest.MonkeyPatch) -> None:
    assert estimators.ALPHA is ALPHA
    assert estimators.BETA is BETA
    assert estimators.lattice_c is lattice_c
    observed = golden(2.0, 3.0, 5.0)
    assert observed is not None
    assert observed == lattice_c(2.0, 3.0, 5.0)
    assert reversed_golden(2.0, 3.0, 5.0) == pytest.approx(
        math.exp(math.log(2.0) + BETA * math.log(3.0) + ALPHA * math.log(5.0))
    )
    assert equal(4.0, 4.0, 4.0) == pytest.approx(4.0 * math.sqrt(4.0) * math.sqrt(4.0))

    def _sentinel(_observer: float, _actor: float, _bridge: float) -> float:
        return 123.0

    monkeypatch.setattr(estimators, "lattice_c", _sentinel)
    assert golden(2.0, 3.0, 5.0) == 123.0
    assert oracle(2.0, 3.0, 5.0, ALPHA, BETA) == 123.0

    for name in ("estimators.py", "environments.py", "run_benchmark.py"):
        source = (_BENCH / name).read_text(encoding="utf-8")
        for token in _FORBIDDEN_RETYPES:
            assert token not in source
    tree = ast.parse((_BENCH / "estimators.py").read_text(encoding="utf-8"))
    golden_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "golden"
    )
    calls: list[str] = []
    for child in ast.walk(golden_fn):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            calls.append(child.func.id)
    assert "lattice_c" in calls


def test_checksums_cover_the_frozen_files() -> None:
    verify_sha256sums(_BENCH)
    listing = (_BENCH / "SHA256SUMS").read_text(encoding="utf-8")
    assert "\r" not in listing
    names = [line.split()[1] for line in listing.splitlines() if line.strip()]
    assert names == list(HASHED_FILES)


def test_src_does_not_import_the_benchmark() -> None:
    for path in (_REPO / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "golden_weighting" not in text


def test_harness_and_preregistered_decisions(identical_reports: dict[str, Any]) -> None:
    report = identical_reports
    assert report["record_type"] == "RR"
    assert report["status"] == "HYPOTHESIS_UNDER_TEST"
    assert report["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert report["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert report["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert report["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert report["canonical_modified"] is False
    assert report["episode_replay"] is False
    assert report["harness"]["check"] == "PASS"
    assert report["harness"]["valid"] is True
    assert report["harness"]["oracle_best_everywhere"] is True
    assert report["harness"]["golden_wins_golden_target"] is True
    assert report["harness"]["equal_wins_balanced"] is True

    by_name = {row["environment"]: row for row in report["environments"]}
    assert set(by_name) == set(CHAPTER_ENVIRONMENTS) | {"switching", "heavy-noise"}
    assert by_name["golden-target"]["sign_golden_minus_equal"] == -1
    assert by_name["balanced"]["sign_golden_minus_equal"] == 1
    assert by_name["actor-dominant"]["sign_golden_minus_equal"] == -1
    assert by_name["bridge-dominant"]["sign_golden_minus_equal"] == 1
    for row in report["environments"]:
        assert row["oracle_best"] is True
        assert row["holds"]["golden"] == row["input_undefined"]
        assert row["holds"]["golden"] > 0
        assert row["mse"]["golden"] != 0.0 or row["scored"]["golden"] > 0

    h1 = report["h1"]
    assert h1["environments"] == list(EVIDENCE_ENVIRONMENTS)
    assert "golden-target" not in h1["environments"]
    interval = h1["interval"]
    assert interval["n_resamples"] == 10_000
    assert interval["n"] > 0
    assert h1["evaluated"] is True
    assert h1["outcome"] == ("NOT_SUPPORTED" if interval["favors_golden"] else "SUPPORTED")

    h2 = report["h2"]
    assert h2["k"] == NULL_K
    assert h2["evaluated"] is True
    percentile = h2["null_percentile"]
    assert isinstance(percentile, float)
    assert h2["outcome"] == ("NOT_SUPPORTED" if percentile <= 5.0 else "SUPPORTED")
    assert h2["surprise"] is (percentile <= 5.0)

    h3 = report["h3"]
    assert h3["evaluated"] is True
    assert h3["matches"] == 4
    assert h3["outcome"] == "SUPPORTED"
    assert h3["mismatches"] == []

    h4 = report["h4"]
    assert h4["evaluated"] is True
    assert h4["switching"]["beats_both_fixed"] is True
    assert h4["heavy_noise"]["loses_to_both_fixed"] is True
    assert h4["outcome"] == "SUPPORTED"
    assert h4["switching"]["adaptive"] < h4["switching"]["golden"]
    assert h4["switching"]["adaptive"] < h4["switching"]["equal"]
    assert h4["heavy_noise"]["adaptive"] > h4["heavy_noise"]["golden"]
    assert h4["heavy_noise"]["adaptive"] > h4["heavy_noise"]["equal"]


def test_environment_draws_and_null_pairs_are_seeded() -> None:
    first = generate_environment("balanced")
    second = generate_environment("balanced")
    assert len(first) == N_TRANSITIONS
    assert [(row.observer, row.actor, row.bridge, row.target) for row in first] == [
        (row.observer, row.actor, row.bridge, row.target) for row in second
    ]
    holds = [row for row in first if row.input_undefined]
    assert holds
    assert all(row.target is None for row in holds)
    assert first[24].input_undefined is True
    golden_rows = generate_environment("golden-target")
    defined = next(row for row in golden_rows if not row.input_undefined)
    assert defined.alpha_star == ALPHA
    assert defined.beta_star == BETA
    assert defined.target is not None
    assert defined.observer is not None and defined.actor is not None and defined.bridge is not None
    signal = lattice_c(defined.observer, defined.actor, defined.bridge)
    noise = defined.target - signal
    assert math.isfinite(noise)
    balanced = next(row for row in first if not row.input_undefined)
    assert balanced.alpha_star == BALANCED[0]
    assert balanced.beta_star == BALANCED[1]
    pairs = null_exponent_pairs(NULL_K, 1.0, 17_017_018)
    assert pairs == null_exponent_pairs(NULL_K, 1.0, 17_017_018)
    assert len(pairs) == NULL_K
    assert pairs[0][0] + pairs[0][1] == pytest.approx(1.0)


def test_bootstrap_interval_on_a_fixed_sample() -> None:
    interval = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0], n_resamples=1000, seed=7)
    assert interval["mean"] == pytest.approx(2.5)
    assert interval["ci_low"] < interval["mean"] < interval["ci_high"]
    assert interval["includes_zero"] is False
    empty = bootstrap_mean_ci([])
    assert empty["mean"] is None
    assert empty["mean"] != 0.0
    assert empty["ci_low"] is None


def test_adaptive_predicts_before_it_updates() -> None:
    model = OnlineLogLeastSquares(0.85, 1.0)
    opening = model.coefficients()
    assert opening is not None
    assert opening[0] == pytest.approx(0.5)
    assert opening[1] == pytest.approx(0.5)
    before = model.predict(2.0, 3.0, 5.0)
    model.update(2.0, 3.0, 5.0, None)
    assert model.coefficients() == opening
    model.update(0.0, 3.0, 5.0, 1.0)
    assert model.coefficients() == opening
    model.update(2.0, 3.0, 5.0, 4.0)
    assert model.coefficients() != opening
    assert before == pytest.approx(equal(2.0, 3.0, 5.0))
