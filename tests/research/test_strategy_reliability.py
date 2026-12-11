"""Deterministic tests for the Chapter 32 strategy-reliability harness."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from research.strategy_reliability.calibration import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    book_oracle_floor_check,
    bootstrap_mean_ci,
    brier_score,
    count_undefined,
    expected_calibration_error,
    h2_miscalibration_test,
    h2_power,
    jensen_oracle_floor,
    minimum_n_for_power,
    murphy_decomposition,
    population_brier,
    reliability_slope_intercept,
)
from research.strategy_reliability.estimators import (
    base_rate,
    constant_base_rate,
    constant_half,
    injected_miscalibration,
    jeffreys,
    laplace,
    mle,
    oracle_predictor,
    shifted_probability,
    shuffled_label_predictor,
)
from research.strategy_reliability.run_harness import (
    HASHED_FILES,
    build_report,
    load_manifest,
    render_report,
    run,
    verify_sha256sums,
)

_REPO = Path(__file__).resolve().parents[2]
_HARNESS = _REPO / "research" / "strategy_reliability"


def test_laplace_empty_history_is_one_half() -> None:
    assert laplace(0, 0) == 0.5
    assert laplace(0, 0) == (0 + 1) / (0 + 2)
    assert laplace(20, 20) == pytest.approx(21 / 22)
    assert laplace(3, 5) == pytest.approx(4 / 7)


def test_mle_undefined_stays_undefined() -> None:
    assert mle(0, 0) is None
    assert mle(0, 5) == 0.0
    assert mle(3, 5) == pytest.approx(0.6)
    undefined = brier_score([None], [1])
    assert undefined is None
    assert undefined != 0.0
    # If None were coerced to 0, this mean would be 0.5 instead of 1.
    assert brier_score([None, 1.0], [0, 0]) == pytest.approx(1.0)
    assert count_undefined([None, 1.0]) == 1
    decomposed = murphy_decomposition([None], [1])
    assert decomposed["brier"] is None
    assert decomposed["undefined_count"] == 1
    assert decomposed["identity_gap"] is None


def test_jeffreys_and_injected_clamp() -> None:
    assert jeffreys(0, 0) == 0.5
    assert jeffreys(20, 20) == pytest.approx(20.5 / 21)
    assert shifted_probability(0.95, 0.10) == 1.0
    assert shifted_probability(0.05, -0.10) == 0.0
    assert shifted_probability(0.70, 0.10) == pytest.approx(0.80)
    assert injected_miscalibration(0.95, 0.10, 3) == [1.0, 1.0, 1.0]
    assert oracle_predictor(0.81, 2) == [0.81, 0.81]
    assert constant_half(3) == [0.5, 0.5, 0.5]


def test_empty_base_rate_is_undefined() -> None:
    assert base_rate([]) is None
    assert constant_base_rate([]) is None
    assert constant_base_rate([0, 1, 1]) == pytest.approx([2 / 3, 2 / 3, 2 / 3])


def test_murphy_identity_on_equal_mass_bins() -> None:
    forecasts = [0.2, 0.2, 0.8, 0.8]
    outcomes = [0, 1, 1, 1]
    parts = murphy_decomposition(forecasts, outcomes, n_bins=2)
    assert parts["brier"] == pytest.approx(0.19)
    assert parts["reliability"] == pytest.approx(0.065)
    assert parts["resolution"] == pytest.approx(0.0625)
    assert parts["uncertainty"] == pytest.approx(0.1875)
    assert parts["within_bin_forecast_variance"] == pytest.approx(0.0)
    assert parts["within_bin_covariance"] == pytest.approx(0.0)
    assert parts["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    varying = murphy_decomposition([0.2, 0.8], [0, 1], n_bins=1)
    assert varying["brier"] == pytest.approx(0.04)
    assert varying["within_bin_covariance"] == pytest.approx(0.15)
    assert varying["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    reconstructed = (
        parts["reliability"]
        - parts["resolution"]
        + parts["uncertainty"]
        + parts["within_bin_forecast_variance"]
    )
    assert reconstructed == pytest.approx(parts["brier"])
    assert expected_calibration_error(forecasts, outcomes, n_bins=2) == pytest.approx(0.25)


def test_reliability_slope_on_exact_group_rates() -> None:
    calibrated_forecasts = [0.3] * 400 + [0.7] * 400
    calibrated_outcomes = [1] * 120 + [0] * 280 + [1] * 280 + [0] * 120
    calibrated = reliability_slope_intercept(calibrated_forecasts, calibrated_outcomes)
    assert calibrated["slope"] == pytest.approx(1.0, abs=1e-6)
    assert calibrated["intercept"] == pytest.approx(0.0, abs=1e-6)
    assert calibrated["slope_p_value"] is not None
    assert calibrated["slope_p_value"] > 0.05

    overconfident_forecasts = [0.1] * 400 + [0.9] * 400
    overconfident = reliability_slope_intercept(overconfident_forecasts, calibrated_outcomes)
    assert overconfident["slope"] is not None
    assert overconfident["slope"] < 0.6
    assert overconfident["slope_p_value"] is not None
    assert overconfident["slope_p_value"] < 0.05

    flat = reliability_slope_intercept([0.4] * 20, [0, 1] * 10)
    assert flat["slope"] is None
    assert flat["intercept"] is None

    endpoint_forecasts = [0.0] * 400 + [1.0] * 400
    endpoint = reliability_slope_intercept(endpoint_forecasts, calibrated_outcomes)
    assert endpoint["slope"] == pytest.approx(0.06132947, abs=1e-4)
    assert endpoint["converged"] is True
    endpoint_test = h2_miscalibration_test(endpoint_forecasts, calibrated_outcomes)
    assert endpoint_test["method"] == "reliability_slope"
    assert endpoint_test["reject"] is True


def test_h2_power_and_minimum_n() -> None:
    minimum_n = minimum_n_for_power(0.70, 0.80, power_target=0.80, alpha=0.05)
    power_at = h2_power(130, 0.70, 0.80)
    power_below = h2_power(129, 0.70, 0.80)
    assert minimum_n == 130
    assert power_at is not None and power_at >= 0.80
    assert power_below is not None and power_below < 0.80
    assert h2_power(0, 0.70, 0.80) is None
    assert minimum_n_for_power(0.70, 0.70) is None
    assert minimum_n_for_power(0.95, 1.0) == 32
    assert minimum_n_for_power(0.70, 0.80, power_target=0.80, alpha=0.05, n_cap=131) == 130
    detected = h2_miscalibration_test([0.8] * 200, [0] * 100 + [1] * 100)
    assert detected["method"] == "ece_z"
    assert detected["reject"] is True
    calibrated = h2_miscalibration_test([0.5] * 400, [0] * 200 + [1] * 200)
    assert calibrated["reject"] is False
    assert h2_miscalibration_test([None, None], [0, 1])["reject"] is None


def test_negative_controls_do_not_beat_base_rate_and_oracle_is_best() -> None:
    outcomes = [0] * 80 + [1] * 20 + [0] * 20 + [1] * 80
    oracle = [0.2] * 100 + [0.8] * 100
    base = constant_base_rate(outcomes)
    assert base is not None
    half = constant_half(len(outcomes))
    shuffled = shuffled_label_predictor(oracle, seed=32032003)
    oracle_score = brier_score(oracle, outcomes)
    base_score = brier_score(base, outcomes)
    half_score = brier_score(half, outcomes)
    shuffled_score = brier_score(shuffled, outcomes)
    assert oracle_score is not None and base_score is not None
    assert half_score is not None and shuffled_score is not None
    assert oracle_score <= base_score
    assert oracle_score <= half_score
    assert oracle_score <= shuffled_score
    assert half_score >= base_score
    assert shuffled_score >= base_score


def test_bootstrap_is_seeded_and_defaults_to_ten_thousand() -> None:
    first = bootstrap_mean_ci([0.0, 1.0, 0.25])
    second = bootstrap_mean_ci([0.0, 1.0, 0.25])
    assert first == second
    assert first["n_resamples"] == DEFAULT_BOOTSTRAP_RESAMPLES == 10_000
    positive = bootstrap_mean_ci([1.0, 2.0, 3.0])
    assert positive["excludes_zero"] is True
    assert positive["ci_low"] > 0.0
    empty = bootstrap_mean_ci([])
    assert empty["mean"] is None
    assert empty["ci_low"] is None
    assert empty["excludes_zero"] is None
    constant = bootstrap_mean_ci([0.2, 0.2, 0.2], n_resamples=20, seed=1)
    assert constant["ci_low"] == pytest.approx(0.2)
    assert constant["ci_high"] == pytest.approx(0.2)


def test_jensen_floor_does_not_calibrate_the_book() -> None:
    check = book_oracle_floor_check(0.0353)
    assert check["check"] == "PASS"
    assert check["identity_holds"] is True
    assert check["book_20_of_20_status"] == "HYPOTHESIS_UNDER_TEST"
    assert check["floor_matches_laplace_population_brier"] is False
    assert jensen_oracle_floor(21 / 22) == pytest.approx((21 / 22) * (1 / 22))
    p_high = check["p_high"]
    assert population_brier(0.2, p_high) >= 0.0353
    assert population_brier(p_high, p_high) == pytest.approx(0.0353)


def test_preregistration_does_not_apply_outcome_labels() -> None:
    text = (_HARNESS / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "0.0353" in text
    assert "32032001" in text
    assert "168" in text


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "strategy_reliability" not in source


def test_harness_scripts_do_not_import_lattice_runtime() -> None:
    forbidden = ("article_xix", "lattice_constants", "episodes", "filer", "garvis", "src")
    for name in ("estimators.py", "calibration.py", "run_harness.py"):
        tree = ast.parse((_HARNESS / name).read_text(encoding="utf-8"))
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


def test_manifest_matches_code_constants_and_hashes() -> None:
    manifest = load_manifest()
    assert manifest["bootstrap_resamples"] == 10_000
    assert manifest["seeds"]["bootstrap"] == 32_032_004
    assert manifest["alpha"] == pytest.approx(0.05)
    assert manifest["power_target"] == pytest.approx(0.80)
    assert manifest["h2_true_p"] == pytest.approx(0.70)
    assert manifest["h2_forecast"] == pytest.approx(0.80)
    assert manifest["book_20_of_20"]["oracle_floor"] == pytest.approx(0.0353)
    assert manifest["book_20_of_20"]["status"] == "HYPOTHESIS_UNDER_TEST"
    assert manifest["lattice_law_status"] == "HYPOTHESIS_UNDER_TEST"
    assert manifest["scalar_phi_status"] == "RETRACTED"
    assert manifest["p_grid"] == [0.5, 0.7, 0.81, 0.9, 0.95]
    assert manifest["hashed_files"] == list(HASHED_FILES)
    verify_sha256sums()


def test_full_harness_is_deterministic_and_separated() -> None:
    first = run()
    second = build_report()
    assert first == second
    rendered = render_report(first)
    assert json.loads(rendered) == first
    assert first["pooled"] is False
    assert first["separation"]["pooled"] is False
    assert first["separation"]["check"] == "PASS"
    assert "pooled_brier" not in first
    assert first["h1"]["stream"] == "frozen"
    assert first["h1"]["online_included"] is False
    assert first["frozen"]["n_eq_0"]["undefined_mle"] > 0
    assert first["frozen"]["n_eq_0"]["mle_brier"] is None
    assert first["frozen"]["n_eq_0"]["laplace_brier"] is not None
    assert first["online"]["all_prequential"]["n_trials"] > 0
    assert first["frozen"]["n_le_10"]["n_trials"] != first["online"]["n_before_le_10"]["n_trials"]
    assert first["h1"]["outcome"] == "SUPPORTED"
    assert first["h1"]["ci_excludes_zero"] is True
    assert first["h1"]["ci_high"] < 0.0
    assert first["h2"]["outcome"] == "SUPPORTED"
    assert first["h3"]["outcome"] == "SUPPORTED"
    assert first["h2"]["minimum_n"] == 130
    assert first["h1"]["bootstrap_resamples"] == 10_000
    assert first["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert first["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert first["epistemic_status"]["book_20_of_20"] == "HYPOTHESIS_UNDER_TEST"
    assert first["epistemic_status"]["book_20_of_20_marked_calibrated"] is False
    assert first["book_20_of_20"]["marked_calibrated"] is False
    assert first["book_20_of_20"]["jensen_floor"]["check"] == "PASS"
    assert first["book_20_of_20"]["jensen_floor"]["floor_matches_laplace_population_brier"] is False
    assert first["h3"]["oracle_is_best"] is True
    assert first["h3"]["constant_half_does_not_beat_base_rate"] is True
    assert first["h3"]["shuffled_label_does_not_beat_base_rate"] is True
    assert math.isfinite(first["h1"]["mean"])
    for block_name in ("n_le_10", "n_eq_0", "n_eq_200"):
        block = first["frozen"][block_name]
        assert "murphy_laplace" in block
        assert "reliability_laplace" in block
        assert "identity_gap" in block["murphy_laplace"]
    online_block = first["online"]["all_prequential"]
    assert online_block["murphy_laplace"]["n"] == online_block["n_trials"]
    assert first["frozen"]["n_eq_0"]["reliability_laplace"]["slope"] is None
    assert (
        first["online"]["n_before_le_10"]["murphy_laplace"]
        is not first["frozen"]["n_le_10"]["murphy_laplace"]
    )


def test_run_rejects_a_manifest_that_differs_from_the_lock() -> None:
    locked = load_manifest()
    mutated = json.loads(json.dumps(locked))
    mutated["seeds"]["frozen"] = 1
    with pytest.raises(ValueError, match="hash-locked"):
        run(mutated)


def test_shuffled_predictor_preserves_multiset() -> None:
    forecasts = [0.1, 0.2, 0.3, 0.4]
    shuffled = shuffled_label_predictor(forecasts, seed=7)
    assert sorted(shuffled) == forecasts
    assert forecasts == [0.1, 0.2, 0.3, 0.4]
