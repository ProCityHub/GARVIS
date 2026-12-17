"""Deterministic tests for the Chapter 31 escalation ablation."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from research.escalation_ablation.analysis import (
    TrialRecord,
    apply_budget_mask,
    auroc,
    bootstrap_mean_ci,
    brier_score,
    budget_mask,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    shuffle_band_ok,
    shuffled_accuracy,
)
from research.escalation_ablation.arms import A0, decide, fourier_power, recognize
from research.escalation_ablation.run_ablation import (
    HASHED_FILES,
    build_report,
    render_report,
    score_signal,
    verify_sha256sums,
)
from research.escalation_ablation.signals import (
    GRID_HZ,
    HELD_OUT_SEEDS,
    KIND_CLEAR,
    KIND_DUAL,
    KIND_LOW,
    KIND_MISSING,
    KIND_MODERATE,
    N_ORACLE,
    N_PER_SEED,
    N_SAMPLES,
    NYQUIST_BIN,
    ORACLE_SEED,
    SIGNALS_PER_ARM,
    TUNING_SEEDS,
    HiddenReference,
    Threshold,
    generate_signal,
    kind_for,
    prediction_digest,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "escalation_ablation"
_RESULTS = _PKG / "results.json"
_SUMMARY = _PKG / "SUMMARY.txt"
_LABELS = {"VERIFIED", "NOT_SUPPORTED", "NO_RESONANT_ESTIMATE"}


def _trial(**overrides: Any) -> TrialRecord:
    base: dict[str, Any] = {
        "arm": "A0",
        "seed": 1,
        "signal_index": 0,
        "kind": KIND_CLEAR,
        "determinate": True,
        "ambiguous": False,
        "reference_hz": 40.0,
        "prediction_hash": "ab" * 32,
        "abstained": False,
        "frequency_hz": 40.0,
        "tentative_hz": 40.0,
        "correct": True,
        "evaluations": 5,
        "fourier_passes": 1,
        "trigger_score": 0.1,
        "escalated": False,
        "first_pass_hz": 40.0,
        "first_pass_correct": True,
        "reassessment_modes": 0,
        "margin": 0.9,
        "snr": 10.0,
        "gap_hz": 5.0,
    }
    base.update(overrides)
    return TrialRecord(**base)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    first = build_report()
    second = build_report()
    assert render_report(first) == render_report(second)
    rendered = render_report(first)
    assert rendered.endswith("\n")
    assert json.loads(rendered) == first
    return first


def test_seeded_reports_are_byte_identical(report: dict[str, Any]) -> None:
    again = render_report(report)
    assert json.loads(again) == report
    assert again.endswith("\n")


def test_preregistration_states_rules_without_outcome_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "31031001" in text
    assert "31031101" in text
    assert "2" in text
    for seed in (*TUNING_SEEDS, *HELD_OUT_SEEDS):
        assert str(seed) in text
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert len(TUNING_SEEDS) >= 10
    assert len(HELD_OUT_SEEDS) >= 10
    assert SIGNALS_PER_ARM == N_PER_SEED * len(HELD_OUT_SEEDS) >= 2000


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "escalation_ablation" not in source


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


def test_mixture_counts_and_classes() -> None:
    counts = {KIND_CLEAR: 0, KIND_MODERATE: 0, KIND_MISSING: 0, KIND_DUAL: 0, KIND_LOW: 0}
    for index in range(N_PER_SEED):
        counts[kind_for(index)] += 1
    assert counts == {
        KIND_CLEAR: 80,
        KIND_MODERATE: 50,
        KIND_MISSING: 24,
        KIND_DUAL: 24,
        KIND_LOW: 22,
    }
    signal = generate_signal(TUNING_SEEDS[0], 77)
    seal = signal.seal()
    assert "reference" not in repr(seal)
    revealed = seal.reveal(prediction_digest("A0", 1, 77, True, None))
    assert revealed.kind == KIND_DUAL
    assert revealed.ambiguous is True
    assert revealed.determinate is False
    assert revealed.reference_hz is None


def test_reference_stays_hidden_until_the_prediction_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="hidden"):
        HiddenReference(KIND_CLEAR, True, False, 40.0).reveal("not-a-hash")
    order: list[str] = []
    real_digest = prediction_digest
    real_reveal = HiddenReference.reveal

    def _digest(*args: Any, **kwargs: Any) -> str:
        order.append("hash")
        return real_digest(*args, **kwargs)

    def _reveal(self: HiddenReference, prediction_hash: str) -> Any:
        order.append("reveal")
        return real_reveal(self, prediction_hash)

    monkeypatch.setattr(
        "research.escalation_ablation.run_ablation.prediction_digest",
        _digest,
    )
    monkeypatch.setattr(HiddenReference, "reveal", _reveal)
    signal = generate_signal(ORACLE_SEED, 0, profile="oracle")
    record = score_signal("oracle", ORACLE_SEED, 0, signal, A0, Threshold(0.3, 4.0))
    assert order.index("hash") < order.index("reveal")
    assert record.prediction_hash == prediction_digest(
        "oracle",
        ORACLE_SEED,
        0,
        record.abstained,
        record.frequency_hz,
    )
    parameters = inspect.signature(recognize).parameters
    assert "reference_hz" not in parameters
    assert "f0" not in parameters
    assert isinstance(signal.samples, tuple)
    assert len(signal.samples) == N_SAMPLES


def test_close_candidates_abstain_and_are_not_forced() -> None:
    threshold = Threshold(0.05, 1.0)
    close = decide({40: 10.0, 42: 1.0}, threshold)
    assert close.gap_hz == pytest.approx(2.0)
    assert close.abstained is True
    assert close.frequency_hz is None
    separated = decide({40: 10.0, 43: 1.0}, threshold)
    assert separated.abstained is False
    assert separated.frequency_hz == pytest.approx(40.0)


def test_ambiguous_signal_is_retained_without_a_correctness_bit() -> None:
    signal = generate_signal(HELD_OUT_SEEDS[0], 77)
    record = score_signal("A0", HELD_OUT_SEEDS[0], 77, signal, A0, Threshold(0.05, 1.0))
    assert record.ambiguous is True
    assert record.determinate is False
    assert record.reference_hz is None
    assert record.correct is None
    assert record.kind == KIND_DUAL


def test_fourier_impulse_and_on_bin_tone() -> None:
    impulse = [0.0] * N_SAMPLES
    impulse[0] = 1.0
    power = fourier_power(impulse, hann=False)
    assert len(power) == NYQUIST_BIN + 1
    assert power[0] == pytest.approx(1.0)
    assert power[10] == pytest.approx(1.0)
    signal = generate_signal(ORACLE_SEED, 3, profile="oracle")
    raw = recognize(signal.samples, A0, Threshold(0.3, 4.0))
    digest = prediction_digest("oracle", ORACLE_SEED, 3, raw.abstained, raw.frequency_hz)
    revealed = signal.seal().reveal(digest)
    assert raw.abstained is False
    assert raw.frequency_hz == revealed.reference_hz
    assert raw.evaluations == len(GRID_HZ)
    assert raw.fourier_passes == 1
    assert raw.escalated is False


def test_oracle_batch_is_exact() -> None:
    threshold = Threshold(0.3, 4.0)
    hits = 0
    for index in range(N_ORACLE):
        signal = generate_signal(ORACLE_SEED, index, profile="oracle")
        record = score_signal("oracle", ORACLE_SEED, index, signal, A0, threshold)
        if record.correct is True:
            hits += 1
    assert hits == N_ORACLE


def test_shuffled_perfect_predictions_fall_near_chance() -> None:
    references = [float(GRID_HZ[index % len(GRID_HZ)]) for index in range(2000)]
    accuracy = shuffled_accuracy(references, references, [False] * 2000, seed=11)
    assert accuracy is not None
    assert shuffle_band_ok(accuracy)
    untouched = shuffled_accuracy(references, references, [False] * 2000, seed=11)
    assert accuracy == untouched


def test_budget_mask_skips_and_continues_without_reading_labels() -> None:
    assert budget_mask([5, 100, 5], 15) == [True, False, True]
    records = [
        _trial(signal_index=0, evaluations=5, correct=True),
        _trial(signal_index=1, evaluations=100, correct=True),
        _trial(signal_index=2, evaluations=5, correct=True),
    ]
    masked = apply_budget_mask(records, budget_mask([5, 100, 5], 15))
    assert [record.evaluations for record in masked] == [5, 0, 5]
    assert masked[1].abstained is True
    assert masked[1].frequency_hz is None
    assert masked[1].correct is False
    assert sum(record.evaluations for record in masked) <= 15


def test_auroc_brier_and_outcome_rules() -> None:
    assert auroc([0.1, 0.9], [0, 1]) == pytest.approx(1.0)
    assert auroc([0.1, 0.9], [1, 0]) == pytest.approx(0.0)
    assert auroc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
    assert auroc([0.2], [1]) is None
    assert brier_score([0.5], [1]) == pytest.approx(0.25)
    assert brier_score([], []) is None
    above = {"mean": 0.1, "ci_low": 0.02, "ci_high": 0.2, "excludes_zero": True}
    crosses = {"mean": 0.0, "ci_low": -0.01, "ci_high": 0.01, "excludes_zero": False}
    empty = {"mean": None, "ci_low": None, "ci_high": None, "excludes_zero": None}
    assert outcome_h1(above) == "VERIFIED"
    assert outcome_h1(crosses) == "NOT_SUPPORTED"
    assert outcome_h1(empty) == "NO_RESONANT_ESTIMATE"
    assert outcome_h2(crosses, 10, 5) == "VERIFIED"
    assert outcome_h2(above, 10, 5) == "NOT_SUPPORTED"
    assert outcome_h2(crosses, 5, 5) == "NOT_SUPPORTED"
    assert outcome_h2(empty, 10, 5) == "NO_RESONANT_ESTIMATE"
    assert outcome_h3(above, True) == "VERIFIED"
    assert outcome_h3(above, False) == "NO_RESONANT_ESTIMATE"
    assert outcome_h3(crosses, True) == "NOT_SUPPORTED"
    assert outcome_h4(0.70, 30, 30) == "VERIFIED"
    assert outcome_h4(0.69, 30, 30) == "NOT_SUPPORTED"
    assert outcome_h4(None, 100, 100) == "NO_RESONANT_ESTIMATE"
    assert outcome_h4(0.99, 29, 100) == "NO_RESONANT_ESTIMATE"
    blank = bootstrap_mean_ci([])
    assert blank["mean"] is None
    assert blank["excludes_zero"] is None
    point = bootstrap_mean_ci([0.2, 0.2], n_resamples=20, seed=1)
    assert point["ci_low"] == pytest.approx(0.2)
    assert point["ci_high"] == pytest.approx(0.2)


def test_full_run_keeps_protocol_invariants(report: dict[str, Any]) -> None:
    assert report["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert report["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert report["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert report["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert report["network_calls"] is False
    assert report["runtime_import"] is False
    assert report["canonical_modified"] is False
    assert report["energy_conversion"] == "NOT_PERFORMED"
    assert report["costs_are_not_energy"] is True
    assert report["wall_clock"]["included_in_this_json"] is False
    assert report["wall_clock"]["separate_from_accuracy"] is True
    assert report["sanity"]["oracle_check"] == "PASS"
    assert report["sanity"]["oracle_correct"] == N_ORACLE
    assert report["sanity"]["ambiguous_retained"] is True
    assert report["hypotheses_reported"] is report["sanity"]["valid"]
    assert report["c3_matched_cap"]["uses_labels"] is False
    purse = report["c3_matched_cap"]["purse_candidate_peak_evaluations"]
    assert purse == 2000 * len(GRID_HZ)
    for payload in report["arms"]:
        natural = payload["natural"]
        matched = payload["matched_cap"]
        assert "determinate_accuracy" in natural
        assert "candidate_peak_evaluations" in natural["costs"]
        assert "fourier_passes" in natural["costs"]
        assert "determinate_accuracy" not in natural["costs"]
        assert "wall_clock_seconds" not in natural
        assert "wall_clock_seconds" not in natural["costs"]
        assert natural["determinate_n"] == 1300
        assert natural["ambiguous_n"] == 700
        assert natural["ambiguous_n"] + natural["determinate_n"] == 2000
        assert matched["costs"]["candidate_peak_evaluations"] <= purse
    by_name = {payload["arm"]: payload for payload in report["arms"]}
    assert by_name["A0"]["natural"]["costs"]["escalations"] == 0
    assert by_name["A1"]["natural"]["costs"]["escalations"] == 0
    assert by_name["C2"]["natural"]["costs"]["escalations"] == 2000
    assert by_name["A0"]["matched_cap"]["costs"]["candidate_peak_evaluations"] == purse
    assert (
        by_name["A3"]["natural"]["costs"]["escalations"]
        == by_name["C1"]["natural"]["costs"]["escalations"]
    )
    if not report["hypotheses_reported"]:
        for key in ("h1", "h2", "h3", "h4"):
            assert report[key] is None
        return
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        assert isinstance(block, dict)
        assert block["outcome"] in _LABELS
    assert report["h1"]["outcome"] == outcome_h1(report["h1"]["interval"])
    assert report["h2"]["outcome"] == outcome_h2(
        report["h2"]["interval"],
        report["h2"]["natural_evaluations_a3"],
        report["h2"]["natural_evaluations_a0"],
    )
    assert report["h3"]["outcome"] == outcome_h3(
        report["h3"]["interval"],
        report["h3"]["trigger_rates_matched"],
    )
    assert report["h4"]["outcome"] == outcome_h4(
        report["h4"]["auroc"],
        report["h4"]["n_errors"],
        report["h4"]["n_correct"],
    )
    assert report["h1"]["label_uses"] == "matched_cap"
    assert "natural_mean_difference" in report["h1"]
    assert "natural_mean_difference" in report["h2"]
    assert "natural_mean_difference" in report["h3"]
    assert "brier" in report["h4"]
    assert "auroc" in report["h4"]


def test_committed_results_match_the_locked_run(report: dict[str, Any]) -> None:
    committed = json.loads(_RESULTS.read_text(encoding="utf-8"))
    assert committed == report
    summary = _SUMMARY.read_text(encoding="utf-8")
    assert "joule" not in summary.lower()
    assert "wall_clock_seconds:" in summary
    assert "energy_conversion: not_performed" in summary
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        if isinstance(block, dict):
            assert f"{key}_outcome: {block['outcome']}" in summary
        else:
            assert f"{key}_outcome: not_reported" in summary
    assert "lattice_law: HYPOTHESIS_UNDER_TEST" in summary
    assert "scalar_phi_formula: RETRACTED" in summary
    wall_line = next(
        line for line in summary.splitlines() if line.startswith("wall_clock_seconds:")
    )
    accuracy_line = next(
        line for line in summary.splitlines() if line.startswith("determinate_accuracy_A0_natural:")
    )
    assert wall_line != accuracy_line
    assert float(wall_line.split(":", 1)[1]) > 0.0
