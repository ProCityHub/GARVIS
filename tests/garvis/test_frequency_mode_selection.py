"""Deterministic tests for the Chapter 49 frequency-mode selection study."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from research.frequency_mode_selection.analysis import (
    bootstrap_mean_ci,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    outcome_h5,
    paired_world_diffs,
    wilcoxon_signed_rank,
)
from research.frequency_mode_selection.modes import (
    MODE_HYBRID,
    MODE_SPECTRAL,
    MODE_TEMPORAL,
    OpCounter,
    run_mode,
)
from research.frequency_mode_selection.router import (
    ARM_ADAPTIVE,
    ARM_SHUFFLED,
    ARM_SPECTRAL,
    Gate,
    ReliabilityTable,
    extract_features,
    feedback_mode,
    run_arm,
)
from research.frequency_mode_selection.run_experiment import HASHED_FILES, verify_sha256sums
from research.frequency_mode_selection.signals import (
    HELD_OUT_SEEDS,
    N_SAMPLES,
    N_WORLDS,
    REGIME_NOISE,
    SIGNALS_PER_EPISODE,
    TOLERANCE_HZ,
    TUNING_SEEDS,
    WORLDS,
    HiddenReference,
    generate_signal,
    prediction_digest,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "frequency_mode_selection"
_LABELS = {"PASS", "FAIL", "NOT_SUPPORTED", "NO_RESONANT_ESTIMATE"}
_GATE = Gate(0.62, 0.42, 0.14)


def test_world_and_seed_design() -> None:
    assert len(WORLDS) == N_WORLDS == 24
    assert len(HELD_OUT_SEEDS) == 5
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert SIGNALS_PER_EPISODE == 60
    assert TOLERANCE_HZ == 2.0
    bands = {(world.f_min_hz, world.f_max_hz) for world in WORLDS}
    assert len(bands) == 4
    assert {world.noise_floor for world in WORLDS} == {0.06, 0.18}
    assert {world.jitter_scale for world in WORLDS} == {0.0, 0.18, 0.42}


def test_generation_is_deterministic() -> None:
    first, hidden_a = generate_signal(WORLDS[3], HELD_OUT_SEEDS[0], 7)
    second, hidden_b = generate_signal(WORLDS[3], HELD_OUT_SEEDS[0], 7)
    assert first.samples == second.samples
    assert first.timestamps == second.timestamps
    digest = prediction_digest("probe", 3, HELD_OUT_SEEDS[0], 7, True, None, "none")
    revealed_a = hidden_a.reveal(digest)
    revealed_b = hidden_b.reveal(digest)
    assert revealed_a == revealed_b


def test_sealed_reference_blocks_ground_truth() -> None:
    visible, hidden = generate_signal(WORLDS[0], HELD_OUT_SEEDS[0], 0)
    assert hidden.revealed is False
    with pytest.raises(RuntimeError, match="prediction hash"):
        hidden.reveal("short")
    assert not hasattr(visible, "reference_hz")
    assert not hasattr(visible, "regime")
    digest = prediction_digest(
        ARM_SPECTRAL,
        visible.world_id,
        visible.seed,
        visible.signal_index,
        False,
        20.0,
        MODE_SPECTRAL,
    )
    revealed = hidden.reveal(digest)
    assert hidden.revealed is True
    assert revealed.determinate is True
    assert revealed.reference_hz is not None


def test_unlock_requires_a_digest() -> None:
    hidden = HiddenReference(
        regime=REGIME_NOISE,
        determinate=False,
        ambiguous=True,
        reference_hz=None,
        world_id=0,
        seed=1,
        signal_index=48,
    )
    with pytest.raises(RuntimeError):
        hidden.reveal("not-a-digest")


def test_explicit_op_accounting_includes_router_and_modes() -> None:
    visible, hidden = generate_signal(WORLDS[1], TUNING_SEEDS[0], 0)
    counter = OpCounter()
    features = extract_features(visible.timestamps, visible.samples, counter)
    assert features.ops > N_SAMPLES
    assert counter.total == features.ops
    spectral = run_mode(MODE_SPECTRAL, visible.timestamps, visible.samples, OpCounter())
    temporal = run_mode(MODE_TEMPORAL, visible.timestamps, visible.samples, OpCounter())
    hybrid = run_mode(MODE_HYBRID, visible.timestamps, visible.samples, OpCounter())
    assert spectral.ops > 0
    assert temporal.ops > 0
    assert hybrid.ops > spectral.ops
    assert hybrid.ops > temporal.ops
    table = ReliabilityTable()
    prediction = run_arm(
        ARM_ADAPTIVE,
        visible.timestamps,
        visible.samples,
        _GATE,
        table,
        visible.world_id,
        visible.seed,
        visible.signal_index,
    )
    assert prediction.ops > prediction.router_ops > 0
    digest = prediction_digest(
        ARM_ADAPTIVE,
        visible.world_id,
        visible.seed,
        visible.signal_index,
        prediction.abstained,
        prediction.frequency_hz,
        prediction.mode,
    )
    hidden.reveal(digest)


def test_adaptive_abstains_on_noise_fixture() -> None:
    table = ReliabilityTable()
    abstained = 0
    total = 0
    for index in range(48, 60):
        visible, hidden = generate_signal(WORLDS[0], TUNING_SEEDS[0], index)
        prediction = run_arm(
            ARM_ADAPTIVE,
            visible.timestamps,
            visible.samples,
            _GATE,
            table,
            visible.world_id,
            visible.seed,
            visible.signal_index,
        )
        digest = prediction_digest(
            ARM_ADAPTIVE,
            visible.world_id,
            visible.seed,
            visible.signal_index,
            prediction.abstained,
            prediction.frequency_hz,
            prediction.mode,
        )
        revealed = hidden.reveal(digest)
        assert revealed.regime == REGIME_NOISE
        total += 1
        if prediction.abstained:
            abstained += 1
            assert prediction.frequency_hz is None
    assert total == 12
    assert abstained >= 10


def test_null_control_permutes_feedback_mode() -> None:
    selected = MODE_SPECTRAL
    seen = {
        feedback_mode(ARM_SHUFFLED, selected, world_id=2, seed=HELD_OUT_SEEDS[1], index=index)
        for index in range(30)
    }
    assert seen <= {MODE_SPECTRAL, MODE_TEMPORAL, MODE_HYBRID}
    assert len(seen) >= 2
    kept = feedback_mode(ARM_ADAPTIVE, selected, world_id=2, seed=HELD_OUT_SEEDS[1], index=4)
    assert kept == selected


def test_cluster_level_ci_sanity() -> None:
    world = [0.4, 0.5, 0.3, 0.6, 0.45, 0.55, 0.35, 0.5, 0.4, 0.48, 0.52, 0.47]
    interval = bootstrap_mean_ci(world, seed=49049901)
    assert interval["n"] == 12
    mean = interval["mean"]
    low = interval["ci_low"]
    high = interval["ci_high"]
    assert mean is not None and low is not None and high is not None
    assert low < mean < high
    assert low > 0.0
    empty = bootstrap_mean_ci([], seed=1)
    assert empty["mean"] is None
    wilcoxon = wilcoxon_signed_rank(world)
    assert wilcoxon["n"] == 12
    assert wilcoxon["p_two_sided"] is not None
    assert wilcoxon["p_two_sided"] < 0.05


def test_outcome_rules() -> None:
    below = {
        "cluster_adjusted": {"mean": -10.0, "ci_low": -12.0, "ci_high": -8.0},
        "wilcoxon_world": {"p_two_sided": 0.001},
    }
    above = {
        "cluster_adjusted": {"mean": 0.2, "ci_low": 0.1, "ci_high": 0.3},
        "wilcoxon_world": {"p_two_sided": 0.001},
    }
    overlap = {
        "cluster_adjusted": {"mean": 0.01, "ci_low": -0.02, "ci_high": 0.04},
        "wilcoxon_world": {"p_two_sided": 0.4},
    }
    assert outcome_h1(below, below, 0.90, 0.88) == "PASS"
    assert outcome_h1(above, below, 0.90, 0.88) == "FAIL"
    assert outcome_h2(above, above) == "PASS"
    assert outcome_h2(overlap, above) == "FAIL"
    assert outcome_h3(0.95, 0.02) == "PASS"
    assert outcome_h3(0.80, 0.02) == "FAIL"
    assert outcome_h4(above, overlap) == "PASS"
    assert outcome_h4(overlap, overlap) == "FAIL"
    assert outcome_h5(-100.0, 0.90, 0.80, 0.20, 0.15) == "PASS"
    assert outcome_h5(10.0, 0.90, 0.80, 0.20, 0.15) == "NOT_SUPPORTED"


def test_preregistration_states_rules_without_reserved_support_words() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "49049001" in text and "49049003" in text
    assert "49049101" in text and "49049105" in text
    assert "2.0" in text
    assert "joules" in text
    assert "AMBIGUOUS" in text
    assert "P-FMS-049" in text


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "frequency_mode_selection" not in source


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
    for key in ("h1", "h2", "h3", "h4", "h5"):
        outcome = report[key]["outcome"]
        assert outcome in _LABELS
        assert f"{key}_outcome: {outcome}" in summary
        if outcome != "PASS":
            assert report[key]["text"] in summary
    assert "cluster_adjusted" in report["h1"]["ops_vs_hybrid"]
    assert "naive_trial_level" in report["h1"]["ops_vs_hybrid"]
    assert report["measured_joules"] is None
    assert "joule" not in summary.lower()
    for arm, block in report["arms"].items():
        assert block["n"] == 7200
        assert "latency" in block
        del arm


def test_world_pairing_uses_independent_worlds() -> None:
    from research.frequency_mode_selection.analysis import TrialRecord

    left = [
        TrialRecord(
            "a",
            0,
            1,
            0,
            "stationary_harmonic",
            True,
            False,
            True,
            20.0,
            20.0,
            10,
            2,
            1.0,
            "a" * 64,
            "m",
            5.0,
        ),
        TrialRecord(
            "a",
            0,
            2,
            0,
            "stationary_harmonic",
            True,
            False,
            True,
            20.0,
            20.0,
            10,
            2,
            1.0,
            "b" * 64,
            "m",
            5.0,
        ),
        TrialRecord(
            "a",
            1,
            1,
            0,
            "stationary_harmonic",
            True,
            False,
            False,
            30.0,
            20.0,
            10,
            2,
            1.0,
            "c" * 64,
            "m",
            5.0,
        ),
    ]
    right = [
        TrialRecord(
            "b",
            0,
            1,
            0,
            "stationary_harmonic",
            True,
            False,
            False,
            10.0,
            20.0,
            10,
            2,
            1.0,
            "d" * 64,
            "m",
            5.0,
        ),
        TrialRecord(
            "b",
            0,
            2,
            0,
            "stationary_harmonic",
            True,
            False,
            False,
            10.0,
            20.0,
            10,
            2,
            1.0,
            "e" * 64,
            "m",
            5.0,
        ),
        TrialRecord(
            "b",
            1,
            1,
            0,
            "stationary_harmonic",
            True,
            False,
            True,
            20.0,
            20.0,
            10,
            2,
            1.0,
            "f" * 64,
            "m",
            5.0,
        ),
    ]
    diffs = paired_world_diffs(left, right, value="determinate_correct")
    assert diffs == [1.0, -1.0]
