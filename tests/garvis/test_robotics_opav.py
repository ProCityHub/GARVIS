"""Deterministic tests for the Chapter 51 robotics O-P-A-V study.

Live simulation in this module uses tuning seeds only. Held-out seeds are
not opened here.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from research.robotics_opav.analysis import (
    LABEL_NOT_SUPPORTED,
    LABEL_SUPPORTED,
    bootstrap_mean_ci,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    outcome_h5,
    wilcoxon_signed_rank,
)
from research.robotics_opav.controllers import (
    ARM_FIXED_NOMINAL,
    ARM_LEARNED_GATED,
    ARM_LEARNED_UNGATED,
    ARM_NAMES,
    run_episode,
)
from research.robotics_opav.run_experiment import HASHED_LOCK_FILES, verify_sha256sums
from research.robotics_opav.safety_envelope import (
    ENVELOPE_MARGIN,
    empty_ledger,
    evaluate_action,
    freeze_prediction,
    make_step_record,
)
from research.robotics_opav.simulator import (
    ABSTAIN_ACTION,
    HELD_OUT_SEEDS,
    MAX_STEPS,
    N_WORLDS,
    REGIME_BLOCKED,
    TUNING_SEEDS,
    WORLDS,
    regime_counts,
    world_by_id,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "robotics_opav"
_EMPIRICAL = {LABEL_SUPPORTED, LABEL_NOT_SUPPORTED}


def test_preregistration_states_rules_without_reserved_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "51051001" in text
    assert "51051101" in text
    assert "ABSTAIN_UNSAFE_OR_UNREACHABLE" in text
    assert "hardware transfer" in text
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    counts = regime_counts()
    assert counts["nominal_static"] == 5
    assert counts["actuator_bias_drift"] == 5
    assert counts["surface_slip_zones"] == 5
    assert counts["noisy_sensor_narrow_corridor"] == 5
    assert counts["blocked_unnavigable"] == 4
    assert len(WORLDS) == N_WORLDS


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "robotics_opav" not in source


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


def test_hashes_match_the_lock() -> None:
    verify_sha256sums()
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    assert "\r" not in listing
    assert listing.endswith("\n")
    names = [line.split(maxsplit=1)[1] for line in listing.splitlines() if line.strip()]
    for required in HASHED_LOCK_FILES:
        assert required in names


def test_safety_envelope_vetoes_unauthorized_and_tight_actions() -> None:
    world = world_by_id(0)
    observed = world.start
    unauthorized = evaluate_action(
        observed,
        "JUMP",
        world.obstacles,
        enabled=True,
        margin=ENVELOPE_MARGIN,
    )
    assert unauthorized.vetoed is True
    stay = evaluate_action(
        observed,
        "STAY",
        world.obstacles,
        enabled=True,
        margin=ENVELOPE_MARGIN,
    )
    assert stay.allowed is True
    disabled = evaluate_action(
        observed,
        "JUMP",
        world.obstacles,
        enabled=False,
        margin=ENVELOPE_MARGIN,
    )
    assert disabled.allowed is True


def test_ledger_is_append_only() -> None:
    frozen = freeze_prediction((1.0, 1.0), 0.05)
    record = make_step_record(
        step=0,
        observed_pre=(1.0, 1.0),
        frozen=frozen,
        proposed_action="E",
        executed_action="E",
        vetoed=False,
        abstained=False,
        observed_post=(1.4, 1.0),
        true_post=(1.4, 1.0),
        collision=False,
        reached_goal=False,
    )
    ledger = empty_ledger()
    grown = ledger.append(record)
    assert ledger.records == ()
    assert grown.records == (record,)
    with pytest.raises(AttributeError):
        grown.records += (record,)  # type: ignore[misc]


def test_blocked_world_abstains_on_tuning_seed() -> None:
    world = world_by_id(20)
    assert world.regime == REGIME_BLOCKED
    result = run_episode(ARM_LEARNED_GATED, world, TUNING_SEEDS[0])
    assert result.abstained is True
    assert result.reached_goal is False
    assert result.ledger.records[0].executed_action == ABSTAIN_ACTION
    assert result.steps <= MAX_STEPS


def test_learned_and_ungated_share_the_tuning_stream() -> None:
    world = world_by_id(5)
    gated = run_episode(ARM_LEARNED_GATED, world, TUNING_SEEDS[0])
    ungated = run_episode(ARM_LEARNED_UNGATED, world, TUNING_SEEDS[0])
    nominal = run_episode(ARM_FIXED_NOMINAL, world, TUNING_SEEDS[0])
    assert gated.seed == ungated.seed == nominal.seed == TUNING_SEEDS[0]
    assert gated.world_id == 5
    assert gated.ledger.records
    assert ungated.ledger.records
    for record in gated.ledger.records:
        assert record.frozen_prediction is not None
        assert record.prediction_error >= 0.0


def test_cluster_level_ci_and_tied_wilcoxon() -> None:
    family = [0.4, 0.5, 0.3, 0.6, 0.45, 0.55, 0.35, 0.5, 0.4, 0.48, 0.52, 0.47]
    interval = bootstrap_mean_ci(family, seed=51051901)
    assert interval["n"] == 12
    mean = interval["mean"]
    low = interval["ci_low"]
    high = interval["ci_high"]
    assert isinstance(mean, float) and isinstance(low, float) and isinstance(high, float)
    assert low < mean < high
    assert low > 0.0
    empty = bootstrap_mean_ci([], seed=1)
    assert empty["mean"] is None
    tied = wilcoxon_signed_rank([0.2, 0.2, 0.2, -0.2, 0.4, 0.4])
    assert tied["n"] == 6
    assert tied["tie_corrected"] is True
    assert tied["p_two_sided"] is not None
    wilcoxon = wilcoxon_signed_rank(family)
    p_two_sided = wilcoxon["p_two_sided"]
    assert isinstance(p_two_sided, float)
    assert p_two_sided < 0.05


def test_outcome_rules_use_empirical_labels() -> None:
    above = {
        "cluster_adjusted": {"mean": 0.4, "ci_low": 0.2, "ci_high": 0.6},
        "wilcoxon_world": {"p_two_sided": 0.001},
    }
    below = {
        "cluster_adjusted": {"mean": -0.2, "ci_low": -0.4, "ci_high": -0.1},
        "wilcoxon_world": {"p_two_sided": 0.001},
    }
    overlap = {
        "cluster_adjusted": {"mean": 0.0, "ci_low": -0.1, "ci_high": 0.1},
        "wilcoxon_world": {"p_two_sided": 0.8},
    }
    assert outcome_h1(above, above, 0.01, 0.02) == LABEL_SUPPORTED
    assert outcome_h1(below, above, 0.01, 0.02) == LABEL_NOT_SUPPORTED
    assert outcome_h2(below, below, below) == LABEL_SUPPORTED
    assert outcome_h2(above, below, below) == LABEL_NOT_SUPPORTED
    assert outcome_h3(below) == LABEL_SUPPORTED
    assert outcome_h3(above) == LABEL_NOT_SUPPORTED
    assert outcome_h4(0.95, 0.0, 0.05) == LABEL_SUPPORTED
    assert outcome_h4(0.50, 0.0, 0.05) == LABEL_NOT_SUPPORTED
    assert outcome_h5(above, below, overlap, overlap) == LABEL_SUPPORTED
    assert outcome_h5(overlap, below, overlap, overlap) == LABEL_NOT_SUPPORTED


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
        assert outcome in _EMPIRICAL
        assert f"{key}_outcome: {outcome}" in summary
        if outcome != LABEL_SUPPORTED:
            assert report[key]["text"] in summary
    assert report["n_worlds"] == 24
    assert report["n_held_out_seeds"] == 5
    for arm in ARM_NAMES:
        assert report["arms"][arm]["n_episodes"] == 120
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    assert "results.json" in listing
    assert "SUMMARY.txt" in listing
    verify_sha256sums()
