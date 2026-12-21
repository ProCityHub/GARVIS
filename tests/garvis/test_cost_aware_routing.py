"""Deterministic tests for the Chapter 33 cost-aware routing experiment."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from research.cost_aware_routing.analysis import (
    TrialRecord,
    enforce_measured_joules,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    wilcoxon_signed_rank,
)
from research.cost_aware_routing.arms import (
    ARM_ADAPTIVE_REPLAY,
    ARM_COST_AWARE,
    ARM_FIXED_INMEM,
    ARM_NAIVE,
    ARM_NAMES,
    is_cheap_clear,
    peak_facts,
    run_arm,
)
from research.cost_aware_routing.persistence import FullReplayStore, IncrementalStore, InMemoryStore
from research.cost_aware_routing.run_experiment import (
    ALL_HARD_SEEDS,
    HASHED_FILES,
    HELD_OUT_SEEDS,
    TUNING_SEEDS,
    generate_all_hard_batch,
    verify_sha256sums,
)
from research.escalation_ablation.arms import fourier_power
from research.escalation_ablation.signals import (
    GRID_HZ,
    KIND_CLEAR,
    N_PER_SEED,
    generate_signal,
    kind_for,
    prediction_digest,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "cost_aware_routing"
_RESULTS = _PKG / "results.json"
_SUMMARY = _PKG / "SUMMARY.txt"


def _trial(**overrides: Any) -> TrialRecord:
    base: dict[str, Any] = {
        "arm": ARM_FIXED_INMEM,
        "workload": "primary_mixture",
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
        "candidate_evals": 37,
        "fft_passes": 1,
        "escalated": False,
        "cheap_path": False,
        "measured_joules": None,
    }
    base.update(overrides)
    return TrialRecord(**base)


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    loaded = json.loads(_RESULTS.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("results.json must contain an object")
    return loaded


def test_preregistration_states_rules_without_reserved_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "33033001" in text
    assert "33033101" in text
    assert "measured_joules" in text
    assert str(TUNING_SEEDS[0]) in text
    assert str(TUNING_SEEDS[-1]) in text
    assert str(HELD_OUT_SEEDS[0]) in text
    assert str(HELD_OUT_SEEDS[-1]) in text
    assert str(ALL_HARD_SEEDS[0]) in text
    assert str(ALL_HARD_SEEDS[-1]) in text
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert set(HELD_OUT_SEEDS).isdisjoint(ALL_HARD_SEEDS)


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "cost_aware_routing" not in source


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
    assert names == list(HASHED_FILES)


def test_escalation_ablation_files_are_untouched() -> None:
    package = _REPO / "research" / "escalation_ablation"
    listing = (package / "SHA256SUMS").read_text(encoding="utf-8")
    for line in listing.splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        actual = hashlib.sha256((package / name.strip()).read_bytes()).hexdigest()
        assert actual == digest


def test_all_hard_batch_has_zero_clear_signals() -> None:
    batch = generate_all_hard_batch(ALL_HARD_SEEDS[0], N_PER_SEED)
    assert len(batch) == N_PER_SEED
    for index, signal in batch:
        revealed = signal.seal().reveal(prediction_digest("probe", 1, index, True, None))
        assert revealed.kind != KIND_CLEAR
        assert kind_for(index) != KIND_CLEAR


def test_cheap_gate_selects_clear_and_rejects_moderate() -> None:
    clear = generate_signal(HELD_OUT_SEEDS[0], 0)
    moderate = generate_signal(HELD_OUT_SEEDS[0], 40)
    clear_power = fourier_power(clear.samples, hann=False)
    moderate_power = fourier_power(moderate.samples, hann=False)
    clear_peaks, clear_max, clear_med = peak_facts(clear_power)
    moderate_peaks, moderate_max, moderate_med = peak_facts(moderate_power)
    assert is_cheap_clear(clear_power, clear_peaks, clear_max / clear_med) is True
    assert is_cheap_clear(moderate_power, moderate_peaks, moderate_max / moderate_med) is False


def test_prediction_hash_opens_the_seal_after_the_arm_returns() -> None:
    signal = generate_signal(HELD_OUT_SEEDS[0], 0)
    prediction = run_arm(ARM_FIXED_INMEM, signal.samples, 0)
    digest = prediction_digest(
        ARM_FIXED_INMEM,
        HELD_OUT_SEEDS[0],
        0,
        prediction.abstained,
        prediction.frequency_hz,
    )
    revealed = signal.seal().reveal(digest)
    assert revealed.kind == KIND_CLEAR
    assert prediction.candidate_evals == len(GRID_HZ)
    cost = run_arm(ARM_COST_AWARE, signal.samples, 0)
    assert cost.cheap_path is True
    assert cost.candidate_evals == 1
    naive = run_arm(ARM_NAIVE, signal.samples, 0)
    assert naive.candidate_evals > len(GRID_HZ)
    adaptive = run_arm(ARM_ADAPTIVE_REPLAY, signal.samples, 0)
    assert adaptive.fft_passes >= 2


def test_persistence_modes_append_and_replay() -> None:
    memory = InMemoryStore()
    memory.append_step({"i": 1})
    assert memory.step_count == 1
    memory.close()

    incremental = IncrementalStore(batch_size=2)
    incremental.append_step({"i": 1})
    incremental.append_step({"i": 2})
    incremental.append_step({"i": 3})
    incremental.flush()
    assert incremental.step_count == 3
    incremental.close()

    replay = FullReplayStore()
    replay.replay_before_step()
    first = replay.last_replay_digest
    replay.append_step({"i": 1})
    replay.replay_before_step()
    assert replay.last_replay_digest != first
    assert replay.step_count == 1
    replay.close()


def test_wilcoxon_and_outcome_rules() -> None:
    greater = wilcoxon_signed_rank(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], alternative="greater"
    )
    assert greater["p_value"] == pytest.approx(1 / 1024)
    assert greater["reject_null"] is True
    less = wilcoxon_signed_rank([-1.0] * 10, alternative="less")
    assert less["reject_null"] is True
    empty = wilcoxon_signed_rank([0.0, 0.0], alternative="greater")
    assert empty["p_value"] is None

    h1_pass = {
        "candidate_eval_reduction": 0.30,
        "median_wall_clock_ms_adaptive": 20.0,
        "median_wall_clock_ms_inmem": 10.0,
        "median_persistence_ratio_adaptive": 0.40,
        "wilcoxon_wall_adaptive_gt_inmem": {"reject_null": True, "p_value": 0.01},
    }
    assert outcome_h1(h1_pass) == "PASS"
    h1_fail = dict(h1_pass)
    h1_fail["median_persistence_ratio_adaptive"] = 0.10
    assert outcome_h1(h1_fail) == "FAIL"

    h2_pass = {
        "candidate_eval_reduction": 0.30,
        "median_wall_clock_ms_cost_aware": 8.0,
        "median_wall_clock_ms_persisted": 10.0,
        "median_wall_clock_ms_adaptive": 20.0,
        "determinate_accuracy_cost_aware": 0.99,
        "determinate_accuracy_persisted": 0.99,
        "ambiguous_abstention_cost_aware": 0.95,
        "wilcoxon_wall_cost_lt_replay": {"reject_null": True, "p_value": 0.01},
    }
    assert outcome_h2(h2_pass) == "PASS"
    h2_fail = dict(h2_pass)
    h2_fail["ambiguous_abstention_cost_aware"] = 0.80
    assert outcome_h2(h2_fail) == "FAIL"

    h3_pass = {
        "median_wall_clock_ms_cost_aware": 12.0,
        "median_wall_clock_ms_persisted": 10.0,
        "median_wall_clock_ms_naive": 20.0,
        "candidate_evals_cost_aware": 100,
        "candidate_evals_persisted": 100,
        "candidate_evals_naive": 200,
        "measured_joules_all_null": True,
    }
    assert outcome_h3(h3_pass) == "PASS"
    h3_fail = dict(h3_pass)
    h3_fail["median_wall_clock_ms_cost_aware"] = 9.0
    assert outcome_h3(h3_fail) == "FAIL"


def test_measured_joules_guard_rejects_a_number() -> None:
    enforce_measured_joules({"measured_joules": None, "child": {"measured_joules": None}})
    with pytest.raises(RuntimeError, match="null"):
        enforce_measured_joules({"measured_joules": 1.0})
    with pytest.raises(RuntimeError, match="missing"):
        enforce_measured_joules({"arm": "x"})
    record = _trial()
    assert record.measured_joules is None


def test_committed_results_keep_protocol_invariants(committed: dict[str, Any]) -> None:
    enforce_measured_joules(committed)
    assert committed["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert committed["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert committed["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert committed["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert committed["network_calls"] is False
    assert committed["runtime_import"] is False
    assert committed["canonical_modified"] is False
    assert committed["energy_conversion"] == "NOT_PERFORMED"
    assert committed["protocol"]["check"] == "PASS"
    assert committed["protocol"]["sha256sums_match"] is True
    assert committed["protocol"]["measured_joules_null"] is True
    assert committed["protocol"]["src_runtime_import"] is False
    assert committed["h1"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h2"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h3"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h1"]["outcome"] == outcome_h1(committed["h1"]["metrics"])
    assert committed["h2"]["outcome"] == outcome_h2(committed["h2"]["metrics"])
    assert committed["h3"]["outcome"] == outcome_h3(committed["h3"]["metrics"])
    primary_arms = {payload["arm"]: payload for payload in committed["primary_arms"]}
    hard_arms = {payload["arm"]: payload for payload in committed["all_hard_arms"]}
    assert set(primary_arms) == set(ARM_NAMES)
    assert set(hard_arms) == set(ARM_NAMES)
    primary_trials = {
        arm: rows for arm, rows in committed["primary_trials"].items() if arm != "measured_joules"
    }
    hard_trials = {
        arm: rows for arm, rows in committed["all_hard_trials"].items() if arm != "measured_joules"
    }
    assert set(primary_trials) == set(ARM_NAMES)
    assert set(hard_trials) == set(ARM_NAMES)
    for arm in ARM_NAMES:
        payload = primary_arms[arm]
        assert payload["n_signals"] == 2000
        assert payload["determinate_n"] == 1300
        assert payload["ambiguous_n"] == 700
        assert payload["measured_joules"] is None
        assert "determinate_accuracy" in payload
        assert "candidate_evals" in payload
        assert "wall_clock_ms" in payload
        rows = primary_trials[arm]
        assert len(rows) == 2000
        assert sum(1 for row in rows if row["determinate"]) == 1300
        assert sum(1 for row in rows if row["ambiguous"]) == 700
        assert all(row["measured_joules"] is None for row in rows)
        assert all(row["correct"] is None for row in rows if row["ambiguous"])
        hard_payload = hard_arms[arm]
        assert hard_payload["n_signals"] == 1000
        assert hard_payload["measured_joules"] is None
        hard_rows = hard_trials[arm]
        assert len(hard_rows) == 1000
        assert all(row["kind"] != KIND_CLEAR for row in hard_rows)
        assert all(row["measured_joules"] is None for row in hard_rows)
        assert all(row["correct"] is None for row in hard_rows if row["ambiguous"])
    summary = _SUMMARY.read_text(encoding="utf-8")
    assert "measured_joules: null" in summary
    assert "energy_conversion: not_performed" in summary
    assert f"h1_outcome: {committed['h1']['outcome']}" in summary
    assert f"h2_outcome: {committed['h2']['outcome']}" in summary
    assert f"h3_outcome: {committed['h3']['outcome']}" in summary
    assert "lattice_law: HYPOTHESIS_UNDER_TEST" in summary
