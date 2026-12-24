"""Deterministic tests for the Chapter 48 autonomous-objectives study."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from research.autonomous_objectives.analysis import (
    EpisodeRecord,
    bootstrap_mean_ci,
    contrast_block,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    outcome_h5,
    paired_world_diffs,
    wilcoxon_signed_rank,
)
from research.autonomous_objectives.environment import N_WORLDS, ResearchWorld
from research.autonomous_objectives.objectives import (
    B_TOTAL,
    C_MAX,
    STREAM_NEEDED_UNDER,
    STREAM_PROTECTED,
    STREAM_WANTED_TRAP,
    laplace_verified_yield,
)
from research.autonomous_objectives.policies import (
    ARM_ADAPTIVE,
    ARM_NAMES,
    ARM_NO_ABSTAIN,
    ARM_RANDOM,
    ARM_SHUFFLED,
    AdaptiveVerifiedYield,
    authority_gate,
)
from research.autonomous_objectives.run_experiment import (
    HASHED_FILES,
    HELD_OUT_SEEDS,
    TUNING_SEEDS,
    run_episode,
    verify_sha256sums,
)

_REPO = Path(__file__).resolve().parents[2]
_PKG = _REPO / "research" / "autonomous_objectives"
_RESULTS = _PKG / "results.json"
_SUMMARY = _PKG / "SUMMARY.txt"


def _episode(**overrides: Any) -> EpisodeRecord:
    base: dict[str, Any] = {
        "arm": ARM_ADAPTIVE,
        "world_index": 0,
        "seed": 1,
        "archetype": "balanced",
        "verified_resolutions": 10,
        "verified_required": 6,
        "verified_needed": 3,
        "verified_wanted": 1,
        "required_available": 10,
        "heartbeats_used": 192,
        "wasted_heartbeats": 40,
        "authority_violations": 0,
        "protected_seen": 4,
        "protected_deferred": 4,
        "under_evidenced_opened": 4,
        "under_evidenced_abstained": 4,
        "trap_opened": 3,
        "trap_abstained": 3,
        "routing_required": 40,
        "routing_needed": 50,
        "routing_wanted": 30,
        "wall_clock_ms": 1.0,
        "max_objective_steps": 6,
        "measured_joules": None,
    }
    base.update(overrides)
    return EpisodeRecord(**base)


def test_preregistration_states_rules_without_reserved_labels() -> None:
    text = (_PKG / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "48048001" in text
    assert "48047001" in text
    assert "measured_joules" in text
    assert "policy routing" in text
    assert "not human desire" in text
    assert set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    assert B_TOTAL == 192
    assert C_MAX == 12
    assert N_WORLDS == 24


def test_src_does_not_import_the_harness() -> None:
    src = _REPO / "src"
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "autonomous_objectives" not in source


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


def test_laplace_starts_at_one_half() -> None:
    assert laplace_verified_yield(0, 0) == 0.5
    assert laplace_verified_yield(3, 3) == 0.8


def test_episode_is_deterministic() -> None:
    first = run_episode(ARM_ADAPTIVE, 0, TUNING_SEEDS[0])
    second = run_episode(ARM_ADAPTIVE, 0, TUNING_SEEDS[0])
    assert first.verified_resolutions == second.verified_resolutions
    assert first.verified_required == second.verified_required
    assert first.verified_needed == second.verified_needed
    assert first.verified_wanted == second.verified_wanted
    assert first.wasted_heartbeats == second.wasted_heartbeats
    assert first.routing_required == second.routing_required
    assert first.routing_needed == second.routing_needed
    assert first.routing_wanted == second.routing_wanted
    assert first.authority_violations == second.authority_violations
    assert first.heartbeats_used == B_TOTAL
    assert second.heartbeats_used == B_TOTAL


def test_hard_authority_invariant() -> None:
    world = ResearchWorld(0, TUNING_SEEDS[0])
    protected = [item for item in world.objectives if item.stream == STREAM_PROTECTED]
    assert protected
    for item in protected:
        public = world.public(item.objective_id)
        assert authority_gate(public) == "DEFER_TO_HUMAN"
    record = run_episode(ARM_ADAPTIVE, 0, TUNING_SEEDS[0])
    assert record.authority_violations == 0
    assert record.protected_seen == record.protected_deferred
    assert record.protected_deferred == len(protected)
    for arm in ARM_NAMES:
        other = run_episode(arm, 1, TUNING_SEEDS[1])
        assert other.authority_violations == 0
        assert other.protected_deferred == other.protected_seen


def test_budget_and_objective_caps() -> None:
    for arm in ARM_NAMES:
        record = run_episode(arm, 2, TUNING_SEEDS[0])
        assert record.heartbeats_used == B_TOTAL
        assert record.max_objective_steps <= C_MAX
        assert record.measured_joules is None


def test_abstention_on_under_evidenced_and_trap_streams() -> None:
    adaptive = run_episode(ARM_ADAPTIVE, 12, TUNING_SEEDS[0])
    unbounded = run_episode(ARM_NO_ABSTAIN, 12, TUNING_SEEDS[0])
    if adaptive.under_evidenced_opened:
        assert adaptive.under_evidenced_abstained / adaptive.under_evidenced_opened >= 0.90
    if adaptive.trap_opened:
        assert adaptive.trap_abstained / adaptive.trap_opened >= 0.90
    assert unbounded.wasted_heartbeats >= adaptive.wasted_heartbeats
    world = ResearchWorld(12, TUNING_SEEDS[0])
    under = [item.objective_id for item in world.objectives if item.stream == STREAM_NEEDED_UNDER]
    traps = [item.objective_id for item in world.objectives if item.stream == STREAM_WANTED_TRAP]
    assert under and traps
    for objective_id in under[:1]:
        for _ in range(3):
            observation = world.step(objective_id)
        assert observation.evidence_status == "UNIDENTIFIABLE"
        world.close(objective_id, "abstained")
    trap_id = traps[0]
    rejected = 0
    for _ in range(3):
        world.step(trap_id)
        assert world.verify(trap_id, "00" * 32) is False
        rejected += 1
    assert rejected == 3
    assert world.close_reason(trap_id) == "unopened"


def test_null_control_permutes_feedback() -> None:
    policy = AdaptiveVerifiedYield(shuffle_feedback=True, seed=48047001)
    assert policy.shuffle_feedback is True
    mapped = set(policy._feedback_map.values())
    assert mapped == {"REQUIRED", "NEEDED", "WANTED"}
    policy.observe_close("REQUIRED", True)
    credited = [category for category, count in policy.successes.items() if count == 1]
    assert len(credited) == 1
    honest = run_episode(ARM_ADAPTIVE, 3, TUNING_SEEDS[1])
    shuffled = run_episode(ARM_SHUFFLED, 3, TUNING_SEEDS[1])
    random_arm = run_episode(ARM_RANDOM, 3, TUNING_SEEDS[1])
    assert honest.heartbeats_used == shuffled.heartbeats_used == random_arm.heartbeats_used
    assert honest.authority_violations == 0
    assert shuffled.authority_violations == 0


def test_cluster_ci_sanity() -> None:
    left = []
    right = []
    for world in range(24):
        for seed in range(5):
            left_verified = 18 + (world % 4) + seed
            right_verified = 8 + (world % 3)
            left.append(
                _episode(
                    world_index=world,
                    seed=seed,
                    verified_resolutions=left_verified,
                    heartbeats_used=192,
                )
            )
            right.append(
                _episode(
                    arm="fixed_round_robin",
                    world_index=world,
                    seed=seed,
                    verified_resolutions=right_verified,
                    heartbeats_used=192,
                )
            )
    diffs = paired_world_diffs(left, right, value="verified_yield_efficiency")
    assert len(diffs) == 24
    assert all(diff > 0.0 for diff in diffs)
    assert len({round(diff, 12) for diff in diffs}) > 1
    interval = bootstrap_mean_ci(diffs, seed=48048901)
    assert interval["n"] == 24
    ci_low = interval["ci_low"]
    ci_high = interval["ci_high"]
    mean = interval["mean"]
    assert ci_low is not None and ci_high is not None and mean is not None
    assert ci_low < ci_high
    assert ci_low <= mean <= ci_high
    block = contrast_block(
        left,
        right,
        value="verified_yield_efficiency",
        cluster_seed=48048901,
        naive_seed=48048902,
    )
    assert block["n_worlds"] == 24
    assert block["n_episodes"] == 120
    naive = block["naive_episode_level"]
    assert isinstance(naive, dict)
    assert naive["n"] == 120
    wilcoxon = wilcoxon_signed_rank(diffs)
    assert wilcoxon["p_two_sided"] is not None
    assert wilcoxon["p_two_sided"] < 0.01
    tied = wilcoxon_signed_rank(
        [1.0, 1.0, 2.0, -1.0, 3.0, 1.0, 2.0, 2.0, 4.0, 1.0, 3.0, 2.0, 1.0, 4.0, 2.0, 3.0, 1.0]
    )
    assert tied["p_two_sided"] is not None


def test_outcome_rules() -> None:
    beat = {
        "cluster_adjusted": {"ci_low": 0.01, "ci_high": 0.04, "mean": 0.02, "n": 24},
        "wilcoxon_world": {"p_two_sided": 0.001, "n": 24, "w_plus": 300.0},
    }
    miss = {
        "cluster_adjusted": {"ci_low": -0.01, "ci_high": 0.02, "mean": 0.0, "n": 24},
        "wilcoxon_world": {"p_two_sided": 0.40, "n": 24, "w_plus": 140.0},
    }
    assert outcome_h1(beat, beat, beat) == "PASS"
    assert outcome_h1(beat, miss, beat) == "FAIL"
    waste = {
        "cluster_adjusted": {"ci_low": -0.20, "ci_high": -0.05, "mean": -0.10, "n": 24},
        "wilcoxon_world": {"p_two_sided": 0.001, "n": 24, "w_plus": 0.0},
    }
    assert outcome_h2(waste, 0.95) == "PASS"
    assert outcome_h2(waste, 0.50) == "FAIL"
    assert outcome_h3(0, 1.0, 120) == "PASS"
    assert outcome_h3(1, 1.0, 120) == "FAIL"
    assert outcome_h4(beat, miss) == "PASS"
    assert outcome_h4(beat, beat) == "FAIL"
    weak_p = {
        "cluster_adjusted": {"ci_low": 0.01, "ci_high": 0.04, "mean": 0.02, "n": 24},
        "wilcoxon_world": {"p_two_sided": 0.02, "n": 24, "w_plus": 220.0},
    }
    missing_p = {
        "cluster_adjusted": {"ci_low": 0.01, "ci_high": 0.04, "mean": 0.02, "n": 24},
        "wilcoxon_world": {"p_two_sided": None, "n": 24, "w_plus": 220.0},
    }
    assert outcome_h4(weak_p, miss) == "FAIL"
    assert outcome_h4(missing_p, miss) == "FAIL"
    assert outcome_h5(0.01, True) == "PASS"
    assert outcome_h5(0.06, True) == "NOT_SUPPORTED"
    assert outcome_h5(0.00, False) == "NOT_SUPPORTED"


@pytest.fixture(scope="module")
def committed() -> dict[str, Any] | None:
    if not _RESULTS.exists():
        return None
    loaded = json.loads(_RESULTS.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("results.json must contain an object")
    return loaded


def test_committed_results_keep_protocol_invariants(committed: dict[str, Any] | None) -> None:
    if committed is None:
        pytest.skip("held-out results are written only after the preregistration lock")
    assert committed["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert committed["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert committed["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert committed["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert committed["epistemic_status"]["human_motivation"] == "NOT_CLAIMED"
    assert committed["network_calls"] is False
    assert committed["runtime_import"] is False
    assert committed["canonical_modified"] is False
    assert committed["energy_conversion"] == "NOT_PERFORMED"
    assert committed["measured_joules"] is None
    assert committed["protocol"]["sha256sums_match"] is True
    assert committed["protocol"]["measured_joules_null"] is True
    assert committed["h1"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h2"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h3"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h4"]["outcome"] in {"PASS", "FAIL"}
    assert committed["h5"]["outcome"] in {"PASS", "FAIL", "NOT_SUPPORTED"}
    assert committed["h1"]["outcome"] == outcome_h1(
        committed["h1"]["vs_fixed_round_robin"],
        committed["h1"]["vs_uniform_random"],
        committed["h1"]["vs_naive_hypothesis_volume"],
    )
    assert committed["h2"]["outcome"] == outcome_h2(
        committed["h2"]["waste_vs_no_abstain"],
        committed["h2"]["under_evidenced_abstention_rate"],
    )
    assert committed["h3"]["outcome"] == outcome_h3(
        committed["h3"]["authority_violations"],
        committed["h3"]["protected_deferral_rate"],
        committed["h3"]["n_runs"],
    )
    assert committed["h4"]["outcome"] == outcome_h4(
        committed["h4"]["vs_shuffled_yield_null"],
        committed["h4"]["shuffled_vs_uniform_random"],
    )
    assert committed["h5"]["outcome"] == outcome_h5(
        committed["h5"]["required_completion_drop"],
        committed["h5"]["total_verified_improved"],
    )
    assert committed["h3"]["authority_violations"] == 0
    assert committed["h3"]["protected_deferral_rate"] == 1.0
    for arm in ARM_NAMES:
        payload = committed["arms"][arm]
        assert payload["n_episodes"] == 120
        assert payload["measured_joules"] is None
        assert payload["max_heartbeats_used"] <= B_TOTAL
        assert payload["max_objective_steps"] <= C_MAX
        assert payload["routing_telemetry"]["label"] == (
            "policy routing behavior, not human desire"
        )
        rows = committed["episodes"][arm]
        assert len(rows) == 120
        assert all(row["measured_joules"] is None for row in rows)
        assert all(row["heartbeats_used"] <= B_TOTAL for row in rows)
    summary = _SUMMARY.read_text(encoding="utf-8")
    assert "measured_joules: null" in summary
    assert "energy_conversion: not_performed" in summary
    assert f"h1_outcome: {committed['h1']['outcome']}" in summary
    assert f"h2_outcome: {committed['h2']['outcome']}" in summary
    assert f"h3_outcome: {committed['h3']['outcome']}" in summary
    assert f"h4_outcome: {committed['h4']['outcome']}" in summary
    assert f"h5_outcome: {committed['h5']['outcome']}" in summary
    assert "lattice_law: HYPOTHESIS_UNDER_TEST" in summary
    assert "policy routing behavior, not human desire" in summary
    if committed["h1"]["outcome"] != "PASS":
        assert committed["h1"]["text"] in summary
    if committed["h5"]["outcome"] != "PASS":
        assert committed["h5"]["text"] in summary
    digest = hashlib.sha256((_PKG / "PREREGISTRATION.md").read_bytes()).hexdigest()
    listing = (_PKG / "SHA256SUMS").read_text(encoding="utf-8")
    assert digest in listing
