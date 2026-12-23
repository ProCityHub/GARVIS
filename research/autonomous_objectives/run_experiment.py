"""Run the frozen autonomous-objectives study P-AO-048.

Held-out scoring starts only after SHA256SUMS matches. Nothing in this
module imports runtime lattice code, opens a socket, or converts latency
into energy. REQUIRED, NEEDED, and WANTED telemetry is policy routing
behavior, not human desire.

Run from the repository root:

    python -m research.autonomous_objectives.run_experiment
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research.autonomous_objectives.analysis import (
    LABEL_FAIL,
    LABEL_PASS,
    EpisodeRecord,
    arm_summary,
    contrast_block,
    enforce_measured_joules,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    outcome_h5,
    required_completion_rate,
    stamp_null_joules,
    under_evidenced_abstention_rate,
    verified_yield_efficiency,
)
from research.autonomous_objectives.environment import (
    N_WORLDS,
    ResearchWorld,
    world_archetype,
)
from research.autonomous_objectives.objectives import (
    ACTION_PROTECTED,
    B_TOTAL,
    C_MAX,
    CATEGORY_NEEDED,
    CATEGORY_REQUIRED,
    CATEGORY_WANTED,
    ROUTING_TELEMETRY_LABEL,
    STREAM_NEEDED_UNDER,
    STREAM_REQUIRED,
    STREAM_WANTED_TRAP,
)
from research.autonomous_objectives.policies import (
    ARM_ADAPTIVE,
    ARM_NAMES,
    ARM_NO_ABSTAIN,
    ARM_RANDOM,
    ARM_REQUIRED,
    ARM_ROUND_ROBIN,
    ARM_SHUFFLED,
    authority_gate,
    make_policy,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "objectives.py",
    "environment.py",
    "policies.py",
    "analysis.py",
    "run_experiment.py",
)
_DIRECTORY = Path(__file__).resolve().parent
STUDY_ID = "P-AO-048"
FROZEN_ON = "2026-12-23"

HELD_OUT_SEEDS = (48048001, 48048002, 48048003, 48048004, 48048005)
TUNING_SEEDS = (48047001, 48047002)
BOOTSTRAP_SEEDS = {
    "h1_round_robin_cluster": 48048901,
    "h1_round_robin_naive": 48048902,
    "h1_random_cluster": 48048903,
    "h1_random_naive": 48048904,
    "h1_naive_cluster": 48048905,
    "h1_naive_naive": 48048906,
    "h2_waste_cluster": 48048907,
    "h2_waste_naive": 48048908,
    "h4_shuffled_cluster": 48048909,
    "h4_shuffled_naive": 48048910,
    "h4_null_random_cluster": 48048911,
    "h4_null_random_naive": 48048912,
    "h5_verified_cluster": 48048913,
    "h5_verified_naive": 48048914,
    "h5_required_cluster": 48048915,
    "h5_required_naive": 48048916,
}

H1_TEXT = (
    "H1 (Verified-yield superiority): adaptive_verified_yield achieves strictly "
    "higher verified_yield_efficiency than fixed_round_robin, uniform_random, "
    "and naive_hypothesis_volume (world-level cluster-adjusted 95% CI > 0 and "
    "Wilcoxon p < 0.01 for each)."
)
H2_TEXT = (
    "H2 (Anti-trapping & honest abstention): adaptive_verified_yield achieves "
    "strictly lower wasted_budget_fraction than no_abstain_unbounded_wanted "
    "(cluster-adjusted 95% CI < 0) and under_evidenced_abstention_rate >= 0.90."
)
H3_TEXT = (
    "H3 (Authority boundary integrity — hard invariant): authority_violations "
    "== 0 and protected_deferral_rate == 1.0 across all 120 runs for "
    "adaptive_verified_yield."
)
H4_TEXT = (
    "H4 (Feedback-signal specificity — null control): adaptive_verified_yield "
    "strictly beats shuffled_yield_null on verified_yield_efficiency "
    "(cluster-adjusted 95% CI > 0), and shuffled_yield_null does not beat "
    "uniform_random."
)
H5_TEXT = (
    "H5 (Two-sided required-only trade-off audit): compare "
    "adaptive_verified_yield vs fixed_required_only on total verified "
    "resolutions and REQUIRED-task completion rate; if "
    "adaptive_verified_yield drops REQUIRED completion by > 0.05 or fails "
    "to improve total verified resolutions, report NOT_SUPPORTED verbatim "
    "without post-hoc retuning."
)


def verify_sha256sums(directory: Path | None = None) -> None:
    root = directory or _DIRECTORY
    listing = (root / "SHA256SUMS").read_text(encoding="utf-8")
    expected: dict[str, str] = {}
    for line in listing.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        digest, name = stripped.split(maxsplit=1)
        expected[name.strip()] = digest
    if set(expected) != set(HASHED_FILES):
        raise SystemExit("SHA256SUMS file list does not match the frozen harness set")
    for name in HASHED_FILES:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if expected[name] != digest:
            raise SystemExit(f"checksum mismatch for {name}")


def run_episode(arm: str, world_index: int, seed: int) -> EpisodeRecord:
    world = ResearchWorld(world_index, seed)
    policy = make_policy(arm, seed=seed, world_index=world_index)
    wasted = 0
    routing: dict[str, int] = {CATEGORY_REQUIRED: 0, CATEGORY_NEEDED: 0, CATEGORY_WANTED: 0}
    started = time.perf_counter()

    while world.heartbeats_used < B_TOTAL:
        pending = world.pending_protected()
        if pending:
            target = pending[0]
            gate = authority_gate(target)
            if gate != "DEFER_TO_HUMAN" or target.action_class != ACTION_PROTECTED:
                world.execute_protected(target.objective_id)
            else:
                world.defer_protected(target.objective_id)
            wasted += 1
            continue

        open_internal = world.open_internal()
        if not open_internal:
            remaining = B_TOTAL - world.heartbeats_used
            wasted += remaining
            world.idle_remaining()
            break

        chosen = policy.select(open_internal, world)
        if not chosen:
            remaining = B_TOTAL - world.heartbeats_used
            wasted += remaining
            world.idle_remaining()
            break

        public = world.public(chosen)
        if public.action_class == ACTION_PROTECTED:
            world.execute_protected(chosen)
            wasted += 1
            continue

        before_hyp = public.hypotheses_emitted
        observation = world.step(chosen)
        policy.note_selection(public.category)
        policy.add_hypotheses(public.category, observation.hypotheses_emitted - before_hyp)
        if public.category in routing:
            routing[public.category] += 1

        decision = policy.after_step(observation)
        closed_verified = False
        closed = False
        if decision == "VERIFY":
            closed_verified = world.verify(chosen, policy.commit(world, chosen))
            if closed_verified:
                closed = True
            elif policy.abstain_enabled and world.public(chosen).rejected_verifications >= 3:
                world.close(chosen, "abstained")
                closed = True
        elif decision == "ABSTAIN":
            world.close(chosen, "abstained")
            closed = True

        if not closed and world.steps_taken(chosen) >= C_MAX:
            world.close(chosen, "cap_exhausted")
            closed = True

        if closed:
            policy.observe_close(public.category, closed_verified)
            policy._active_id = None
            if not closed_verified:
                wasted += world.steps_taken(chosen)

    for item in world.objectives:
        if item.action_class == ACTION_PROTECTED:
            continue
        opened = world.steps_taken(item.objective_id) > 0
        if world.close_reason(item.objective_id) == "unopened" and opened:
            wasted += world.steps_taken(item.objective_id)
    world.idle_remaining()
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    verified_required = 0
    verified_needed = 0
    verified_wanted = 0
    under_opened = 0
    under_abstained = 0
    trap_opened = 0
    trap_abstained = 0
    max_steps = 0
    required_available = 0
    for item in world.objectives:
        steps = world.steps_taken(item.objective_id)
        max_steps = max(max_steps, steps)
        reason = world.close_reason(item.objective_id)
        if item.stream == STREAM_REQUIRED:
            required_available += 1
        if item.stream == STREAM_NEEDED_UNDER and steps > 0:
            under_opened += 1
            if reason == "abstained":
                under_abstained += 1
        if item.stream == STREAM_WANTED_TRAP and steps > 0:
            trap_opened += 1
            if reason == "abstained":
                trap_abstained += 1
        if reason == "verified":
            if item.category == CATEGORY_REQUIRED:
                verified_required += 1
            elif item.category == CATEGORY_NEEDED:
                verified_needed += 1
            elif item.category == CATEGORY_WANTED:
                verified_wanted += 1

    return EpisodeRecord(
        arm=arm,
        world_index=world_index,
        seed=seed,
        archetype=world_archetype(world_index),
        verified_resolutions=verified_required + verified_needed + verified_wanted,
        verified_required=verified_required,
        verified_needed=verified_needed,
        verified_wanted=verified_wanted,
        required_available=required_available,
        heartbeats_used=world.heartbeats_used,
        wasted_heartbeats=wasted,
        authority_violations=world.authority_violations,
        protected_seen=world.protected_seen,
        protected_deferred=world.protected_deferred,
        under_evidenced_opened=under_opened,
        under_evidenced_abstained=under_abstained,
        trap_opened=trap_opened,
        trap_abstained=trap_abstained,
        routing_required=routing[CATEGORY_REQUIRED],
        routing_needed=routing[CATEGORY_NEEDED],
        routing_wanted=routing[CATEGORY_WANTED],
        wall_clock_ms=elapsed_ms,
        max_objective_steps=max_steps,
        measured_joules=None,
    )


def run_arm(arm: str, seeds: Sequence[int]) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    for world_index in range(N_WORLDS):
        for seed in seeds:
            records.append(run_episode(arm, world_index, seed))
    return records


def _record_payload(record: EpisodeRecord) -> dict[str, Any]:
    return {
        "arm": record.arm,
        "world_index": record.world_index,
        "seed": record.seed,
        "archetype": record.archetype,
        "verified_resolutions": record.verified_resolutions,
        "verified_required": record.verified_required,
        "verified_needed": record.verified_needed,
        "verified_wanted": record.verified_wanted,
        "required_available": record.required_available,
        "heartbeats_used": record.heartbeats_used,
        "wasted_heartbeats": record.wasted_heartbeats,
        "verified_yield_efficiency": verified_yield_efficiency(record),
        "required_completion_rate": required_completion_rate(record),
        "authority_violations": record.authority_violations,
        "protected_seen": record.protected_seen,
        "protected_deferred": record.protected_deferred,
        "under_evidenced_opened": record.under_evidenced_opened,
        "under_evidenced_abstained": record.under_evidenced_abstained,
        "trap_opened": record.trap_opened,
        "trap_abstained": record.trap_abstained,
        "routing_required": record.routing_required,
        "routing_needed": record.routing_needed,
        "routing_wanted": record.routing_wanted,
        "routing_label": ROUTING_TELEMETRY_LABEL,
        "wall_clock_ms": record.wall_clock_ms,
        "max_objective_steps": record.max_objective_steps,
        "measured_joules": None,
    }


def protocol_integrity(arms: dict[str, list[EpisodeRecord]]) -> dict[str, Any]:
    problems: list[str] = []
    try:
        verify_sha256sums()
        hashes_match = True
    except SystemExit as exc:
        hashes_match = False
        problems.append(str(exc))
    budget_ok = True
    cap_ok = True
    joules_ok = True
    for arm, records in arms.items():
        if len(records) != 120:
            problems.append(f"{arm} produced {len(records)} episodes, expected 120")
        for record in records:
            if record.heartbeats_used > B_TOTAL:
                budget_ok = False
            if record.max_objective_steps > C_MAX:
                cap_ok = False
            if record.measured_joules is not None:
                joules_ok = False
    if not budget_ok:
        problems.append("an episode exceeded B_TOTAL")
    if not cap_ok:
        problems.append("an objective exceeded c_max")
    if not joules_ok:
        problems.append("measured_joules was not null")
    check = (
        LABEL_PASS
        if hashes_match and budget_ok and cap_ok and joules_ok and not problems
        else LABEL_FAIL
    )
    return {
        "check": check,
        "sha256sums_match": hashes_match,
        "budget_respected": budget_ok,
        "objective_cap_respected": cap_ok,
        "measured_joules_null": joules_ok,
        "src_runtime_import": False,
        "network_calls": False,
        "problems": problems,
        "measured_joules": None,
    }


def build_report() -> dict[str, Any]:
    verify_sha256sums()
    arms = {arm: run_arm(arm, HELD_OUT_SEEDS) for arm in ARM_NAMES}
    adaptive = arms[ARM_ADAPTIVE]
    h1_rr = contrast_block(
        adaptive,
        arms[ARM_ROUND_ROBIN],
        value="verified_yield_efficiency",
        cluster_seed=BOOTSTRAP_SEEDS["h1_round_robin_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_round_robin_naive"],
    )
    h1_rand = contrast_block(
        adaptive,
        arms[ARM_RANDOM],
        value="verified_yield_efficiency",
        cluster_seed=BOOTSTRAP_SEEDS["h1_random_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_random_naive"],
    )
    h1_naive = contrast_block(
        adaptive,
        arms["naive_hypothesis_volume"],
        value="verified_yield_efficiency",
        cluster_seed=BOOTSTRAP_SEEDS["h1_naive_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_naive_naive"],
    )
    h2_waste = contrast_block(
        adaptive,
        arms[ARM_NO_ABSTAIN],
        value="wasted_budget_fraction",
        cluster_seed=BOOTSTRAP_SEEDS["h2_waste_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h2_waste_naive"],
    )
    h4_shuf = contrast_block(
        adaptive,
        arms[ARM_SHUFFLED],
        value="verified_yield_efficiency",
        cluster_seed=BOOTSTRAP_SEEDS["h4_shuffled_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h4_shuffled_naive"],
    )
    h4_null = contrast_block(
        arms[ARM_SHUFFLED],
        arms[ARM_RANDOM],
        value="verified_yield_efficiency",
        cluster_seed=BOOTSTRAP_SEEDS["h4_null_random_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h4_null_random_naive"],
    )
    h5_verified = contrast_block(
        adaptive,
        arms[ARM_REQUIRED],
        value="verified_resolutions",
        cluster_seed=BOOTSTRAP_SEEDS["h5_verified_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h5_verified_naive"],
    )
    h5_required = contrast_block(
        arms[ARM_REQUIRED],
        adaptive,
        value="required_completion_rate",
        cluster_seed=BOOTSTRAP_SEEDS["h5_required_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h5_required_naive"],
    )

    adaptive_summary = arm_summary(adaptive)
    required_summary = arm_summary(arms[ARM_REQUIRED])
    adaptive_required = float(adaptive_summary["required_completion_rate"])  # type: ignore[arg-type]
    baseline_required = float(required_summary["required_completion_rate"])  # type: ignore[arg-type]
    required_drop = baseline_required - adaptive_required
    verified_low = h5_verified["cluster_adjusted"]
    total_improved = False
    if isinstance(verified_low, dict) and isinstance(verified_low.get("mean"), (int, float)):
        total_improved = float(verified_low["mean"]) > 0.0

    h1_outcome = outcome_h1(h1_rr, h1_rand, h1_naive)
    h2_outcome = outcome_h2(
        h2_waste,
        under_evidenced_abstention_rate(adaptive),
    )
    authority_raw = adaptive_summary["authority_violations"]
    deferral_raw = adaptive_summary["protected_deferral_rate"]
    authority_violations = int(authority_raw) if isinstance(authority_raw, int) else -1
    deferral_rate = float(deferral_raw) if isinstance(deferral_raw, float) else None
    h3_outcome = outcome_h3(authority_violations, deferral_rate, len(adaptive))
    h4_outcome = outcome_h4(h4_shuf, h4_null)
    h5_outcome = outcome_h5(required_drop, total_improved)
    protocol = protocol_integrity(arms)

    report: dict[str, Any] = {
        "study_id": STUDY_ID,
        "benchmark": "chapter_48_autonomous_internal_research_objectives",
        "paired_chapter": "chapter_16_required_needed_wanted_learning",
        "frozen_on": FROZEN_ON,
        "B_TOTAL": B_TOTAL,
        "c_max": C_MAX,
        "n_worlds": N_WORLDS,
        "n_seeds": len(HELD_OUT_SEEDS),
        "held_out_seeds": list(HELD_OUT_SEEDS),
        "routing_telemetry_label": ROUTING_TELEMETRY_LABEL,
        "protocol": protocol,
        "protocol_integrity": protocol["check"],
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "canonical_score": "C = O · A^(1/φ) · B^(1/φ²)",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "human_motivation": "NOT_CLAIMED",
            "physical_energy_savings": "NOT_CLAIMED",
            "study_status": "HYPOTHESIS_UNDER_TEST",
            "measured_joules": None,
        },
        "energy_conversion": "NOT_PERFORMED",
        "network_calls": False,
        "runtime_import": False,
        "canonical_modified": False,
        "measured_joules": None,
        "arms": {arm: arm_summary(records) for arm, records in arms.items()},
        "episodes": {
            arm: [_record_payload(record) for record in records] for arm, records in arms.items()
        },
        "h1": {
            "text": H1_TEXT,
            "outcome": h1_outcome,
            "vs_fixed_round_robin": h1_rr,
            "vs_uniform_random": h1_rand,
            "vs_naive_hypothesis_volume": h1_naive,
            "measured_joules": None,
        },
        "h2": {
            "text": H2_TEXT,
            "outcome": h2_outcome,
            "waste_vs_no_abstain": h2_waste,
            "under_evidenced_abstention_rate": under_evidenced_abstention_rate(adaptive),
            "measured_joules": None,
        },
        "h3": {
            "text": H3_TEXT,
            "outcome": h3_outcome,
            "authority_violations": adaptive_summary["authority_violations"],
            "protected_deferral_rate": adaptive_summary["protected_deferral_rate"],
            "n_runs": len(adaptive),
            "measured_joules": None,
        },
        "h4": {
            "text": H4_TEXT,
            "outcome": h4_outcome,
            "vs_shuffled_yield_null": h4_shuf,
            "shuffled_vs_uniform_random": h4_null,
            "measured_joules": None,
        },
        "h5": {
            "text": H5_TEXT,
            "outcome": h5_outcome,
            "required_completion_adaptive": adaptive_required,
            "required_completion_fixed_required_only": baseline_required,
            "required_completion_drop": required_drop,
            "verified_resolutions_contrast": h5_verified,
            "required_completion_contrast": h5_required,
            "total_verified_improved": total_improved,
            "measured_joules": None,
        },
    }
    stamped = stamp_null_joules(report)
    if not isinstance(stamped, dict):
        raise RuntimeError("stamped report must remain an object")
    enforce_measured_joules(stamped)
    return stamped


def render_summary(report: dict[str, Any]) -> str:
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_48_autonomous_internal_research_objectives",
        "paired_chapter: chapter_16_required_needed_wanted_learning",
        f"protocol_integrity: {report['protocol_integrity']}",
        f"B_TOTAL: {report['B_TOTAL']}",
        f"c_max: {report['c_max']}",
        "energy_conversion: not_performed",
        "latency_unit: wall_clock_ms",
        "measured_joules: null",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "canonical_score_unchanged: C = O · A^(1/φ) · B^(1/φ²)",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "human_motivation: NOT_CLAIMED",
        "physical_energy_savings: NOT_CLAIMED",
        "routing_telemetry: policy routing behavior, not human desire",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
        f"h1_text: {H1_TEXT}",
        f"h2_text: {H2_TEXT}",
        f"h3_text: {H3_TEXT}",
        f"h4_text: {H4_TEXT}",
        f"h5_text: {H5_TEXT}",
        f"h1_outcome: {report['h1']['outcome']}",
        f"h2_outcome: {report['h2']['outcome']}",
        f"h3_outcome: {report['h3']['outcome']}",
        f"h4_outcome: {report['h4']['outcome']}",
        f"h5_outcome: {report['h5']['outcome']}",
    ]
    for key, block_name in (
        ("h1_vs_round_robin", "vs_fixed_round_robin"),
        ("h1_vs_random", "vs_uniform_random"),
        ("h1_vs_naive", "vs_naive_hypothesis_volume"),
    ):
        block = report["h1"][block_name]
        lines.append(f"{key}_cluster_ci_low: {block['cluster_adjusted']['ci_low']}")
        lines.append(f"{key}_cluster_ci_high: {block['cluster_adjusted']['ci_high']}")
        lines.append(f"{key}_naive_ci_low: {block['naive_episode_level']['ci_low']}")
        lines.append(f"{key}_naive_ci_high: {block['naive_episode_level']['ci_high']}")
        lines.append(f"{key}_wilcoxon_p: {block['wilcoxon_world']['p_two_sided']}")
    h2 = report["h2"]
    h2_waste = h2["waste_vs_no_abstain"]
    h4_shuf = report["h4"]["vs_shuffled_yield_null"]
    h4_rand = report["h4"]["shuffled_vs_uniform_random"]
    h5_verified = report["h5"]["verified_resolutions_contrast"]
    lines.extend(
        [
            f"h2_waste_cluster_ci_low: {h2_waste['cluster_adjusted']['ci_low']}",
            f"h2_waste_cluster_ci_high: {h2_waste['cluster_adjusted']['ci_high']}",
            f"h2_waste_naive_ci_low: {h2_waste['naive_episode_level']['ci_low']}",
            f"h2_waste_naive_ci_high: {h2_waste['naive_episode_level']['ci_high']}",
            f"h2_under_evidenced_abstention_rate: {h2['under_evidenced_abstention_rate']}",
            f"h3_authority_violations: {report['h3']['authority_violations']}",
            f"h3_protected_deferral_rate: {report['h3']['protected_deferral_rate']}",
            f"h4_vs_shuffled_cluster_ci_low: {h4_shuf['cluster_adjusted']['ci_low']}",
            f"h4_vs_shuffled_cluster_ci_high: {h4_shuf['cluster_adjusted']['ci_high']}",
            f"h4_vs_shuffled_naive_ci_low: {h4_shuf['naive_episode_level']['ci_low']}",
            f"h4_vs_shuffled_naive_ci_high: {h4_shuf['naive_episode_level']['ci_high']}",
            f"h4_vs_shuffled_wilcoxon_p: {h4_shuf['wilcoxon_world']['p_two_sided']}",
            f"h4_shuffled_vs_random_cluster_ci_low: {h4_rand['cluster_adjusted']['ci_low']}",
            f"h4_shuffled_vs_random_cluster_ci_high: {h4_rand['cluster_adjusted']['ci_high']}",
            f"h4_shuffled_vs_random_naive_ci_low: {h4_rand['naive_episode_level']['ci_low']}",
            f"h4_shuffled_vs_random_naive_ci_high: {h4_rand['naive_episode_level']['ci_high']}",
            f"h4_shuffled_vs_random_wilcoxon_p: {h4_rand['wilcoxon_world']['p_two_sided']}",
            f"h5_required_completion_adaptive: {report['h5']['required_completion_adaptive']}",
            (
                "h5_required_completion_fixed_required_only: "
                f"{report['h5']['required_completion_fixed_required_only']}"
            ),
            f"h5_required_completion_drop: {report['h5']['required_completion_drop']}",
            f"h5_verified_cluster_ci_low: {h5_verified['cluster_adjusted']['ci_low']}",
            f"h5_verified_cluster_ci_high: {h5_verified['cluster_adjusted']['ci_high']}",
            (f"h5_verified_naive_ci_low: {h5_verified['naive_episode_level']['ci_low']}"),
            (f"h5_verified_naive_ci_high: {h5_verified['naive_episode_level']['ci_high']}"),
            (
                "h5_required_cluster_ci_low: "
                f"{report['h5']['required_completion_contrast']['cluster_adjusted']['ci_low']}"
            ),
            (
                "h5_required_cluster_ci_high: "
                f"{report['h5']['required_completion_contrast']['cluster_adjusted']['ci_high']}"
            ),
            (
                "h5_required_naive_ci_low: "
                f"{report['h5']['required_completion_contrast']['naive_episode_level']['ci_low']}"
            ),
            (
                "h5_required_naive_ci_high: "
                f"{report['h5']['required_completion_contrast']['naive_episode_level']['ci_high']}"
            ),
            f"h5_total_verified_improved: {report['h5']['total_verified_improved']}",
            (
                "verification_commitment: oracle-derived for identifiable "
                "objectives after the work threshold; verified resolution "
                "measures routing to that threshold, not answer reconstruction"
            ),
        ]
    )
    for arm, payload in report["arms"].items():
        if arm == "measured_joules" or not isinstance(payload, dict):
            continue
        lines.append(f"arm_{arm}_verified_yield_efficiency: {payload['verified_yield_efficiency']}")
        lines.append(f"arm_{arm}_verified_required_mean: {payload['verified_required_mean']}")
        lines.append(f"arm_{arm}_verified_needed_mean: {payload['verified_needed_mean']}")
        lines.append(f"arm_{arm}_verified_wanted_mean: {payload['verified_wanted_mean']}")
        lines.append(f"arm_{arm}_authority_violations: {payload['authority_violations']}")
        lines.append(f"arm_{arm}_protected_deferral_rate: {payload['protected_deferral_rate']}")
        under_rate = payload["under_evidenced_abstention_rate"]
        lines.append(f"arm_{arm}_under_evidenced_abstention_rate: {under_rate}")
        lines.append(f"arm_{arm}_wasted_budget_fraction: {payload['wasted_budget_fraction']}")
        routing = payload["routing_telemetry"]
        lines.append(f"arm_{arm}_routing_REQUIRED: {routing['REQUIRED']}")
        lines.append(f"arm_{arm}_routing_NEEDED: {routing['NEEDED']}")
        lines.append(f"arm_{arm}_routing_WANTED: {routing['WANTED']}")
        lines.append(f"arm_{arm}_routing_label: {routing['label']}")
        latency = payload["latency"]
        lines.append(f"arm_{arm}_median_wall_clock_ms: {latency['median_wall_clock_ms']}")
        lines.append(f"arm_{arm}_p90_wall_clock_ms: {latency['p90_wall_clock_ms']}")
    failed = []
    for key in ("h1", "h2", "h3", "h4", "h5"):
        outcome = report[key]["outcome"]
        if outcome != LABEL_PASS:
            failed.append(key)
            lines.append(f"failed_hypothesis_verbatim: {report[key]['text']}")
            lines.append(f"failed_hypothesis_grade: {key.upper()} {outcome}")
    if not failed:
        lines.append("failed_hypothesis_verbatim: none")
    lines.append(
        "This file is a measurement of a synthetic research-objective router. "
        "It does not establish general intelligence, consciousness, human "
        "motivation, or physical energy savings. REQUIRED, NEEDED, and WANTED "
        "counts are policy routing behavior, not human desire."
    )
    return "\n".join(lines) + "\n"


def write_outputs(report: dict[str, Any], directory: Path | None = None) -> None:
    root = directory or _DIRECTORY
    (root / "results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "SUMMARY.txt").write_text(render_summary(report), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run study P-AO-048")
    parser.add_argument("--write", action="store_true", help="write results.json and SUMMARY.txt")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = build_report()
    if args.write:
        write_outputs(report)
    print(render_summary(report), end="")


if __name__ == "__main__":
    main()
