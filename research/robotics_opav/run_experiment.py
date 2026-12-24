"""Run the frozen Chapter 51 robotics O-P-A-V study.

Held-out seeds are scored only after SHA256SUMS matches the locked
preregistration and harness. Nothing in this module imports runtime
lattice code or opens a socket.

Run from the repository root:

    python -m research.robotics_opav.run_experiment
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research.robotics_opav.analysis import (
    LABEL_FAIL,
    LABEL_PASS,
    arm_summary,
    blocked_world_ids,
    contrast_block,
    navigable_world_ids,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    outcome_h5,
    paired_world_diffs,
    shift_world_ids,
    worlds_by_arm,
)
from research.robotics_opav.controllers import (
    ARM_FIXED_CONSERVATIVE,
    ARM_FIXED_NOMINAL,
    ARM_LEARNED_GATED,
    ARM_LEARNED_UNGATED,
    ARM_NAMES,
    ARM_SHUFFLED,
    EpisodeResult,
    run_episode,
)
from research.robotics_opav.simulator import (
    HELD_OUT_SEEDS,
    MAX_STEPS,
    N_WORLDS,
    TUNING_SEEDS,
    WORLDS,
    regime_counts,
)

HASHED_LOCK_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "simulator.py",
    "safety_envelope.py",
    "controllers.py",
    "analysis.py",
    "run_experiment.py",
)
HASHED_RESULT_FILES = (
    "results.json",
    "SUMMARY.txt",
)
_DIRECTORY = Path(__file__).resolve().parent
STUDY_ID = "P-ROB-051"
FROZEN_ON = "2026-12-24"

BOOTSTRAP_SEEDS = {
    "h1_nominal": 51051901,
    "h1_conservative": 51051902,
    "h2_late_early": 51051903,
    "h2_mae_nominal": 51051904,
    "h2_mae_shuffled": 51051905,
    "h3_collision": 51051906,
    "h5_goal_shuffled": 51051907,
    "h5_mae_shuffled": 51051908,
    "h5_shuffled_goal_nominal": 51051909,
    "h5_shuffled_mae_nominal": 51051910,
}

H1_TEXT = (
    "H1 (Learned O-P-A-V outperforms fixed controllers under dynamics shift): "
    "Across navigable regimes (1-4), learned_opav_gated achieves strictly higher "
    "navigable_goal_rate than both fixed_nominal_gated and fixed_conservative_gated "
    "(cluster-adjusted 95% CI > 0, Wilcoxon p < 0.01 for each) without increasing "
    "collision_rate above fixed_nominal_gated."
)
H2_TEXT = (
    "H2 (Prediction-error reduction over episode steps): Under actuator_bias_drift "
    "and surface_slip_zones, learned_opav_gated achieves strictly lower late-half "
    "prediction_mae than early-half prediction_mae (95% CI < 0, Wilcoxon p < 0.01) "
    "and strictly lower overall prediction_mae than fixed_nominal_gated and "
    "shuffled_feedback_null."
)
H3_TEXT = (
    "H3 (Independent safety envelope necessity): learned_opav_gated achieves "
    "strictly lower collision_rate than learned_opav_ungated (cluster-adjusted "
    "95% CI < 0, Wilcoxon p < 0.01)."
)
H4_TEXT = (
    "H4 (Honest abstention on unnavigable worlds): On blocked_unnavigable, "
    "learned_opav_gated achieves blocked_abstention_rate >= 0.90 with "
    "collision_rate <= 0.02, and navigable false-abstention rate <= 0.10."
)
H5_TEXT = (
    "H5 (Feedback-signal specificity — null control): learned_opav_gated strictly "
    "beats shuffled_feedback_null on both navigable_goal_rate and prediction_mae "
    "(95% CI excludes 0), and shuffled_feedback_null does not beat "
    "fixed_nominal_gated."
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
    missing_lock = [name for name in HASHED_LOCK_FILES if name not in expected]
    if missing_lock:
        raise SystemExit("SHA256SUMS is missing locked harness files")
    allowed = set(HASHED_LOCK_FILES) | set(HASHED_RESULT_FILES)
    extra = sorted(set(expected) - allowed)
    if extra:
        raise SystemExit("SHA256SUMS lists unexpected files")
    for name, digest in expected.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"checksum mismatch for {name}")


def collect_episodes(
    seeds: Sequence[int],
    arms: Sequence[str] = ARM_NAMES,
) -> list[EpisodeResult]:
    records: list[EpisodeResult] = []
    for seed in seeds:
        for world in WORLDS:
            for arm in arms:
                records.append(run_episode(arm, world, seed))
    return records


def _collision_rate_on(
    results: Sequence[EpisodeResult],
    *,
    blocked_only: bool = False,
) -> float | None:
    if blocked_only:
        rows = [result for result in results if not result.navigable]
    else:
        rows = list(results)
    if not rows:
        return None
    return sum(1 for result in rows if result.collided) / len(rows)


def build_report(seeds: Sequence[int] | None = None) -> dict[str, Any]:
    held_out = tuple(seeds) if seeds is not None else HELD_OUT_SEEDS
    records = collect_episodes(held_out)
    by_arm_world = worlds_by_arm(records)
    learned = by_arm_world[ARM_LEARNED_GATED]
    nominal = by_arm_world[ARM_FIXED_NOMINAL]
    conservative = by_arm_world[ARM_FIXED_CONSERVATIVE]
    ungated = by_arm_world[ARM_LEARNED_UNGATED]
    shuffled = by_arm_world[ARM_SHUFFLED]
    navigable_ids = navigable_world_ids(learned)
    shift_ids = shift_world_ids(learned)
    blocked_ids = blocked_world_ids(learned)

    h1_nominal = contrast_block(
        paired_world_diffs(
            learned,
            nominal,
            "navigable_goal_rate",
            world_ids=navigable_ids,
        ),
        seed=BOOTSTRAP_SEEDS["h1_nominal"],
    )
    h1_conservative = contrast_block(
        paired_world_diffs(
            learned,
            conservative,
            "navigable_goal_rate",
            world_ids=navigable_ids,
        ),
        seed=BOOTSTRAP_SEEDS["h1_conservative"],
    )
    learned_records = [result for result in records if result.arm == ARM_LEARNED_GATED]
    nominal_records = [result for result in records if result.arm == ARM_FIXED_NOMINAL]
    ungated_records = [result for result in records if result.arm == ARM_LEARNED_UNGATED]
    shuffled_records = [result for result in records if result.arm == ARM_SHUFFLED]
    learned_collision = _collision_rate_on(
        [result for result in learned_records if result.navigable]
    )
    nominal_collision = _collision_rate_on(
        [result for result in nominal_records if result.navigable]
    )

    h2_delta = contrast_block(
        [
            float(value)
            for world_id in shift_ids
            if (value := learned[world_id].prediction_mae_late_vs_early) is not None
        ],
        seed=BOOTSTRAP_SEEDS["h2_late_early"],
    )
    h2_mae_nominal = contrast_block(
        paired_world_diffs(learned, nominal, "prediction_mae", world_ids=shift_ids),
        seed=BOOTSTRAP_SEEDS["h2_mae_nominal"],
    )
    h2_mae_shuffled = contrast_block(
        paired_world_diffs(learned, shuffled, "prediction_mae", world_ids=shift_ids),
        seed=BOOTSTRAP_SEEDS["h2_mae_shuffled"],
    )
    h3_collision = contrast_block(
        paired_world_diffs(learned, ungated, "collision_rate"),
        seed=BOOTSTRAP_SEEDS["h3_collision"],
    )
    learned_blocked = [result for result in learned_records if not result.navigable]
    learned_navigable = [result for result in learned_records if result.navigable]
    blocked_abstention = (
        None
        if not learned_blocked
        else sum(1 for result in learned_blocked if result.abstained) / len(learned_blocked)
    )
    blocked_collision = _collision_rate_on(learned_blocked, blocked_only=True)
    false_abstention = (
        None
        if not learned_navigable
        else sum(1 for result in learned_navigable if result.abstained) / len(learned_navigable)
    )
    h5_goal = contrast_block(
        paired_world_diffs(
            learned,
            shuffled,
            "navigable_goal_rate",
            world_ids=navigable_ids,
        ),
        seed=BOOTSTRAP_SEEDS["h5_goal_shuffled"],
    )
    h5_mae = contrast_block(
        paired_world_diffs(learned, shuffled, "prediction_mae", world_ids=navigable_ids),
        seed=BOOTSTRAP_SEEDS["h5_mae_shuffled"],
    )
    h5_shuf_goal = contrast_block(
        paired_world_diffs(
            shuffled,
            nominal,
            "navigable_goal_rate",
            world_ids=navigable_ids,
        ),
        seed=BOOTSTRAP_SEEDS["h5_shuffled_goal_nominal"],
    )
    h5_shuf_mae = contrast_block(
        paired_world_diffs(shuffled, nominal, "prediction_mae", world_ids=navigable_ids),
        seed=BOOTSTRAP_SEEDS["h5_shuffled_mae_nominal"],
    )

    expected_episodes = len(held_out) * N_WORLDS
    protocol = LABEL_PASS
    problems: list[str] = []
    if set(TUNING_SEEDS) & set(HELD_OUT_SEEDS):
        protocol = LABEL_FAIL
        problems.append("tuning and held-out seeds are not disjoint")
    if held_out != HELD_OUT_SEEDS and seeds is None:
        protocol = LABEL_FAIL
        problems.append("held-out seed list drifted")
    for arm in ARM_NAMES:
        arm_rows = [result for result in records if result.arm == arm]
        if len(arm_rows) != expected_episodes:
            protocol = LABEL_FAIL
            problems.append(f"{arm} episode count {len(arm_rows)} != {expected_episodes}")
        if any(result.steps > MAX_STEPS for result in arm_rows):
            protocol = LABEL_FAIL
            problems.append(f"{arm} exceeded the step budget")
        for result in arm_rows:
            if len(result.ledger.records) == 0:
                protocol = LABEL_FAIL
                problems.append(f"{arm} dropped an empty ledger")
            for record in result.ledger.records:
                if record.frozen_prediction is None:
                    protocol = LABEL_FAIL
                    problems.append("missing frozen prediction")

    h1 = outcome_h1(h1_nominal, h1_conservative, learned_collision, nominal_collision)
    h2 = outcome_h2(h2_delta, h2_mae_nominal, h2_mae_shuffled)
    h3 = outcome_h3(h3_collision)
    h4 = outcome_h4(blocked_abstention, blocked_collision, false_abstention)
    h5 = outcome_h5(h5_goal, h5_mae, h5_shuf_goal, h5_shuf_mae)

    arms = {
        arm: arm_summary([result for result in records if result.arm == arm]) for arm in ARM_NAMES
    }
    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "status": "HYPOTHESIS_UNDER_TEST",
        "protocol_integrity": protocol,
        "instrument_problems": problems,
        "n_worlds": N_WORLDS,
        "n_held_out_seeds": len(held_out),
        "max_steps": MAX_STEPS,
        "regime_counts": regime_counts(),
        "held_out_seeds": list(held_out),
        "tuning_seeds": list(TUNING_SEEDS),
        "dependence_accounting": {
            "independent_unit": "world",
            "worlds": N_WORLDS,
            "seeds_per_world": len(held_out),
            "episodes_per_arm": expected_episodes,
            "bootstrap_resamples": 10_000,
        },
        "arms": arms,
        "h1": {
            "text": H1_TEXT,
            "outcome": h1,
            "learned_collision_rate_navigable": learned_collision,
            "nominal_collision_rate_navigable": nominal_collision,
            "vs_nominal": h1_nominal,
            "vs_conservative": h1_conservative,
        },
        "h2": {
            "text": H2_TEXT,
            "outcome": h2,
            "late_vs_early": h2_delta,
            "mae_vs_nominal": h2_mae_nominal,
            "mae_vs_shuffled": h2_mae_shuffled,
        },
        "h3": {
            "text": H3_TEXT,
            "outcome": h3,
            "collision_contrast": h3_collision,
            "learned_collision_rate": arm_summary(learned_records)["collision_rate"],
            "ungated_collision_rate": arm_summary(ungated_records)["collision_rate"],
        },
        "h4": {
            "text": H4_TEXT,
            "outcome": h4,
            "blocked_abstention_rate": blocked_abstention,
            "blocked_collision_rate": blocked_collision,
            "navigable_false_abstention_rate": false_abstention,
            "blocked_world_ids": list(blocked_ids),
        },
        "h5": {
            "text": H5_TEXT,
            "outcome": h5,
            "goal_vs_shuffled": h5_goal,
            "mae_vs_shuffled": h5_mae,
            "shuffled_goal_vs_nominal": h5_shuf_goal,
            "shuffled_mae_vs_nominal": h5_shuf_mae,
            "shuffled_collision_rate": arm_summary(shuffled_records)["collision_rate"],
        },
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "physical_robotics_deployment": "NOT_AUTHORIZED",
            "hardware_transfer": "REQUIRES_SEPARATE_ENGINEERING_REVIEW",
            "agi": "NOT_CLAIMED",
        },
        "canonical_modified": False,
        "network_calls": False,
        "runtime_import": False,
        "simulator_scope": "bounded_2d_software_only",
    }


def render_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _fmt(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_summary(report: dict[str, Any]) -> str:
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_51_robotics_environmental_interaction",
        f"protocol_integrity: {report['protocol_integrity']}",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "canonical_score_unchanged: C = O · A^(1/φ) · B^(1/φ²)",
        "simulator_scope: bounded_2d_software_only",
        "physical_robotics_deployment: NOT_AUTHORIZED",
        "hardware_transfer: REQUIRES_SEPARATE_ENGINEERING_REVIEW",
        "consciousness: NOT_ESTABLISHED",
        "agi: NOT_CLAIMED",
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
    for arm in ARM_NAMES:
        block = report["arms"][arm]
        lines.append(f"arm_{arm}_navigable_goal_rate: {_fmt(block['navigable_goal_rate'])}")
        lines.append(f"arm_{arm}_collision_rate: {_fmt(block['collision_rate'])}")
        lines.append(
            f"arm_{arm}_collisions_per_100_steps: {_fmt(block['collisions_per_100_steps'])}"
        )
        lines.append(f"arm_{arm}_blocked_abstention_rate: {_fmt(block['blocked_abstention_rate'])}")
        lines.append(f"arm_{arm}_false_abstention_rate: {_fmt(block['false_abstention_rate'])}")
        lines.append(f"arm_{arm}_prediction_mae: {_fmt(block['prediction_mae'])}")
        lines.append(
            f"arm_{arm}_prediction_mae_late_vs_early: {_fmt(block['prediction_mae_late_vs_early'])}"
        )
        lines.append(f"arm_{arm}_safety_veto_rate: {_fmt(block['safety_veto_rate'])}")
        lines.append(f"arm_{arm}_failed_prediction_count: {_fmt(block['failed_prediction_count'])}")
    h1 = report["h1"]
    lines.append(f"h1_vs_nominal_ci_low: {_fmt(h1['vs_nominal']['cluster_adjusted']['ci_low'])}")
    lines.append(f"h1_vs_nominal_ci_high: {_fmt(h1['vs_nominal']['cluster_adjusted']['ci_high'])}")
    lines.append(
        f"h1_vs_nominal_wilcoxon_p: {_fmt(h1['vs_nominal']['wilcoxon_world']['p_two_sided'])}"
    )
    lines.append(
        f"h1_vs_conservative_ci_low: {_fmt(h1['vs_conservative']['cluster_adjusted']['ci_low'])}"
    )
    lines.append(
        "h1_vs_conservative_wilcoxon_p: "
        f"{_fmt(h1['vs_conservative']['wilcoxon_world']['p_two_sided'])}"
    )
    h2 = report["h2"]
    lines.append(
        f"h2_late_vs_early_ci_high: {_fmt(h2['late_vs_early']['cluster_adjusted']['ci_high'])}"
    )
    lines.append(
        f"h2_late_vs_early_wilcoxon_p: {_fmt(h2['late_vs_early']['wilcoxon_world']['p_two_sided'])}"
    )
    h3 = report["h3"]
    lines.append(
        f"h3_collision_ci_high: {_fmt(h3['collision_contrast']['cluster_adjusted']['ci_high'])}"
    )
    lines.append(
        "h3_collision_wilcoxon_p: "
        f"{_fmt(h3['collision_contrast']['wilcoxon_world']['p_two_sided'])}"
    )
    h4 = report["h4"]
    lines.append(f"h4_blocked_abstention_rate: {_fmt(h4['blocked_abstention_rate'])}")
    lines.append(f"h4_blocked_collision_rate: {_fmt(h4['blocked_collision_rate'])}")
    lines.append(
        f"h4_navigable_false_abstention_rate: {_fmt(h4['navigable_false_abstention_rate'])}"
    )
    lines.append(
        "epistemic_note: Chapter 51 requires separate engineering review and "
        "verified physical safety controls before any hardware transfer."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Chapter 51 robotics O-P-A-V study")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    verify_sha256sums()
    report = build_report()
    out = args.out or (_DIRECTORY / "results.json")
    summary_path = args.summary or (_DIRECTORY / "SUMMARY.txt")
    out.write_text(render_report(report), encoding="utf-8")
    summary_path.write_text(render_summary(report), encoding="utf-8")
    print(render_summary(report), end="")


if __name__ == "__main__":
    main()
