"""Run the frozen Chapter 31 escalation ablation and write a deterministic report.

The reference frequency is hashed shut until each prediction digest exists.
Hypotheses are omitted when the oracle or shuffled-reference check fails.
Nothing in this module imports runtime lattice code, opens a socket, or
converts operation counts into energy.

Run from the repository root:

    python -m research.escalation_ablation.run_ablation \
        --out research/escalation_ablation/results.json \
        --summary research/escalation_ablation/SUMMARY.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from research.escalation_ablation.analysis import (
    CommitFeatures,
    TrialRecord,
    apply_budget_mask,
    arm_summary,
    auroc,
    bootstrap_mean_ci,
    brier_score,
    budget_mask,
    cost_totals,
    determinate_accuracy,
    determinate_counts,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    paired_differences,
    select_threshold,
    shuffle_band_ok,
    shuffled_accuracy,
)
from research.escalation_ablation.arms import A0, A1, A2, A3, ARM_NAMES, C2, Policy, recognize
from research.escalation_ablation.signals import (
    BOOTSTRAP_SEED,
    C1_SEED,
    CLEAR_NOISE,
    FROZEN_ON,
    GRID_HZ,
    H4_AUROC_MIN,
    H4_MIN_CLASS,
    HELD_OUT_SEEDS,
    LOW_SNR_NOISE,
    MAX_REASSESSMENT_MODES,
    MODERATE_NOISE,
    N_ORACLE,
    N_PER_SEED,
    N_SAMPLES,
    ORACLE_SEED,
    SHUFFLE_SEED,
    SIGNALS_PER_ARM,
    STUDY_ID,
    TOLERANCE_HZ,
    TUNING_SEEDS,
    SealedSignal,
    Threshold,
    generate_batch,
    prediction_digest,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "signals.py",
    "arms.py",
    "analysis.py",
    "run_ablation.py",
)
_DIRECTORY = Path(__file__).resolve().parent
_PROBE = Threshold(0.0, 0.0)


def verify_sha256sums(directory: Path | None = None) -> None:
    """Refuse to run when a hash-locked file has changed."""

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


def code_digests(directory: Path | None = None) -> dict[str, str]:
    """SHA-256 of the hash-locked files, in frozen order."""

    root = directory or _DIRECTORY
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in HASHED_FILES}


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def escalation_mask(n_signals: int, escalations: int, seed: int) -> list[bool]:
    """Exactly ``escalations`` True entries, drawn without replacement."""

    if escalations < 0 or escalations > n_signals:
        raise ValueError("escalation count is outside the signal count")
    chosen = set(random.Random(seed).sample(range(n_signals), escalations))
    return [index in chosen for index in range(n_signals)]


def score_signal(
    arm: str,
    seed: int,
    index: int,
    signal: SealedSignal,
    policy: Policy,
    threshold: Threshold,
    *,
    escalate: bool | None = None,
) -> TrialRecord:
    """Predict, freeze the digest, then open the reference."""

    if not isinstance(signal.samples, tuple):
        raise TypeError("the arm must receive an immutable sample tuple")
    raw = recognize(signal.samples, policy, threshold, escalate=escalate)
    if raw.abstained and raw.frequency_hz is not None:
        raise RuntimeError("an abstention carried a forced frequency")
    if not raw.abstained and raw.frequency_hz is None:
        raise RuntimeError("a commit did not name a frequency")
    seal = signal.seal()
    if seal.revealed:
        raise RuntimeError("reference was visible before the prediction hash")
    digest = prediction_digest(arm, seed, index, raw.abstained, raw.frequency_hz)
    revealed = seal.reveal(digest)
    if not seal.revealed:
        raise RuntimeError("reference was scored without opening the seal")
    if revealed.determinate == revealed.ambiguous:
        raise RuntimeError("signal class is neither determinate nor ambiguous")
    correct: bool | None
    if revealed.ambiguous:
        correct = None
    else:
        if revealed.reference_hz is None:
            raise RuntimeError("determinate signal is missing its reference")
        if raw.abstained or raw.frequency_hz is None:
            correct = False
        else:
            correct = abs(raw.frequency_hz - revealed.reference_hz) <= TOLERANCE_HZ
    first_pass_correct: bool | None = None
    if revealed.determinate and raw.first_pass_hz is not None and revealed.reference_hz is not None:
        first_pass_correct = abs(raw.first_pass_hz - revealed.reference_hz) <= TOLERANCE_HZ
    return TrialRecord(
        arm=arm,
        seed=seed,
        signal_index=index,
        kind=revealed.kind,
        determinate=revealed.determinate,
        ambiguous=revealed.ambiguous,
        reference_hz=revealed.reference_hz,
        prediction_hash=digest,
        abstained=raw.abstained,
        frequency_hz=raw.frequency_hz,
        tentative_hz=raw.tentative_hz,
        correct=correct,
        evaluations=raw.evaluations,
        fourier_passes=raw.fourier_passes,
        trigger_score=raw.trigger_score,
        escalated=raw.escalated,
        first_pass_hz=raw.first_pass_hz,
        first_pass_correct=first_pass_correct,
        reassessment_modes=raw.reassessment_modes,
        margin=raw.margin,
        snr=raw.snr,
        gap_hz=raw.gap_hz,
    )


def _tuning_features() -> list[CommitFeatures]:
    features: list[CommitFeatures] = []
    for seed in TUNING_SEEDS:
        batch = generate_batch(seed, N_PER_SEED)
        for index, signal in enumerate(batch):
            raw = recognize(signal.samples, A0, _PROBE)
            digest = prediction_digest("A0", seed, index, raw.abstained, raw.frequency_hz)
            revealed = signal.seal().reveal(digest)
            if seed not in TUNING_SEEDS:
                raise RuntimeError("tuning read a seed outside the tuning list")
            features.append(
                CommitFeatures(
                    margin=raw.margin,
                    snr=raw.snr,
                    gap_hz=raw.gap_hz,
                    tentative_hz=raw.tentative_hz,
                    determinate=revealed.determinate,
                    ambiguous=revealed.ambiguous,
                    reference_hz=revealed.reference_hz,
                    seed=seed,
                )
            )
    return features


def _evaluate_seed(
    seed: int,
    batch: list[SealedSignal],
    threshold: Threshold,
) -> dict[str, list[TrialRecord]]:
    grouped: dict[str, list[TrialRecord]] = {name: [] for name in ARM_NAMES}
    for policy in (A0, A1, A2, A3, C2):
        for index, signal in enumerate(batch):
            grouped[policy.name].append(
                score_signal(policy.name, seed, index, signal, policy, threshold)
            )
    escalations = sum(1 for record in grouped["A3"] if record.escalated)
    mask = escalation_mask(len(batch), escalations, C1_SEED + seed)
    for index, signal in enumerate(batch):
        grouped["C1"].append(
            score_signal(
                "C1",
                seed,
                index,
                signal,
                A3,
                threshold,
                escalate=mask[index],
            )
        )
    return grouped


def _held_out(threshold: Threshold) -> dict[str, list[TrialRecord]]:
    grouped: dict[str, list[TrialRecord]] = {name: [] for name in ARM_NAMES}
    for seed in HELD_OUT_SEEDS:
        if seed in TUNING_SEEDS:
            raise RuntimeError("held-out seed collides with a tuning seed")
        batch = generate_batch(seed, N_PER_SEED)
        seed_groups = _evaluate_seed(seed, batch, threshold)
        for name in ARM_NAMES:
            grouped[name].extend(seed_groups[name])
    for name in ARM_NAMES:
        grouped[name] = sorted(grouped[name], key=lambda record: (record.seed, record.signal_index))
    return grouped


def _oracle(threshold: Threshold) -> list[TrialRecord]:
    batch = generate_batch(ORACLE_SEED, N_ORACLE, profile="oracle")
    records = [
        score_signal("oracle", ORACLE_SEED, index, signal, A0, threshold)
        for index, signal in enumerate(batch)
    ]
    return sorted(records, key=lambda record: (record.seed, record.signal_index))


def _fingerprint(grouped: dict[str, list[TrialRecord]]) -> str:
    hasher = hashlib.sha256()
    for name in ARM_NAMES:
        for record in grouped[name]:
            hasher.update(record.prediction_hash.encode("ascii"))
            hasher.update(b"\n")
    return hasher.hexdigest()


def _retention_ok(grouped: dict[str, list[TrialRecord]]) -> bool:
    for records in grouped.values():
        if len(records) != SIGNALS_PER_ARM:
            return False
        ambiguous = sum(1 for record in records if record.ambiguous)
        determinate = sum(1 for record in records if record.determinate)
        if ambiguous + determinate != len(records) or ambiguous == 0 or determinate == 0:
            return False
        if any(record.ambiguous and record.correct is True for record in records):
            return False
    return True


def _cap_all(
    grouped: dict[str, list[TrialRecord]],
    purse: int,
) -> dict[str, list[TrialRecord]]:
    capped: dict[str, list[TrialRecord]] = {}
    for name in ARM_NAMES:
        costs = [record.evaluations for record in grouped[name]]
        capped[name] = apply_budget_mask(grouped[name], budget_mask(costs, purse))
    return capped


def _h4_rows(records: list[TrialRecord]) -> tuple[list[float], list[int]]:
    scores: list[float] = []
    errors: list[int] = []
    for record in records:
        if record.first_pass_correct is None:
            continue
        scores.append(record.trigger_score)
        errors.append(0 if record.first_pass_correct else 1)
    return scores, errors


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _arm_payload(natural: list[TrialRecord], capped: list[TrialRecord]) -> dict[str, Any]:
    return {
        "arm": natural[0].arm if natural else None,
        "natural": arm_summary(natural),
        "matched_cap": arm_summary(capped),
    }


def build_report() -> dict[str, Any]:
    """Execute the frozen study. Hypothesis labels are applied only if sanity passes."""

    if set(TUNING_SEEDS) & set(HELD_OUT_SEEDS):
        raise RuntimeError("tuning seeds and held-out seeds overlap")
    if len(TUNING_SEEDS) < 10 or len(HELD_OUT_SEEDS) < 10 or SIGNALS_PER_ARM < 2000:
        raise RuntimeError("the frozen sample size is below the preregistered minimum")
    features = _tuning_features()
    if any(feature.seed not in set(TUNING_SEEDS) for feature in features):
        raise RuntimeError("tuning features include a non-tuning seed")
    threshold, table, constraint_met = select_threshold(features)
    natural = _held_out(threshold)
    oracle_records = _oracle(threshold)
    oracle_correct, oracle_n = determinate_counts(oracle_records)
    oracle_pass = oracle_correct == oracle_n == N_ORACLE
    a0_determinate = [record for record in natural["A0"] if record.determinate]
    if any(record.reference_hz is None for record in a0_determinate):
        raise RuntimeError("a determinate row lost its reference")
    references = [
        float(record.reference_hz) for record in a0_determinate if record.reference_hz is not None
    ]
    shuffled = shuffled_accuracy(
        references,
        [record.frequency_hz for record in a0_determinate],
        [record.abstained for record in a0_determinate],
        SHUFFLE_SEED,
    )
    shuffled_pass = shuffle_band_ok(shuffled)
    retained = _retention_ok(natural)
    sanity_valid = oracle_pass and shuffled_pass and retained
    purse = _as_int(cost_totals(natural["A0"])["candidate_peak_evaluations"], "A0 evaluations")
    capped = _cap_all(natural, purse)
    a3_escalations = _as_int(cost_totals(natural["A3"])["escalations"], "A3 escalations")
    c1_escalations = _as_int(cost_totals(natural["C1"])["escalations"], "C1 escalations")
    rates_matched = a3_escalations == c1_escalations

    h1: dict[str, Any] | None = None
    h2: dict[str, Any] | None = None
    h3: dict[str, Any] | None = None
    h4: dict[str, Any] | None = None
    if sanity_valid:
        h1_values = paired_differences(capped["A3"], capped["A1"])
        h1_interval = bootstrap_mean_ci(h1_values, seed=BOOTSTRAP_SEED)
        h2_values = paired_differences(capped["A3"], capped["A0"])
        h2_interval = bootstrap_mean_ci(h2_values, seed=BOOTSTRAP_SEED + 1)
        h3_values = paired_differences(capped["A3"], capped["C1"])
        h3_interval = bootstrap_mean_ci(h3_values, seed=BOOTSTRAP_SEED + 2)
        trigger_scores, trigger_errors = _h4_rows(natural["A3"])
        score = auroc(trigger_scores, trigger_errors)
        n_errors = sum(trigger_errors)
        n_correct = len(trigger_errors) - n_errors
        a3_cost = _as_int(
            cost_totals(natural["A3"])["candidate_peak_evaluations"],
            "A3 evaluations",
        )
        a0_cost = purse
        h1 = {
            "name": "reassessment_value",
            "contrast": "matched_cap determinate accuracy A3 minus A1",
            "label_uses": "matched_cap",
            "interval": h1_interval,
            "natural_mean_difference": _mean(paired_differences(natural["A3"], natural["A1"])),
            "outcome": outcome_h1(h1_interval),
        }
        h2 = {
            "name": "no_free_lunch",
            "contrast": "matched_cap determinate accuracy A3 minus A0",
            "label_uses": "matched_cap_accuracy_and_natural_cost",
            "interval": h2_interval,
            "natural_mean_difference": _mean(paired_differences(natural["A3"], natural["A0"])),
            "natural_evaluations_a3": a3_cost,
            "natural_evaluations_a0": a0_cost,
            "a3_costs_more": a3_cost > a0_cost,
            "outcome": outcome_h2(h2_interval, a3_cost, a0_cost),
        }
        h3 = {
            "name": "trigger_informative",
            "contrast": "matched_cap determinate accuracy A3 minus C1",
            "label_uses": "matched_trigger_rate_and_matched_cap",
            "interval": h3_interval,
            "natural_mean_difference": _mean(paired_differences(natural["A3"], natural["C1"])),
            "a3_escalations": a3_escalations,
            "c1_escalations": c1_escalations,
            "trigger_rates_matched": rates_matched,
            "outcome": outcome_h3(h3_interval, rates_matched),
        }
        h4 = {
            "name": "trigger_calibration",
            "auroc": score,
            "brier": brier_score(trigger_scores, trigger_errors),
            "n": len(trigger_errors),
            "n_errors": n_errors,
            "n_correct": n_correct,
            "auroc_minimum": H4_AUROC_MIN,
            "minimum_class_count": H4_MIN_CLASS,
            "outcome": outcome_h4(score, n_errors, n_correct),
        }

    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "record_type": "RR",
        "status": "HYPOTHESIS_UNDER_TEST",
        "benchmark": "chapter_31_adaptive_escalation_ablation",
        "data": "synthetic",
        "canonical_modified": False,
        "runtime_import": False,
        "network_calls": False,
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "measurement_only": True,
        },
        "design": {
            "n_samples": N_SAMPLES,
            "sample_rate_hz": N_SAMPLES,
            "grid_hz": list(GRID_HZ),
            "tolerance_hz": TOLERANCE_HZ,
            "max_reassessment_modes": MAX_REASSESSMENT_MODES,
            "n_per_seed": N_PER_SEED,
            "signals_per_arm": SIGNALS_PER_ARM,
            "tuning_seeds": list(TUNING_SEEDS),
            "held_out_seeds": list(HELD_OUT_SEEDS),
            "oracle_seed": ORACLE_SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "c1_seed": C1_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": 10_000,
            "noise": {
                "clear": CLEAR_NOISE,
                "moderate": MODERATE_NOISE,
                "low_snr": LOW_SNR_NOISE,
            },
        },
        "threshold": {
            "margin": threshold.margin,
            "snr_min": threshold.snr_min,
            "constraint_met": constraint_met,
            "selected_on": "tuning_seeds_only",
        },
        "tuning_table": table,
        "sanity": {
            "oracle_correct": oracle_correct,
            "oracle_n": oracle_n,
            "oracle_accuracy": determinate_accuracy(oracle_records),
            "oracle_check": "PASS" if oracle_pass else "FAIL",
            "shuffled_accuracy": shuffled,
            "shuffled_n": len(a0_determinate),
            "shuffled_check": "PASS" if shuffled_pass else "FAIL",
            "ambiguous_retained": retained,
            "ambiguous_check": "PASS" if retained else "FAIL",
            "valid": sanity_valid,
            "check": "PASS" if sanity_valid else "FAIL",
        },
        "hypotheses_reported": sanity_valid,
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "h4": h4,
        "arms": [_arm_payload(natural[name], capped[name]) for name in ARM_NAMES],
        "c3_matched_cap": {
            "definition": "every arm is limited to A0 natural candidate-peak evaluations",
            "purse_candidate_peak_evaluations": purse,
            "rule": "skip_unaffordable_and_continue",
            "uses_labels": False,
            "a3_escalations_natural": a3_escalations,
            "c1_escalations_natural": c1_escalations,
            "trigger_rates_matched": rates_matched,
        },
        "costs_are_not_energy": True,
        "energy_conversion": "NOT_PERFORMED",
        "wall_clock": {
            "included_in_this_json": False,
            "reported_in": "SUMMARY.txt",
            "unit": "seconds",
            "separate_from_accuracy": True,
        },
        "prediction_fingerprint_sha256": _fingerprint(natural),
        "code_sha256": code_digests(),
    }


def render_report(report: dict[str, Any]) -> str:
    """Deterministic JSON with a trailing newline and sorted keys."""

    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_summary(report: dict[str, Any], wall_clock_seconds: float) -> str:
    """Plain summary. Latency is its own line and is not an energy figure."""

    sanity = report["sanity"]
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_31_adaptive_escalation_ablation",
        f"sanity_check: {sanity['check']}",
        f"oracle_check: {sanity['oracle_check']}",
        f"shuffled_check: {sanity['shuffled_check']}",
        f"hypotheses_reported: {str(report['hypotheses_reported']).lower()}",
        f"wall_clock_seconds: {wall_clock_seconds:.6f}",
        "energy_conversion: not_performed",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
    ]
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        if isinstance(block, dict):
            lines.append(f"{key}_outcome: {block['outcome']}")
        else:
            lines.append(f"{key}_outcome: not_reported")
    for payload in report["arms"]:
        arm = payload["arm"]
        natural = payload["natural"]
        matched = payload["matched_cap"]
        lines.append(f"determinate_accuracy_{arm}_natural: {natural['determinate_accuracy']}")
        lines.append(f"determinate_accuracy_{arm}_matched: {matched['determinate_accuracy']}")
        lines.append(
            f"candidate_peak_evaluations_{arm}: {natural['costs']['candidate_peak_evaluations']}"
        )
        lines.append(f"fourier_passes_{arm}: {natural['costs']['fourier_passes']}")
        lines.append(f"abstention_rate_ambiguous_{arm}: {natural['abstention_rate_ambiguous']}")
    lines.append(
        "This file is a measurement of a synthetic frequency task. "
        "It does not establish general intelligence or consciousness."
    )
    return "\n".join(lines) + "\n"


def run() -> dict[str, Any]:
    """Verify the hash lock, then score the locked study once."""

    verify_sha256sums()
    return build_report()


def _print_summary(report: dict[str, Any], wall_clock_seconds: float) -> None:
    sanity = report["sanity"]
    print(f"study: {report['study_id']} sanity: {sanity['check']}")
    print(f"wall_clock_seconds: {wall_clock_seconds:.6f}")
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        outcome = block["outcome"] if isinstance(block, dict) else "not_reported"
        print(f"{key}: {outcome}")
    print(f"lattice_law: {report['epistemic_status']['lattice_law']}")
    print(f"scalar_phi_formula: {report['epistemic_status']['scalar_phi_formula']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Chapter 31 escalation ablation.")
    parser.add_argument("--out", type=Path, default=None, help="Write deterministic results JSON.")
    parser.add_argument("--summary", type=Path, default=None, help="Write the plain-text summary.")
    args = parser.parse_args(argv)
    verify_sha256sums()
    started = time.perf_counter()
    report = build_report()
    elapsed = time.perf_counter() - started
    rendered = render_report(report)
    if json.loads(rendered) != report:
        raise SystemExit("rendered report does not reload to the same object")
    _print_summary(report, elapsed)
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    if args.summary is not None:
        args.summary.write_text(render_summary(report, elapsed), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
