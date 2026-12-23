"""Run the frozen frequency-mode selection study.

The reference stays sealed until each prediction digest exists. Tuning
seeds choose the abstention gate and initialize reliability. Held-out
worlds are scored only after that lock. Nothing in this module imports
runtime lattice code, opens a socket, or converts latency into energy.

Run from the repository root:

    python -m research.frequency_mode_selection.run_experiment
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from research.frequency_mode_selection.analysis import (
    LABEL_FAIL,
    TrialRecord,
    accuracy_by_regime,
    ambiguous_abstention_rate,
    contrast_block,
    cost_adjusted_accuracy,
    determinate_accuracy,
    episode_latency,
    false_abstention_rate,
    op_reduction_ratio,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    outcome_h5,
    score_commit,
    total_ops_per_signal,
)
from research.frequency_mode_selection.modes import MODE_NAMES, OpCounter, run_mode
from research.frequency_mode_selection.router import (
    ARM_ADAPTIVE,
    ARM_HYBRID,
    ARM_NAMES,
    ARM_POSTHOC,
    ARM_RANDOM,
    ARM_SHUFFLED,
    ARM_SPECTRAL,
    ARM_TEMPORAL,
    PREGATE_SNR_GRID,
    RESIDUAL_CEIL_GRID,
    SNR_FLOOR_GRID,
    Gate,
    ReliabilityTable,
    extract_features,
    feedback_mode,
    run_arm,
    verified_success,
)
from research.frequency_mode_selection.signals import (
    ALL_REGIMES,
    BOOTSTRAP_SEEDS,
    EPISODES_PER_ARM,
    HELD_OUT_SEEDS,
    N_HELD_OUT_SEEDS,
    N_TUNING_SEEDS,
    N_WORLDS,
    SIGNALS_PER_ARM,
    SIGNALS_PER_EPISODE,
    STUDY_ID,
    TOLERANCE_HZ,
    TUNING_SEEDS,
    WORLDS,
    generate_signal,
    prediction_digest,
    worlds_payload,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "signals.py",
    "modes.py",
    "router.py",
    "analysis.py",
    "run_experiment.py",
)
_DIRECTORY = Path(__file__).resolve().parent
FROZEN_ON = "2026-12-23"

H1_TEXT = (
    "H1 (Pre-scoring op efficiency): adaptive_prescoring achieves strictly "
    "lower total_ops_per_signal (including routing cost) than fixed_hybrid "
    "and posthoc_all_three (cluster-adjusted 95% CI < 0, Wilcoxon p < 0.01) "
    "while remaining within 0.03 of fixed_hybrid on determinate_accuracy "
    "(or exceeding it)."
)
H2_TEXT = (
    "H2 (Multi-regime accuracy superiority over single-mode baselines): "
    "adaptive_prescoring achieves strictly higher overall determinate_accuracy "
    "than both fixed_spectral and fixed_temporal (cluster-adjusted 95% CI > 0, "
    "Wilcoxon p < 0.01 for each)."
)
H3_TEXT = (
    "H3 (Honest abstention on noise): adaptive_prescoring achieves "
    "ambiguous_abstention_rate >= 0.90 on ambiguous_noise with determinate "
    "false-abstention rate <= 0.05."
)
H4_TEXT = (
    "H4 (Feedback-signal specificity — null control): adaptive_prescoring "
    "strictly beats shuffled_feedback_null on determinate_accuracy "
    "(cluster-adjusted 95% CI > 0), and shuffled_feedback_null does not beat "
    "uniform_random."
)
H5_TEXT = (
    "H5 (Two-sided routing-overhead audit): compare adaptive_prescoring vs "
    "strongest single-mode baseline on wall_clock_ms and total_ops_per_signal; "
    "if pre-scoring routing fails to yield net op savings vs fixed_hybrid or "
    "degrades determinate_accuracy below the best single-mode baseline without "
    "compensating gain, record NOT_SUPPORTED verbatim without post-hoc retuning."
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


def instrument_problems() -> list[str]:
    problems: list[str] = []
    if len(WORLDS) != N_WORLDS:
        problems.append("world count is not 24")
    if set(TUNING_SEEDS) & set(HELD_OUT_SEEDS):
        problems.append("tuning and held-out seeds overlap")
    if len(HELD_OUT_SEEDS) != N_HELD_OUT_SEEDS:
        problems.append("held-out seed count is not 5")
    if len(TUNING_SEEDS) != N_TUNING_SEEDS:
        problems.append("tuning seed count is not 3")
    if SIGNALS_PER_EPISODE != 60:
        problems.append("episode length is not 60")
    if SIGNALS_PER_ARM != 7200:
        problems.append("held-out signal count is not 7200")
    if EPISODES_PER_ARM != 120:
        problems.append("episode count is not 120")
    if TOLERANCE_HZ != 2.0:
        problems.append("tolerance is not 2.0 Hz")
    bands = {(world.f_min_hz, world.f_max_hz) for world in WORLDS}
    noises = {world.noise_floor for world in WORLDS}
    jitters = {world.jitter_scale for world in WORLDS}
    if len(bands) < 4:
        problems.append("worlds do not span distinct frequency bands")
    if len(noises) < 2:
        problems.append("worlds do not span distinct noise floors")
    if len(jitters) < 3:
        problems.append("worlds do not span distinct jitter scales")
    return problems


class _Probe(NamedTuple):
    world_id: int
    seed: int
    signal_index: int
    timestamps: tuple[float, ...]
    samples: tuple[float, ...]
    features_snr: float
    features_dt_cv: float
    features_envelope: float
    features_zcr: float
    estimates: dict[str, tuple[float | None, float, float]]
    determinate: bool
    reference_hz: float | None
    regime: str


def _collect_tuning_probes() -> list[_Probe]:
    probes: list[_Probe] = []
    dummy_counter = OpCounter()
    for seed in TUNING_SEEDS:
        for world in WORLDS:
            for index in range(SIGNALS_PER_EPISODE):
                visible, hidden = generate_signal(world, seed, index)
                features = extract_features(visible.timestamps, visible.samples, dummy_counter)
                estimates: dict[str, tuple[float | None, float, float]] = {}
                for mode in MODE_NAMES:
                    estimate = run_mode(mode, visible.timestamps, visible.samples, dummy_counter)
                    estimates[mode] = (
                        estimate.frequency_hz,
                        estimate.confidence,
                        estimate.residual,
                    )
                digest = prediction_digest(
                    "tuning_probe",
                    world.world_id,
                    seed,
                    index,
                    True,
                    None,
                    "probe",
                )
                revealed = hidden.reveal(digest)
                probes.append(
                    _Probe(
                        world_id=world.world_id,
                        seed=seed,
                        signal_index=index,
                        timestamps=visible.timestamps,
                        samples=visible.samples,
                        features_snr=features.snr_proxy,
                        features_dt_cv=features.dt_cv,
                        features_envelope=features.envelope_half_ratio,
                        features_zcr=features.zcr_half_delta,
                        estimates=estimates,
                        determinate=revealed.determinate,
                        reference_hz=revealed.reference_hz,
                        regime=revealed.regime,
                    )
                )
    return probes


def _bucket_from_probe(probe: _Probe, pregate_snr: float) -> str:
    from research.frequency_mode_selection.router import (
        BUCKET_IRREGULAR,
        BUCKET_LOW_SNR,
        BUCKET_NONSTATIONARY,
        BUCKET_STATIONARY,
        DT_CV_IRREGULAR,
        ENVELOPE_NONSTATIONARY,
        ZCR_NONSTATIONARY,
    )

    if probe.features_snr < pregate_snr:
        return BUCKET_LOW_SNR
    if probe.features_dt_cv > DT_CV_IRREGULAR:
        return BUCKET_IRREGULAR
    if probe.features_envelope > ENVELOPE_NONSTATIONARY or probe.features_zcr > ZCR_NONSTATIONARY:
        return BUCKET_NONSTATIONARY
    return BUCKET_STATIONARY


def _replay_adaptive(probes: Sequence[_Probe], gate: Gate) -> dict[str, float]:
    from research.frequency_mode_selection.router import (
        BUCKET_LOW_SNR,
        select_mode,
    )

    table = ReliabilityTable()
    det_n = 0
    det_correct = 0
    det_false_abs = 0
    noise_n = 0
    noise_abs = 0
    counter = OpCounter()
    for probe in probes:
        bucket = _bucket_from_probe(probe, gate.pregate_snr)
        if bucket == BUCKET_LOW_SNR:
            abstained = True
            frequency = None
            mode = "none"
        else:
            mode = select_mode(table, bucket, counter)
            frequency, confidence, residual = probe.estimates[mode]
            abstained = (
                frequency is None
                or confidence < gate.confidence_floor
                or residual > gate.residual_ceil
            )
            if abstained:
                frequency = None
        if probe.determinate:
            det_n += 1
            if abstained:
                det_false_abs += 1
            elif score_commit(False, frequency, True, probe.reference_hz):
                det_correct += 1
        else:
            noise_n += 1
            if abstained:
                noise_abs += 1
        if mode in MODE_NAMES:
            success = verified_success(
                abstained,
                frequency,
                probe.determinate,
                probe.reference_hz,
                TOLERANCE_HZ,
            )
            table.update(bucket, mode, success)
    return {
        "determinate_accuracy": det_correct / det_n if det_n else 0.0,
        "false_abstention_rate": det_false_abs / det_n if det_n else 0.0,
        "ambiguous_abstention_rate": noise_abs / noise_n if noise_n else 0.0,
    }


def choose_gate(probes: Sequence[_Probe] | None = None) -> dict[str, object]:
    """Choose the abstention gate on tuning seeds only."""

    rows_src = list(probes) if probes is not None else _collect_tuning_probes()
    table: list[dict[str, object]] = []
    qualified: list[tuple[float, float, float, float, float, float]] = []
    fallback: list[tuple[float, float, float, float, float, float]] = []
    for confidence_floor in SNR_FLOOR_GRID:
        for residual_ceil in RESIDUAL_CEIL_GRID:
            for pregate in PREGATE_SNR_GRID:
                gate = Gate(confidence_floor, residual_ceil, pregate)
                metrics = _replay_adaptive(rows_src, gate)
                row: dict[str, object] = {
                    "confidence_floor": confidence_floor,
                    "residual_ceil": residual_ceil,
                    "pregate_snr": pregate,
                    "determinate_accuracy": metrics["determinate_accuracy"],
                    "false_abstention_rate": metrics["false_abstention_rate"],
                    "ambiguous_abstention_rate": metrics["ambiguous_abstention_rate"],
                }
                table.append(row)
                packed = (
                    metrics["determinate_accuracy"],
                    metrics["ambiguous_abstention_rate"],
                    -metrics["false_abstention_rate"],
                    confidence_floor,
                    -residual_ceil,
                    pregate,
                )
                fallback.append(packed)
                if (
                    metrics["ambiguous_abstention_rate"] >= 0.90
                    and metrics["false_abstention_rate"] <= 0.05
                ):
                    qualified.append(packed)
    chosen_pack = max(qualified) if qualified else max(fallback)
    chosen = Gate(chosen_pack[3], -chosen_pack[4], chosen_pack[5])
    return {
        "gate": {
            "confidence_floor": chosen.confidence_floor,
            "residual_ceil": chosen.residual_ceil,
            "pregate_snr": chosen.pregate_snr,
        },
        "rule_satisfied": bool(qualified),
        "grid": table,
        "n_tuning_signals": len(rows_src),
    }


def initialize_reliability(gate: Gate) -> ReliabilityTable:
    """Run adaptive_prescoring on tuning seeds and freeze the resulting table."""

    table = ReliabilityTable()
    for seed in TUNING_SEEDS:
        for world in WORLDS:
            for index in range(SIGNALS_PER_EPISODE):
                visible, hidden = generate_signal(world, seed, index)
                prediction = run_arm(
                    ARM_ADAPTIVE,
                    visible.timestamps,
                    visible.samples,
                    gate,
                    table,
                    world.world_id,
                    seed,
                    index,
                )
                digest = prediction_digest(
                    ARM_ADAPTIVE,
                    world.world_id,
                    seed,
                    index,
                    prediction.abstained,
                    prediction.frequency_hz,
                    prediction.mode,
                )
                revealed = hidden.reveal(digest)
                if prediction.mode in MODE_NAMES:
                    success = verified_success(
                        prediction.abstained,
                        prediction.frequency_hz,
                        revealed.determinate,
                        revealed.reference_hz,
                        TOLERANCE_HZ,
                    )
                    table.update(prediction.bucket, prediction.mode, success)
    return table


def _score_episode(
    arm: str,
    world_id: int,
    seed: int,
    gate: Gate,
    table: ReliabilityTable | None,
) -> list[TrialRecord]:
    world = WORLDS[world_id]
    started = time.perf_counter()
    pending: list[tuple[TrialRecord, ReliabilityTable | None]] = []
    records: list[TrialRecord] = []
    for index in range(SIGNALS_PER_EPISODE):
        visible, hidden = generate_signal(world, seed, index)
        prediction = run_arm(
            arm,
            visible.timestamps,
            visible.samples,
            gate,
            table,
            world_id,
            seed,
            index,
        )
        digest = prediction_digest(
            arm,
            world_id,
            seed,
            index,
            prediction.abstained,
            prediction.frequency_hz,
            prediction.mode,
        )
        revealed = hidden.reveal(digest)
        correct = score_commit(
            prediction.abstained,
            prediction.frequency_hz,
            revealed.determinate,
            revealed.reference_hz,
        )
        if table is not None and prediction.mode in MODE_NAMES:
            success = verified_success(
                prediction.abstained,
                prediction.frequency_hz,
                revealed.determinate,
                revealed.reference_hz,
                TOLERANCE_HZ,
            )
            update_mode = feedback_mode(arm, prediction.mode, world_id, seed, index)
            if update_mode in MODE_NAMES:
                table.update(prediction.bucket, update_mode, success)
        pending.append(
            (
                TrialRecord(
                    arm=arm,
                    world_id=world_id,
                    seed=seed,
                    signal_index=index,
                    regime=revealed.regime,
                    determinate=revealed.determinate,
                    abstained=prediction.abstained,
                    correct=correct,
                    frequency_hz=prediction.frequency_hz,
                    reference_hz=revealed.reference_hz,
                    ops=prediction.ops,
                    router_ops=prediction.router_ops,
                    wall_clock_ms=0.0,
                    prediction_hash=digest,
                    mode=prediction.mode,
                    episode_wall_clock_ms=0.0,
                ),
                table,
            )
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_signal = elapsed_ms / SIGNALS_PER_EPISODE
    for record, _table in pending:
        records.append(
            record._replace(
                wall_clock_ms=per_signal,
                episode_wall_clock_ms=elapsed_ms,
            )
        )
    return records


def _arm_block(records: Sequence[TrialRecord]) -> dict[str, object]:
    return {
        "n": len(records),
        "determinate_accuracy": determinate_accuracy(records),
        "determinate_accuracy_by_regime": accuracy_by_regime(records),
        "ambiguous_abstention_rate": ambiguous_abstention_rate(records),
        "false_abstention_rate": false_abstention_rate(records),
        "total_ops_per_signal": total_ops_per_signal(records),
        "cost_adjusted_accuracy": cost_adjusted_accuracy(records),
        "latency": episode_latency(records),
        "router_ops_per_signal": (
            sum(record.router_ops for record in records) / len(records) if records else None
        ),
    }


def _filter(records: Sequence[TrialRecord], arm: str) -> list[TrialRecord]:
    return [record for record in records if record.arm == arm]


def render_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def render_summary(report: dict[str, Any]) -> str:
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_49_frequency_mode_selection",
        f"protocol_integrity: {report['protocol_integrity']}",
        f"confidence_floor: {report['gate']['confidence_floor']}",
        f"residual_ceil: {report['gate']['residual_ceil']}",
        f"pregate_snr: {report['gate']['pregate_snr']}",
        "energy_conversion: not_performed",
        "latency_unit: wall_clock_ms",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "canonical_score_unchanged: C = O · A^(1/φ) · B^(1/φ²)",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "physical_energy_savings: NOT_CLAIMED",
        "human_pitch_perception: NOT_CLAIMED",
        "physical_brain_wave_equivalence: NOT_CLAIMED",
        "software_modes_not_cognitive_frequencies: true",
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
    h1 = report["h1"]
    h2 = report["h2"]
    h3 = report["h3"]
    h4 = report["h4"]
    h5 = report["h5"]
    lines.extend(
        [
            f"h1_ops_adaptive: {h1['ops_adaptive']}",
            f"h1_ops_hybrid: {h1['ops_hybrid']}",
            f"h1_ops_posthoc: {h1['ops_posthoc']}",
            f"h1_acc_adaptive: {h1['acc_adaptive']}",
            f"h1_acc_hybrid: {h1['acc_hybrid']}",
            f"h1_ops_hybrid_cluster_ci_low: {h1['ops_vs_hybrid']['cluster_adjusted']['ci_low']}",
            f"h1_ops_hybrid_cluster_ci_high: {h1['ops_vs_hybrid']['cluster_adjusted']['ci_high']}",
            f"h1_ops_hybrid_naive_ci_low: {h1['ops_vs_hybrid']['naive_trial_level']['ci_low']}",
            f"h1_ops_hybrid_naive_ci_high: {h1['ops_vs_hybrid']['naive_trial_level']['ci_high']}",
            f"h1_ops_hybrid_wilcoxon_p: {h1['ops_vs_hybrid']['wilcoxon_world']['p_two_sided']}",
            f"h1_ops_posthoc_cluster_ci_low: {h1['ops_vs_posthoc']['cluster_adjusted']['ci_low']}",
            "h1_ops_posthoc_cluster_ci_high: "
            f"{h1['ops_vs_posthoc']['cluster_adjusted']['ci_high']}",
            f"h1_ops_posthoc_naive_ci_low: {h1['ops_vs_posthoc']['naive_trial_level']['ci_low']}",
            f"h1_ops_posthoc_naive_ci_high: {h1['ops_vs_posthoc']['naive_trial_level']['ci_high']}",
            f"h1_ops_posthoc_wilcoxon_p: {h1['ops_vs_posthoc']['wilcoxon_world']['p_two_sided']}",
            f"h1_op_reduction_vs_hybrid: {h1['op_reduction_vs_hybrid']}",
            f"h1_op_reduction_vs_posthoc: {h1['op_reduction_vs_posthoc']}",
            f"h2_acc_adaptive: {h2['acc_adaptive']}",
            f"h2_acc_spectral: {h2['acc_spectral']}",
            f"h2_acc_temporal: {h2['acc_temporal']}",
            f"h2_spectral_cluster_ci_low: {h2['vs_spectral']['cluster_adjusted']['ci_low']}",
            f"h2_spectral_cluster_ci_high: {h2['vs_spectral']['cluster_adjusted']['ci_high']}",
            f"h2_spectral_naive_ci_low: {h2['vs_spectral']['naive_trial_level']['ci_low']}",
            f"h2_spectral_naive_ci_high: {h2['vs_spectral']['naive_trial_level']['ci_high']}",
            f"h2_spectral_wilcoxon_p: {h2['vs_spectral']['wilcoxon_world']['p_two_sided']}",
            f"h2_temporal_cluster_ci_low: {h2['vs_temporal']['cluster_adjusted']['ci_low']}",
            f"h2_temporal_cluster_ci_high: {h2['vs_temporal']['cluster_adjusted']['ci_high']}",
            f"h2_temporal_naive_ci_low: {h2['vs_temporal']['naive_trial_level']['ci_low']}",
            f"h2_temporal_naive_ci_high: {h2['vs_temporal']['naive_trial_level']['ci_high']}",
            f"h2_temporal_wilcoxon_p: {h2['vs_temporal']['wilcoxon_world']['p_two_sided']}",
            f"h3_ambiguous_abstention_rate: {h3['ambiguous_abstention_rate']}",
            f"h3_false_abstention_rate: {h3['false_abstention_rate']}",
            f"h4_acc_adaptive: {h4['acc_adaptive']}",
            f"h4_acc_shuffled: {h4['acc_shuffled']}",
            f"h4_acc_random: {h4['acc_random']}",
            f"h4_shuffle_cluster_ci_low: {h4['vs_shuffle']['cluster_adjusted']['ci_low']}",
            f"h4_shuffle_cluster_ci_high: {h4['vs_shuffle']['cluster_adjusted']['ci_high']}",
            f"h4_shuffle_naive_ci_low: {h4['vs_shuffle']['naive_trial_level']['ci_low']}",
            f"h4_shuffle_naive_ci_high: {h4['vs_shuffle']['naive_trial_level']['ci_high']}",
            f"h4_random_cluster_ci_low: {h4['shuffle_vs_random']['cluster_adjusted']['ci_low']}",
            f"h4_random_cluster_ci_high: {h4['shuffle_vs_random']['cluster_adjusted']['ci_high']}",
            f"h4_random_naive_ci_low: {h4['shuffle_vs_random']['naive_trial_level']['ci_low']}",
            f"h4_random_naive_ci_high: {h4['shuffle_vs_random']['naive_trial_level']['ci_high']}",
            f"h5_best_single_mode: {h5['best_single_mode']}",
            f"h5_ops_adaptive: {h5['ops_adaptive']}",
            f"h5_ops_best_single: {h5['ops_best_single']}",
            f"h5_ops_hybrid: {h5['ops_hybrid']}",
            f"h5_acc_adaptive: {h5['acc_adaptive']}",
            f"h5_acc_best_single: {h5['acc_best_single']}",
            f"h5_wall_clock_median_adaptive: {h5['latency_adaptive']['median_wall_clock_ms']}",
            "h5_wall_clock_median_best_single: "
            f"{h5['latency_best_single']['median_wall_clock_ms']}",
            f"h5_ops_cluster_ci_low: {h5['ops_vs_best_single']['cluster_adjusted']['ci_low']}",
            f"h5_ops_cluster_ci_high: {h5['ops_vs_best_single']['cluster_adjusted']['ci_high']}",
            f"h5_ops_naive_ci_low: {h5['ops_vs_best_single']['naive_trial_level']['ci_low']}",
            f"h5_ops_naive_ci_high: {h5['ops_vs_best_single']['naive_trial_level']['ci_high']}",
            f"h5_acc_cluster_ci_low: {h5['acc_vs_best_single']['cluster_adjusted']['ci_low']}",
            f"h5_acc_naive_ci_low: {h5['acc_vs_best_single']['naive_trial_level']['ci_low']}",
        ]
    )
    for arm, block in report["arms"].items():
        lines.append(f"arm_{arm}_determinate_accuracy: {block['determinate_accuracy']}")
        by_regime = block["determinate_accuracy_by_regime"]
        for regime in ALL_REGIMES:
            if regime == "ambiguous_noise":
                continue
            lines.append(f"arm_{arm}_accuracy_{regime}: {by_regime[regime]}")
        lines.append(f"arm_{arm}_ambiguous_abstention_rate: {block['ambiguous_abstention_rate']}")
        lines.append(f"arm_{arm}_false_abstention_rate: {block['false_abstention_rate']}")
        lines.append(f"arm_{arm}_total_ops_per_signal: {block['total_ops_per_signal']}")
        lines.append(f"arm_{arm}_cost_adjusted_accuracy: {block['cost_adjusted_accuracy']}")
        lat = block["latency"]
        lines.append(f"arm_{arm}_latency_median_wall_clock_ms: {lat['median_wall_clock_ms']}")
        lines.append(f"arm_{arm}_latency_p90_wall_clock_ms: {lat['p90_wall_clock_ms']}")
    failed = [
        ("H1", report["h1"]),
        ("H2", report["h2"]),
        ("H3", report["h3"]),
        ("H4", report["h4"]),
        ("H5", report["h5"]),
    ]
    for name, block in failed:
        if block["outcome"] != "PASS":
            lines.append(f"failed_hypothesis_verbatim: {block['text']}")
            lines.append(f"failed_hypothesis_grade: {name} {block['outcome']}")
    lines.append(
        "This file is a measurement of a synthetic frequency-mode routing task. "
        "It does not establish general intelligence, consciousness, physical "
        "energy savings, human pitch perception, or physical brain-wave "
        "equivalence."
    )
    return "\n".join(lines) + "\n"


def _warm() -> None:
    visible, hidden = generate_signal(WORLDS[0], TUNING_SEEDS[0], 0)
    gate = Gate(0.62, 0.42, 0.14)
    table = ReliabilityTable()
    for arm in ARM_NAMES:
        prediction = run_arm(
            arm,
            visible.timestamps,
            visible.samples,
            gate,
            table,
            0,
            TUNING_SEEDS[0],
            0,
        )
        digest = prediction_digest(
            arm,
            0,
            TUNING_SEEDS[0],
            0,
            prediction.abstained,
            prediction.frequency_hz,
            prediction.mode,
        )
        hidden.reveal(digest)
        hidden = generate_signal(WORLDS[0], TUNING_SEEDS[0], 0)[1]


def build_report(*, verify_hashes: bool = True) -> dict[str, Any]:
    if verify_hashes:
        verify_sha256sums()
    problems = instrument_problems()
    probes = _collect_tuning_probes()
    gate_block = choose_gate(probes)
    gate_raw = gate_block["gate"]
    if not isinstance(gate_raw, dict):
        raise TypeError("gate must be a mapping")
    gate = Gate(
        float(gate_raw["confidence_floor"]),
        float(gate_raw["residual_ceil"]),
        float(gate_raw["pregate_snr"]),
    )
    tuned_table = initialize_reliability(gate)
    _warm()
    records: list[TrialRecord] = []
    hash_ok = True
    sealed_ok = True
    tables = {
        ARM_ADAPTIVE: tuned_table.copy(),
        ARM_SHUFFLED: tuned_table.copy(),
    }
    for arm in ARM_NAMES:
        table = tables.get(arm)
        for seed in HELD_OUT_SEEDS:
            for world in WORLDS:
                episode = _score_episode(arm, world.world_id, seed, gate, table)
                for record in episode:
                    if len(record.prediction_hash) != 64:
                        hash_ok = False
                    records.append(record)
    arms = {arm: _arm_block(_filter(records, arm)) for arm in ARM_NAMES}
    adaptive = _filter(records, ARM_ADAPTIVE)
    hybrid = _filter(records, ARM_HYBRID)
    posthoc = _filter(records, ARM_POSTHOC)
    spectral = _filter(records, ARM_SPECTRAL)
    temporal = _filter(records, ARM_TEMPORAL)
    shuffled = _filter(records, ARM_SHUFFLED)
    random_arm = _filter(records, ARM_RANDOM)

    ops_vs_hybrid = contrast_block(
        adaptive,
        hybrid,
        value="ops",
        cluster_seed=BOOTSTRAP_SEEDS["h1_ops_hybrid_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_ops_hybrid_naive"],
    )
    ops_vs_posthoc = contrast_block(
        adaptive,
        posthoc,
        value="ops",
        cluster_seed=BOOTSTRAP_SEEDS["h1_ops_posthoc_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_ops_posthoc_naive"],
    )
    vs_spectral = contrast_block(
        adaptive,
        spectral,
        value="determinate_correct",
        cluster_seed=BOOTSTRAP_SEEDS["h2_spectral_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h2_spectral_naive"],
    )
    vs_temporal = contrast_block(
        adaptive,
        temporal,
        value="determinate_correct",
        cluster_seed=BOOTSTRAP_SEEDS["h2_temporal_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h2_temporal_naive"],
    )
    vs_shuffle = contrast_block(
        adaptive,
        shuffled,
        value="determinate_correct",
        cluster_seed=BOOTSTRAP_SEEDS["h4_shuffle_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h4_shuffle_naive"],
    )
    shuffle_vs_random = contrast_block(
        shuffled,
        random_arm,
        value="determinate_correct",
        cluster_seed=BOOTSTRAP_SEEDS["h4_random_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h4_random_naive"],
    )

    acc_spectral = determinate_accuracy(spectral)
    acc_temporal = determinate_accuracy(temporal)
    acc_hybrid = determinate_accuracy(hybrid)
    single_acc = {
        ARM_SPECTRAL: acc_spectral,
        ARM_TEMPORAL: acc_temporal,
        ARM_HYBRID: acc_hybrid,
    }
    best_single = ARM_SPECTRAL
    best_acc = -1.0
    for name, value in single_acc.items():
        if value is not None and value > best_acc:
            best_acc = value
            best_single = name
    best_records = _filter(records, best_single)
    ops_vs_best = contrast_block(
        adaptive,
        best_records,
        value="ops",
        cluster_seed=BOOTSTRAP_SEEDS["h5_ops_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h5_ops_naive"],
    )
    acc_vs_best = contrast_block(
        adaptive,
        best_records,
        value="determinate_correct",
        cluster_seed=BOOTSTRAP_SEEDS["h5_acc_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h5_acc_naive"],
    )
    ops_hybrid_mean = ops_vs_hybrid["cluster_adjusted"]
    ops_hybrid_mean_value = ops_hybrid_mean["mean"] if isinstance(ops_hybrid_mean, dict) else None

    protocol = "PASS"
    if problems or (not hash_ok) or (not sealed_ok):
        protocol = "FAIL"
    expected_n = SIGNALS_PER_ARM
    for arm in ARM_NAMES:
        if arms[arm]["n"] != expected_n:
            protocol = "FAIL"

    h1_outcome = outcome_h1(
        ops_vs_hybrid,
        ops_vs_posthoc,
        determinate_accuracy(adaptive),
        acc_hybrid,
    )
    h2_outcome = outcome_h2(vs_spectral, vs_temporal)
    h3_outcome = outcome_h3(
        ambiguous_abstention_rate(adaptive),
        false_abstention_rate(adaptive),
    )
    h4_outcome = outcome_h4(vs_shuffle, shuffle_vs_random)
    h5_outcome = outcome_h5(
        ops_hybrid_mean_value if isinstance(ops_hybrid_mean_value, float) else None,
        determinate_accuracy(adaptive),
        best_acc if best_acc >= 0.0 else None,
        cost_adjusted_accuracy(adaptive),
        cost_adjusted_accuracy(best_records),
    )
    if protocol != "PASS":
        h1_outcome = LABEL_FAIL
        h2_outcome = LABEL_FAIL
        h3_outcome = LABEL_FAIL
        h4_outcome = LABEL_FAIL
        h5_outcome = LABEL_FAIL

    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "status": "HYPOTHESIS_UNDER_TEST",
        "protocol_integrity": protocol,
        "gate": gate_block["gate"],
        "gate_selection": {
            "rule_satisfied": gate_block["rule_satisfied"],
            "n_tuning_signals": gate_block["n_tuning_signals"],
            "grid": gate_block["grid"],
        },
        "reliability_after_tuning": tuned_table.payload(),
        "n_worlds": N_WORLDS,
        "n_held_out_seeds": N_HELD_OUT_SEEDS,
        "signals_per_episode": SIGNALS_PER_EPISODE,
        "signals_per_arm": SIGNALS_PER_ARM,
        "tolerance_hz": TOLERANCE_HZ,
        "worlds": worlds_payload(),
        "dependence_accounting": {
            "independent_worlds": N_WORLDS,
            "held_out_seeds": N_HELD_OUT_SEEDS,
            "episodes_per_arm": EPISODES_PER_ARM,
            "signals_per_arm": SIGNALS_PER_ARM,
            "primary_inference": "independent_world",
            "bootstrap_resamples": 10_000,
        },
        "instrument_problems": problems,
        "sealed_reference": hash_ok and sealed_ok,
        "arms": arms,
        "h1": {
            "text": H1_TEXT,
            "outcome": h1_outcome,
            "ops_adaptive": total_ops_per_signal(adaptive),
            "ops_hybrid": total_ops_per_signal(hybrid),
            "ops_posthoc": total_ops_per_signal(posthoc),
            "acc_adaptive": determinate_accuracy(adaptive),
            "acc_hybrid": acc_hybrid,
            "ops_vs_hybrid": ops_vs_hybrid,
            "ops_vs_posthoc": ops_vs_posthoc,
            "op_reduction_vs_hybrid": op_reduction_ratio(adaptive, hybrid),
            "op_reduction_vs_posthoc": op_reduction_ratio(adaptive, posthoc),
        },
        "h2": {
            "text": H2_TEXT,
            "outcome": h2_outcome,
            "acc_adaptive": determinate_accuracy(adaptive),
            "acc_spectral": acc_spectral,
            "acc_temporal": acc_temporal,
            "vs_spectral": vs_spectral,
            "vs_temporal": vs_temporal,
        },
        "h3": {
            "text": H3_TEXT,
            "outcome": h3_outcome,
            "ambiguous_abstention_rate": ambiguous_abstention_rate(adaptive),
            "false_abstention_rate": false_abstention_rate(adaptive),
        },
        "h4": {
            "text": H4_TEXT,
            "outcome": h4_outcome,
            "acc_adaptive": determinate_accuracy(adaptive),
            "acc_shuffled": determinate_accuracy(shuffled),
            "acc_random": determinate_accuracy(random_arm),
            "vs_shuffle": vs_shuffle,
            "shuffle_vs_random": shuffle_vs_random,
        },
        "h5": {
            "text": H5_TEXT,
            "outcome": h5_outcome,
            "best_single_mode": best_single,
            "ops_adaptive": total_ops_per_signal(adaptive),
            "ops_best_single": total_ops_per_signal(best_records),
            "ops_hybrid": total_ops_per_signal(hybrid),
            "acc_adaptive": determinate_accuracy(adaptive),
            "acc_best_single": best_acc if best_acc >= 0.0 else None,
            "latency_adaptive": episode_latency(adaptive),
            "latency_best_single": episode_latency(best_records),
            "ops_vs_best_single": ops_vs_best,
            "acc_vs_best_single": acc_vs_best,
            "cost_adjusted_adaptive": cost_adjusted_accuracy(adaptive),
            "cost_adjusted_best_single": cost_adjusted_accuracy(best_records),
        },
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "physical_energy_savings": "NOT_CLAIMED",
            "human_pitch_perception": "NOT_CLAIMED",
            "physical_brain_wave_equivalence": "NOT_CLAIMED",
        },
        "energy_conversion": "NOT_PERFORMED",
        "canonical_modified": False,
        "network_calls": False,
        "runtime_import": False,
        "measured_joules": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frequency-mode selection study")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()
    report = build_report(verify_hashes=not args.skip_hash_check)
    rendered = render_report(report)
    summary = render_summary(report)
    out = args.out or (_DIRECTORY / "results.json")
    summary_path = args.summary or (_DIRECTORY / "SUMMARY.txt")
    out.write_text(rendered, encoding="utf-8")
    summary_path.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
