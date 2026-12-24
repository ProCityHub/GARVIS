"""Cheap O(N) pre-scoring router and the seven preregistered arms.

The extractor runs before any FFT, STFT, or Lomb-Scargle. Every arithmetic
operation of the extractor is billed to the router. The router does not
read the sealed reference or the true regime label.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import NamedTuple

from research.frequency_mode_selection.modes import (
    MODE_HYBRID,
    MODE_NAMES,
    MODE_SPECTRAL,
    MODE_TEMPORAL,
    NOMINAL_COST,
    ModeEstimate,
    OpCounter,
    apply_gate,
    run_mode,
)
from research.frequency_mode_selection.signals import (
    N_SAMPLES,
    RANDOM_ARM_SEED,
    SHUFFLE_FEEDBACK_SEED,
)

ARM_ADAPTIVE = "adaptive_prescoring"
ARM_SPECTRAL = "fixed_spectral"
ARM_TEMPORAL = "fixed_temporal"
ARM_HYBRID = "fixed_hybrid"
ARM_POSTHOC = "posthoc_all_three"
ARM_RANDOM = "uniform_random"
ARM_SHUFFLED = "shuffled_feedback_null"
ARM_NAMES: tuple[str, ...] = (
    ARM_ADAPTIVE,
    ARM_SPECTRAL,
    ARM_TEMPORAL,
    ARM_HYBRID,
    ARM_POSTHOC,
    ARM_RANDOM,
    ARM_SHUFFLED,
)

BUCKET_LOW_SNR = "low_snr"
BUCKET_IRREGULAR = "irregular"
BUCKET_NONSTATIONARY = "nonstationary"
BUCKET_STATIONARY = "stationary"
BUCKETS: tuple[str, ...] = (
    BUCKET_LOW_SNR,
    BUCKET_IRREGULAR,
    BUCKET_NONSTATIONARY,
    BUCKET_STATIONARY,
)

# Feature cuts frozen in the preregistration. They are not moved after
# held-out scoring.
DT_CV_IRREGULAR = 0.10
ENVELOPE_NONSTATIONARY = 0.18
ZCR_NONSTATIONARY = 0.045
COST_LAMBDA = 0.20

SNR_FLOOR_GRID: tuple[float, ...] = (0.55, 0.62, 0.70, 0.78)
RESIDUAL_CEIL_GRID: tuple[float, ...] = (0.50, 0.42, 0.34, 0.28)
PREGATE_SNR_GRID: tuple[float, ...] = (0.10, 0.14, 0.18, 0.22)


class Features(NamedTuple):
    """O(N) time-domain pre-score. Computed before any spectral transform."""

    dt_cv: float
    envelope_half_ratio: float
    zcr_half_delta: float
    energy_crest: float
    snr_proxy: float
    ops: int


class Prediction(NamedTuple):
    """Arm output before the reference is opened."""

    abstained: bool
    frequency_hz: float | None
    mode: str
    bucket: str
    ops: int
    router_ops: int
    snr: float
    residual: float


class Gate(NamedTuple):
    """Shared abstention constants, chosen on tuning seeds only."""

    confidence_floor: float
    residual_ceil: float
    pregate_snr: float


class ReliabilityTable:
    """Laplace-smoothed per-bucket verified reliability P = (s + 1) / (n + 2)."""

    def __init__(self) -> None:
        self.success: dict[tuple[str, str], int] = {}
        self.trials: dict[tuple[str, str], int] = {}
        for bucket in BUCKETS:
            for mode in MODE_NAMES:
                self.success[(bucket, mode)] = 0
                self.trials[(bucket, mode)] = 0

    def probability(self, bucket: str, mode: str) -> float:
        key = (bucket, mode)
        return (self.success[key] + 1.0) / (self.trials[key] + 2.0)

    def update(self, bucket: str, mode: str, success: bool) -> None:
        key = (bucket, mode)
        self.trials[key] += 1
        if success:
            self.success[key] += 1

    def copy(self) -> ReliabilityTable:
        clone = ReliabilityTable()
        clone.success = dict(self.success)
        clone.trials = dict(self.trials)
        return clone

    def payload(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for bucket in BUCKETS:
            out[bucket] = {mode: self.probability(bucket, mode) for mode in MODE_NAMES}
        return out


def extract_features(
    timestamps: Sequence[float],
    samples: Sequence[float],
    counter: OpCounter,
) -> Features:
    """Cheap O(N) features. Every arithmetic op is billed."""

    start = counter.total
    n = len(samples)
    if n != N_SAMPLES or len(timestamps) != N_SAMPLES:
        raise ValueError("expected 256 samples")

    dts: list[float] = []
    dt_sum = 0.0
    for index in range(1, n):
        dt = timestamps[index] - timestamps[index - 1]
        dts.append(dt)
        dt_sum += dt
        counter.add_arith(2)
    counter.add_arith()
    dt_mean = dt_sum / max(len(dts), 1)
    dt_var = 0.0
    for dt in dts:
        delta = dt - dt_mean
        dt_var += delta * delta
        counter.add_arith(3)
    counter.add_arith(2)
    dt_std = math.sqrt(dt_var / max(len(dts), 1)) if dts else 0.0
    dt_cv = dt_std / dt_mean if dt_mean > 0.0 else 0.0
    counter.add_arith(2)

    half = n // 2
    rms_a = 0.0
    rms_b = 0.0
    for index in range(half):
        rms_a += samples[index] * samples[index]
        rms_b += samples[index + half] * samples[index + half]
        counter.add_arith(4)
    counter.add_arith(4)
    rms_a = math.sqrt(rms_a / half)
    rms_b = math.sqrt(rms_b / half)
    denom = rms_a + rms_b
    envelope = abs(rms_a - rms_b) / denom if denom > 0.0 else 0.0
    counter.add_arith(4)

    def _zcr(chunk: Sequence[float]) -> float:
        crosses = 0
        for index in range(1, len(chunk)):
            counter.add_arith(2)
            if chunk[index - 1] == 0.0:
                continue
            if (chunk[index - 1] > 0.0) != (chunk[index] > 0.0):
                crosses += 1
                counter.add_arith()
        counter.add_arith()
        return crosses / max(len(chunk) - 1, 1)

    zcr_a = _zcr(samples[:half])
    zcr_b = _zcr(samples[half:])
    zcr_delta = abs(zcr_a - zcr_b)
    counter.add_arith(2)

    peak = 0.0
    energy = 0.0
    mean = 0.0
    for value in samples:
        mag = abs(value)
        counter.add_arith()
        if mag > peak:
            peak = mag
        energy += value * value
        mean += value
        counter.add_arith(3)
    counter.add_arith()
    mean /= n
    rms = math.sqrt(energy / n)
    crest = peak / rms if rms > 0.0 else 0.0
    counter.add_arith(3)
    centered_energy = 0.0
    lag1 = 0.0
    prev = samples[0] - mean
    centered_energy += prev * prev
    counter.add_arith(3)
    for index in range(1, n):
        current = samples[index] - mean
        centered_energy += current * current
        lag1 += current * prev
        prev = current
        counter.add_arith(5)
    snr_proxy = lag1 / centered_energy if centered_energy > 0.0 else 0.0
    counter.add_arith(2)
    return Features(
        dt_cv=dt_cv,
        envelope_half_ratio=envelope,
        zcr_half_delta=zcr_delta,
        energy_crest=crest,
        snr_proxy=snr_proxy,
        ops=counter.total - start,
    )


def assign_bucket(features: Features, pregate_snr: float, counter: OpCounter) -> str:
    counter.add_arith(4)
    if features.snr_proxy < pregate_snr:
        return BUCKET_LOW_SNR
    if features.dt_cv > DT_CV_IRREGULAR:
        return BUCKET_IRREGULAR
    if (
        features.envelope_half_ratio > ENVELOPE_NONSTATIONARY
        or features.zcr_half_delta > ZCR_NONSTATIONARY
    ):
        return BUCKET_NONSTATIONARY
    return BUCKET_STATIONARY


def _preferred_mode_for_bucket(bucket: str) -> str:
    if bucket == BUCKET_IRREGULAR:
        return MODE_HYBRID
    if bucket == BUCKET_NONSTATIONARY:
        return MODE_TEMPORAL
    return MODE_SPECTRAL


def select_mode(
    table: ReliabilityTable,
    bucket: str,
    counter: OpCounter,
) -> str:
    """Cost-aware selection from Laplace reliability. Ties keep the cheaper mode."""

    best_mode = MODE_SPECTRAL
    best_score = -1e300
    max_cost = NOMINAL_COST[MODE_HYBRID]
    for mode in MODE_NAMES:
        reliability = table.probability(bucket, mode)
        cost = NOMINAL_COST[mode] / max_cost
        score = reliability - COST_LAMBDA * cost
        counter.add_arith(4)
        if score > best_score + 1e-15:
            best_score = score
            best_mode = mode
        elif abs(score - best_score) <= 1e-15:
            if NOMINAL_COST[mode] < NOMINAL_COST[best_mode]:
                best_mode = mode
            counter.add_arith()
    # Cold-start prior: with no verified trials, follow the feature bucket.
    cold = all(table.trials[(bucket, mode)] == 0 for mode in MODE_NAMES)
    counter.add_arith(3)
    if cold:
        return _preferred_mode_for_bucket(bucket)
    return best_mode


def _gated_prediction(
    mode: str,
    bucket: str,
    estimate: ModeEstimate,
    gate: Gate,
    counter: OpCounter,
    router_ops: int,
) -> Prediction:
    abstained, frequency = apply_gate(estimate, gate.confidence_floor, gate.residual_ceil, counter)
    return Prediction(
        abstained=abstained,
        frequency_hz=frequency,
        mode=mode,
        bucket=bucket,
        ops=counter.total,
        router_ops=router_ops,
        snr=estimate.snr,
        residual=estimate.residual,
    )


def run_fixed_mode(
    mode: str,
    timestamps: Sequence[float],
    samples: Sequence[float],
    gate: Gate,
) -> Prediction:
    """Always run the named mode, then apply the shared residual/SNR gate."""

    counter = OpCounter()
    estimate = run_mode(mode, timestamps, samples, counter)
    return _gated_prediction(mode, "fixed", estimate, gate, counter, 0)


def run_posthoc(
    timestamps: Sequence[float],
    samples: Sequence[float],
    gate: Gate,
) -> Prediction:
    """Run all three modes before selecting. Chapter 28 negative-efficiency control."""

    counter = OpCounter()
    estimates: list[tuple[str, ModeEstimate]] = []
    for mode in MODE_NAMES:
        estimates.append((mode, run_mode(mode, timestamps, samples, counter)))
    chosen_mode = "none"
    chosen: ModeEstimate | None = None
    for mode, estimate in estimates:
        abstained, _frequency = apply_gate(
            estimate, gate.confidence_floor, gate.residual_ceil, counter
        )
        if abstained:
            continue
        if chosen is None or estimate.snr > chosen.snr:
            chosen = estimate
            chosen_mode = mode
            counter.add_arith()
        elif estimate.snr == chosen.snr and NOMINAL_COST[mode] < NOMINAL_COST[chosen_mode]:
            chosen = estimate
            chosen_mode = mode
            counter.add_arith()
    if chosen is None:
        return Prediction(True, None, "none", "posthoc", counter.total, 0, 0.0, 1.0)
    return Prediction(
        False,
        chosen.frequency_hz,
        chosen_mode,
        "posthoc",
        counter.total,
        0,
        chosen.snr,
        chosen.residual,
    )


def run_random(
    timestamps: Sequence[float],
    samples: Sequence[float],
    gate: Gate,
    world_id: int,
    seed: int,
    index: int,
) -> Prediction:
    rng = random.Random(RANDOM_ARM_SEED + world_id * 1_009 + seed * 17 + index)
    mode = MODE_NAMES[rng.randrange(len(MODE_NAMES))]
    return run_fixed_mode(mode, timestamps, samples, gate)


def run_adaptive(
    timestamps: Sequence[float],
    samples: Sequence[float],
    gate: Gate,
    table: ReliabilityTable,
) -> Prediction:
    counter = OpCounter()
    features = extract_features(timestamps, samples, counter)
    bucket = assign_bucket(features, gate.pregate_snr, counter)
    router_ops = counter.total
    if bucket == BUCKET_LOW_SNR:
        return Prediction(True, None, "none", bucket, counter.total, router_ops, 0.0, 1.0)
    mode = select_mode(table, bucket, counter)
    router_ops = counter.total
    estimate = run_mode(mode, timestamps, samples, counter)
    return _gated_prediction(mode, bucket, estimate, gate, counter, router_ops)


def verified_success(
    abstained: bool,
    frequency_hz: float | None,
    determinate: bool,
    reference_hz: float | None,
    tolerance_hz: float,
) -> bool:
    if determinate:
        if abstained or frequency_hz is None or reference_hz is None:
            return False
        return abs(frequency_hz - reference_hz) <= tolerance_hz
    return abstained


def feedback_mode(
    arm: str,
    selected_mode: str,
    world_id: int,
    seed: int,
    index: int,
) -> str:
    if selected_mode not in MODE_NAMES:
        return selected_mode
    if arm != ARM_SHUFFLED:
        return selected_mode
    rng = random.Random(SHUFFLE_FEEDBACK_SEED + world_id * 1_009 + seed * 19 + index)
    return MODE_NAMES[rng.randrange(len(MODE_NAMES))]


def run_arm(
    arm: str,
    timestamps: Sequence[float],
    samples: Sequence[float],
    gate: Gate,
    table: ReliabilityTable | None,
    world_id: int,
    seed: int,
    index: int,
) -> Prediction:
    if arm == ARM_ADAPTIVE or arm == ARM_SHUFFLED:
        if table is None:
            raise ValueError("adaptive arms require a reliability table")
        return run_adaptive(timestamps, samples, gate, table)
    if arm == ARM_SPECTRAL:
        return run_fixed_mode(MODE_SPECTRAL, timestamps, samples, gate)
    if arm == ARM_TEMPORAL:
        return run_fixed_mode(MODE_TEMPORAL, timestamps, samples, gate)
    if arm == ARM_HYBRID:
        return run_fixed_mode(MODE_HYBRID, timestamps, samples, gate)
    if arm == ARM_POSTHOC:
        return run_posthoc(timestamps, samples, gate)
    if arm == ARM_RANDOM:
        return run_random(timestamps, samples, gate, world_id, seed, index)
    raise ValueError(arm)
