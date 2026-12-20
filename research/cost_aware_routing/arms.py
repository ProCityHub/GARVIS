"""Chapter 33 routing arms. Samples in, prediction out. No reference labels.

The Fourier transform, 37-candidate grid, harmonic scorer, and adaptive
recognizer are imported from research.escalation_ablation without editing
that package. This module adds the cost-aware cheap gate, the shared
Chapter 33 abstention overlay, and the naive precompute-all control.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from research.escalation_ablation.arms import (
    A3,
    fourier_power,
    recognize,
    score_candidates,
    score_stats,
    subharmonic_candidates,
)
from research.escalation_ablation.signals import (
    F0_MAX_HZ,
    F0_MIN_HZ,
    GRID_HZ,
    HARMONIC_WEIGHTS,
    NYQUIST_BIN,
    PEAK_POWER_FRACTION,
    Threshold,
)

ARM_FIXED_INMEM = "fixed_harmonic_inmem"
ARM_FIXED_PERSISTED = "fixed_harmonic_persisted"
ARM_ADAPTIVE_REPLAY = "adaptive_full_replay"
ARM_COST_AWARE = "cost_aware_incremental"
ARM_NAIVE = "naive_precompute_all"

ARM_NAMES: tuple[str, ...] = (
    ARM_FIXED_INMEM,
    ARM_FIXED_PERSISTED,
    ARM_ADAPTIVE_REPLAY,
    ARM_COST_AWARE,
    ARM_NAIVE,
)

PERSISTENCE_MODE: dict[str, str] = {
    ARM_FIXED_INMEM: "in_memory",
    ARM_FIXED_PERSISTED: "incremental",
    ARM_ADAPTIVE_REPLAY: "full_replay",
    ARM_COST_AWARE: "incremental",
    ARM_NAIVE: "incremental",
}

# Frozen on tuning seeds 33032001..33032010. Not revised after held-out scoring.
COMMIT_THRESHOLD = Threshold(0.05, 1.25)
CHEAP_CREST_MIN = 23000.0
CHEAP_MAX_PEAKS = 2
ABSTAIN_CREST_MIN = 80.0
ABSTAIN_MIN_PEAKS = 3
MISSING_RATIO_MAX = 1.0
OCTAVE_HALF_RATIO_MAX = 0.25
OCTAVE_THIRD_RATIO_MIN = 0.05


class ArmPrediction(NamedTuple):
    """Arm output before the HiddenReference seal is opened."""

    abstained: bool
    frequency_hz: float | None
    tentative_hz: float | None
    candidate_evals: int
    fft_passes: int
    escalated: bool
    cheap_path: bool
    routing_ns: int
    compute_ns: int
    margin: float
    snr: float
    peak_count: int
    crest_ratio: float


def _median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("median of an empty sample is undefined")
    ordered = sorted(values)
    return float(ordered[(len(ordered) - 1) // 2])


def peak_facts(power: Sequence[float]) -> tuple[list[int], float, float]:
    """Strict interior peaks, maximum power, and lower-median power."""

    interior = list(power[1:NYQUIST_BIN])
    max_power = max(interior)
    median_power = _median(interior)
    peaks: list[int] = []
    floor = PEAK_POWER_FRACTION * max_power
    for bin_index in range(1, NYQUIST_BIN):
        if power[bin_index] < power[bin_index - 1] or power[bin_index] <= power[bin_index + 1]:
            continue
        if power[bin_index] >= floor:
            peaks.append(bin_index)
    return peaks, max_power, median_power


def crest_ratio(max_power: float, median_power: float) -> float:
    if median_power <= 0.0:
        return 0.0
    return max_power / median_power


def missing_fundamental(power: Sequence[float], tentative_hz: float | None) -> bool:
    """True when the tentative looks like a missing-fundamental spectrum."""

    if tentative_hz is None:
        return False
    frequency = int(round(tentative_hz))
    if frequency < 0 or frequency >= len(power):
        return False
    fundamental = power[frequency]
    second_bin = 2 * frequency
    second = power[second_bin] if second_bin <= NYQUIST_BIN else 0.0
    if second > 0.0 and fundamental / second < MISSING_RATIO_MAX:
        return True
    if frequency % 2 == 0:
        half = frequency // 2
        if F0_MIN_HZ <= half <= F0_MAX_HZ:
            half_power = power[half]
            third_bin = frequency + half
            third = power[third_bin] if third_bin <= NYQUIST_BIN else 0.0
            if fundamental > 0.0:
                half_ratio = half_power / fundamental
                third_ratio = third / fundamental
                if half_ratio < OCTAVE_HALF_RATIO_MAX and third_ratio > OCTAVE_THIRD_RATIO_MIN:
                    return True
    return False


def should_abstain(
    power: Sequence[float],
    peaks: Sequence[int],
    crest: float,
    tentative_hz: float | None,
    margin: float,
    snr: float,
) -> bool:
    """Shared Chapter 33 commit overlay. Ambiguous spectra abstain."""

    if tentative_hz is None:
        return True
    if missing_fundamental(power, tentative_hz):
        return True
    if len(peaks) >= ABSTAIN_MIN_PEAKS:
        return True
    if crest < ABSTAIN_CREST_MIN:
        return True
    if margin < COMMIT_THRESHOLD.margin:
        return True
    if snr < COMMIT_THRESHOLD.snr_min:
        return True
    return False


def _strongest_peak(power: Sequence[float], peaks: Sequence[int]) -> int | None:
    if not peaks:
        return None
    return max(peaks, key=lambda bin_index: (power[bin_index], -bin_index))


def is_cheap_clear(
    power: Sequence[float],
    peaks: Sequence[int],
    crest: float,
) -> bool:
    """Pre-harmonic gate. True only for a single clear grid peak."""

    if len(peaks) == 0 or len(peaks) > CHEAP_MAX_PEAKS:
        return False
    if crest < CHEAP_CREST_MIN:
        return False
    peak = _strongest_peak(power, peaks)
    if peak is None or not (F0_MIN_HZ <= peak <= F0_MAX_HZ):
        return False
    if missing_fundamental(power, float(peak)):
        return False
    return True


def _finish(
    *,
    power: Sequence[float],
    peaks: Sequence[int],
    crest: float,
    tentative_hz: float | None,
    margin: float,
    snr: float,
    candidate_evals: int,
    fft_passes: int,
    escalated: bool,
    cheap_path: bool,
    routing_ns: int,
    compute_ns: int,
) -> ArmPrediction:
    abstained = should_abstain(power, peaks, crest, tentative_hz, margin, snr)
    frequency = None if abstained else tentative_hz
    return ArmPrediction(
        abstained=abstained,
        frequency_hz=frequency,
        tentative_hz=tentative_hz,
        candidate_evals=candidate_evals,
        fft_passes=fft_passes,
        escalated=escalated,
        cheap_path=cheap_path,
        routing_ns=routing_ns,
        compute_ns=compute_ns,
        margin=margin,
        snr=snr,
        peak_count=len(peaks),
        crest_ratio=crest,
    )


def run_fixed_harmonic(
    samples: Sequence[float], routing_ns: int, compute_started: int
) -> ArmPrediction:
    """Fixed 37-candidate harmonic recognizer. Routing cost is zero."""

    from time import perf_counter_ns

    power = fourier_power(samples, hann=False)
    peaks, max_power, median_power = peak_facts(power)
    crest = crest_ratio(max_power, median_power)
    scores, evaluations = score_candidates(power, GRID_HZ, HARMONIC_WEIGHTS)
    tentative, margin, snr, _gap = score_stats(scores)
    compute_ns = perf_counter_ns() - compute_started
    return _finish(
        power=power,
        peaks=peaks,
        crest=crest,
        tentative_hz=tentative,
        margin=margin,
        snr=snr,
        candidate_evals=evaluations,
        fft_passes=1,
        escalated=False,
        cheap_path=False,
        routing_ns=routing_ns,
        compute_ns=compute_ns,
    )


def run_adaptive(samples: Sequence[float], routing_ns: int, compute_started: int) -> ArmPrediction:
    """Adaptive escalation from the Chapter 31 A3 policy."""

    from time import perf_counter_ns

    raw = recognize(samples, A3, COMMIT_THRESHOLD)
    power = fourier_power(samples, hann=False)
    peaks, max_power, median_power = peak_facts(power)
    crest = crest_ratio(max_power, median_power)
    compute_ns = perf_counter_ns() - compute_started
    prediction = _finish(
        power=power,
        peaks=peaks,
        crest=crest,
        tentative_hz=raw.tentative_hz,
        margin=raw.margin,
        snr=raw.snr,
        candidate_evals=raw.evaluations,
        fft_passes=raw.fourier_passes + 1,
        escalated=raw.escalated,
        cheap_path=False,
        routing_ns=routing_ns,
        compute_ns=compute_ns,
    )
    if raw.abstained or raw.frequency_hz is None:
        return prediction
    spectral_abstain = (
        missing_fundamental(power, raw.frequency_hz)
        or len(peaks) >= ABSTAIN_MIN_PEAKS
        or crest < ABSTAIN_CREST_MIN
    )
    if spectral_abstain:
        return prediction._replace(
            abstained=True,
            frequency_hz=None,
            tentative_hz=raw.frequency_hz,
        )
    return prediction._replace(
        abstained=False,
        frequency_hz=raw.frequency_hz,
        tentative_hz=raw.frequency_hz,
    )


def run_cost_aware(
    samples: Sequence[float],
    routing_started: int,
) -> ArmPrediction:
    """Cheap feature gate before harmonic scoring, then the shared commit rule."""

    from time import perf_counter_ns

    power = fourier_power(samples, hann=False)
    peaks, max_power, median_power = peak_facts(power)
    crest = crest_ratio(max_power, median_power)
    cheap = is_cheap_clear(power, peaks, crest)
    routing_ns = perf_counter_ns() - routing_started
    compute_started = perf_counter_ns()
    tentative: float | None
    margin: float
    snr: float
    evaluations: int
    escalated: bool
    if cheap:
        peak = _strongest_peak(power, peaks)
        assert peak is not None
        tentative = float(peak)
        margin = 1.0
        snr = crest
        evaluations = 1
        escalated = False
    else:
        scores, evaluations = score_candidates(power, GRID_HZ, HARMONIC_WEIGHTS)
        tentative, margin, snr, _gap = score_stats(scores)
        escalated = True
    compute_ns = perf_counter_ns() - compute_started
    return _finish(
        power=power,
        peaks=peaks,
        crest=crest,
        tentative_hz=tentative,
        margin=margin,
        snr=snr,
        candidate_evals=evaluations,
        fft_passes=1,
        escalated=escalated,
        cheap_path=cheap,
        routing_ns=routing_ns,
        compute_ns=compute_ns,
    )


def run_naive_precompute(
    samples: Sequence[float],
    routing_ns: int,
    compute_started: int,
) -> ArmPrediction:
    """Evaluate every candidate strategy, then keep the fixed harmonic map."""

    from time import perf_counter_ns

    rectangular = fourier_power(samples, hann=False)
    hann_power = fourier_power(samples, hann=True)
    peaks, max_power, median_power = peak_facts(rectangular)
    crest = crest_ratio(max_power, median_power)
    rect_scores, rect_evals = score_candidates(rectangular, GRID_HZ, HARMONIC_WEIGHTS)
    hann_scores, hann_evals = score_candidates(hann_power, GRID_HZ, HARMONIC_WEIGHTS)
    alt_scores, alt_evals = score_candidates(rectangular, GRID_HZ, (0.0, 1.0))
    cheap_candidates = subharmonic_candidates(peaks)
    if not cheap_candidates:
        cheap_candidates = list(GRID_HZ)
    _cheap_scores, cheap_evals = score_candidates(rectangular, cheap_candidates, HARMONIC_WEIGHTS)
    tentative, margin, snr, _gap = score_stats(rect_scores)
    evaluations = rect_evals + hann_evals + alt_evals + cheap_evals
    compute_ns = perf_counter_ns() - compute_started
    # Touch the unused maps so the control cannot drop them as dead work.
    _ = (hann_scores, alt_scores)
    return _finish(
        power=rectangular,
        peaks=peaks,
        crest=crest,
        tentative_hz=tentative,
        margin=margin,
        snr=snr,
        candidate_evals=evaluations,
        fft_passes=2,
        escalated=True,
        cheap_path=False,
        routing_ns=routing_ns,
        compute_ns=compute_ns,
    )


def run_arm(arm: str, samples: Sequence[float], routing_started: int) -> ArmPrediction:
    """Dispatch one arm. ``routing_started`` is a perf_counter_ns stamp."""

    from time import perf_counter_ns

    if arm == ARM_COST_AWARE:
        return run_cost_aware(samples, routing_started)
    compute_started = perf_counter_ns()
    routing_ns = compute_started - routing_started
    if arm in {ARM_FIXED_INMEM, ARM_FIXED_PERSISTED}:
        return run_fixed_harmonic(samples, routing_ns, compute_started)
    if arm == ARM_ADAPTIVE_REPLAY:
        return run_adaptive(samples, routing_ns, compute_started)
    if arm == ARM_NAIVE:
        return run_naive_precompute(samples, routing_ns, compute_started)
    raise ValueError(f"unknown arm: {arm}")
