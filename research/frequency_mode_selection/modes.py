"""Three Chapter 49 processing modes with explicit operation accounting.

Every multiply, add, compare, square root, trigonometric call, and
candidate evaluation is billed. Counts are software costs. They are not
converted into joules. The modes do not read the sealed reference.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from research.frequency_mode_selection.signals import (
    DURATION_S,
    FREQ_GRID,
    FREQ_MAX_HZ,
    FREQ_MIN_HZ,
    FREQ_STEP_HZ,
    N_SAMPLES,
    NOMINAL_DT,
    SAMPLE_RATE_HZ,
)

MODE_SPECTRAL = "spectral_harmonic"
MODE_TEMPORAL = "temporal_windowed"
MODE_HYBRID = "hybrid_irregular"
MODE_NAMES: tuple[str, ...] = (MODE_SPECTRAL, MODE_TEMPORAL, MODE_HYBRID)

# Nominal relative costs used only for preregistered tie-breaking.
NOMINAL_COST: dict[str, float] = {
    MODE_SPECTRAL: 1.0,
    MODE_TEMPORAL: 2.5,
    MODE_HYBRID: 12.0,
}

_TWO_PI = 6.283185307179586
_WINDOW = 64
_HOP = 32
_LAG_MIN = 3
_LAG_MAX = 28


class OpCounter:
    """Explicit arithmetic, trigonometric, and candidate-evaluation tally."""

    def __init__(self) -> None:
        self.arith = 0
        self.trig = 0
        self.candidates = 0

    def add_arith(self, count: int = 1) -> None:
        self.arith += count

    def add_trig(self, count: int = 1) -> None:
        self.trig += count

    def add_candidate(self, count: int = 1) -> None:
        self.candidates += count

    @property
    def total(self) -> int:
        return self.arith + self.trig + self.candidates

    def snapshot(self) -> dict[str, int]:
        return {
            "arith": self.arith,
            "trig": self.trig,
            "candidates": self.candidates,
            "total": self.total,
        }


class ModeEstimate(NamedTuple):
    """One mode's frequency estimate and evidence, before the shared gate."""

    frequency_hz: float | None
    snr: float
    residual: float
    confidence: float
    ops: int


def _clip01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def spectral_confidence(snr: float) -> float:
    """Map an unbounded peak-to-median SNR onto a shared [0, 1] scale."""

    if snr <= 0.0:
        return 0.0
    return snr / (snr + 3.0)


def _mean(values: Sequence[float], counter: OpCounter) -> float:
    total = 0.0
    for value in values:
        total += value
        counter.add_arith()
    counter.add_arith()
    return total / max(len(values), 1)


def _bit_reverse_indices(n: int) -> list[int]:
    bits = n.bit_length() - 1
    reversed_indices: list[int] = []
    for index in range(n):
        value = index
        reversed_value = 0
        for _ in range(bits):
            reversed_value = (reversed_value << 1) | (value & 1)
            value >>= 1
        reversed_indices.append(reversed_value)
    return reversed_indices


_BITREV = _bit_reverse_indices(N_SAMPLES)


def radix2_fft_power(samples: Sequence[float], counter: OpCounter) -> list[float]:
    """Radix-2 FFT power at bins 0 .. N/2. Twiddle construction is billed."""

    if len(samples) != N_SAMPLES:
        raise ValueError("FFT length must be 256")
    real = [0.0] * N_SAMPLES
    imag = [0.0] * N_SAMPLES
    for index, sample in enumerate(samples):
        real[_BITREV[index]] = sample
        counter.add_arith()
    length = 2
    while length <= N_SAMPLES:
        half = length >> 1
        angle = -_TWO_PI / length
        counter.add_arith()
        wlen_re = math.cos(angle)
        wlen_im = math.sin(angle)
        counter.add_trig(2)
        for start in range(0, N_SAMPLES, length):
            w_re = 1.0
            w_im = 0.0
            for offset in range(half):
                even = start + offset
                odd = even + half
                v_re = real[odd] * w_re - imag[odd] * w_im
                v_im = real[odd] * w_im + imag[odd] * w_re
                u_re = real[even]
                u_im = imag[even]
                real[even] = u_re + v_re
                imag[even] = u_im + v_im
                real[odd] = u_re - v_re
                imag[odd] = u_im - v_im
                next_re = w_re * wlen_re - w_im * wlen_im
                w_im = w_re * wlen_im + w_im * wlen_re
                w_re = next_re
                counter.add_arith(16)
        length <<= 1
    nyquist = N_SAMPLES // 2
    power: list[float] = []
    for bin_index in range(nyquist + 1):
        power.append(real[bin_index] * real[bin_index] + imag[bin_index] * imag[bin_index])
        counter.add_arith(3)
    return power


def _bin_of(freq_hz: float, counter: OpCounter) -> int:
    counter.add_arith(2)
    raw = freq_hz * N_SAMPLES / SAMPLE_RATE_HZ
    nearest = int(raw + 0.5)
    nyquist = N_SAMPLES // 2
    if nearest < 1:
        return 1
    if nearest > nyquist:
        return nyquist
    return nearest


def _median(values: list[float], counter: OpCounter) -> float:
    ordered = sorted(values)
    counter.add_arith(len(values))
    count = len(ordered)
    if count == 0:
        return 0.0
    mid = count // 2
    if count % 2 == 1:
        return ordered[mid]
    counter.add_arith(2)
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _parabolic(left: float, center: float, right: float, counter: OpCounter) -> float:
    denom = left - 2.0 * center + right
    counter.add_arith(4)
    if denom == 0.0:
        return 0.0
    counter.add_arith(3)
    delta = 0.5 * (left - right) / denom
    if delta > 0.5:
        return 0.5
    if delta < -0.5:
        return -0.5
    return delta


def spectral_harmonic(
    timestamps: Sequence[float],
    samples: Sequence[float],
    counter: OpCounter,
) -> ModeEstimate:
    """Radix-2 FFT plus harmonic-comb scoring on a uniform grid."""

    start_ops = counter.total
    # Spectral mode assumes the nominal uniform grid and does not repair jitter.
    del timestamps
    uniform = list(samples)
    counter.add_arith(len(uniform))
    mean = _mean(uniform, counter)
    centered = []
    for value in uniform:
        centered.append(value - mean)
        counter.add_arith()
    power = radix2_fft_power(centered, counter)
    scores: list[float] = []
    for freq in FREQ_GRID:
        b1 = _bin_of(freq, counter)
        b2 = _bin_of(2.0 * freq, counter)
        b3 = _bin_of(3.0 * freq, counter)
        score = power[b1] + 0.50 * power[b2] + 0.25 * power[b3]
        counter.add_arith(5)
        scores.append(score)
        counter.add_candidate()
    best_index = 0
    best_score = scores[0]
    for index, score in enumerate(scores):
        counter.add_arith()
        if score > best_score:
            best_score = score
            best_index = index
    freq = FREQ_GRID[best_index]
    if 0 < best_index < len(scores) - 1:
        delta = _parabolic(
            scores[best_index - 1], scores[best_index], scores[best_index + 1], counter
        )
        freq = freq + delta * FREQ_STEP_HZ
        counter.add_arith(2)
    median_score = _median(list(scores), counter)
    counter.add_arith()
    snr = best_score / median_score if median_score > 0.0 else 0.0
    confidence = spectral_confidence(snr)
    residual = 1.0 - confidence
    counter.add_arith(3)
    return ModeEstimate(freq, snr, residual, confidence, counter.total - start_ops)


def _window_autocorr_freq(
    window: Sequence[float],
    dt: float,
    counter: OpCounter,
) -> tuple[float | None, float]:
    n = len(window)
    mean = _mean(window, counter)
    centered = []
    energy = 0.0
    for value in window:
        centered_value = value - mean
        centered.append(centered_value)
        energy += centered_value * centered_value
        counter.add_arith(3)
    if energy <= 1e-18:
        return None, 0.0
    best_lag = _LAG_MIN
    best_corr = -1e300
    corrs: list[float] = []
    for lag in range(_LAG_MIN, min(_LAG_MAX, n - 1) + 1):
        acc = 0.0
        for index in range(n - lag):
            acc += centered[index] * centered[index + lag]
            counter.add_arith(2)
        corrs.append(acc)
        counter.add_arith()
        if acc > best_corr:
            best_corr = acc
            best_lag = lag
    if best_corr <= 0.0 or best_lag <= 0:
        return None, 0.0
    lag_hat = float(best_lag)
    local = best_lag - _LAG_MIN
    if 0 < local < len(corrs) - 1:
        delta = _parabolic(corrs[local - 1], corrs[local], corrs[local + 1], counter)
        lag_hat = lag_hat + delta
        counter.add_arith()
    counter.add_arith(3)
    freq = 1.0 / (lag_hat * dt) if lag_hat * dt > 0.0 else 0.0
    snr = best_corr / energy
    counter.add_arith()
    if freq < FREQ_MIN_HZ or freq > FREQ_MAX_HZ:
        return None, snr
    return freq, snr


def temporal_windowed(
    timestamps: Sequence[float],
    samples: Sequence[float],
    counter: OpCounter,
) -> ModeEstimate:
    """Short-window autocorrelation and midpoint instantaneous-period tracking."""

    start_ops = counter.total
    # Temporal mode tracks period on the sample index. Irregular timestamps
    # are not repaired here; that is the hybrid mode's job.
    del timestamps
    uniform = list(samples)
    counter.add_arith(len(uniform))
    dt = NOMINAL_DT
    mid = N_SAMPLES // 2
    # Prefer the window whose center is closest to the temporal midpoint.
    best_center_dist = N_SAMPLES
    chosen_freq: float | None = None
    chosen_snr = 0.0
    start = 0
    while start + _WINDOW <= N_SAMPLES:
        window = uniform[start : start + _WINDOW]
        freq, snr = _window_autocorr_freq(window, dt, counter)
        center = start + _WINDOW // 2
        dist = abs(center - mid)
        counter.add_arith(2)
        if freq is not None and dist < best_center_dist:
            best_center_dist = dist
            chosen_freq = freq
            chosen_snr = snr
        start += _HOP
        counter.add_candidate()
    confidence = _clip01(chosen_snr)
    residual = 1.0 - confidence
    counter.add_arith(2)
    return ModeEstimate(chosen_freq, chosen_snr, residual, confidence, counter.total - start_ops)


def lomb_scargle_powers(
    timestamps: Sequence[float],
    samples: Sequence[float],
    counter: OpCounter,
) -> list[float]:
    """Irregular-grid Lomb-Scargle periodogram on ``FREQ_GRID``."""

    n = len(samples)
    mean = _mean(samples, counter)
    centered = []
    variance = 0.0
    for value in samples:
        item = value - mean
        centered.append(item)
        variance += item * item
        counter.add_arith(3)
    counter.add_arith()
    variance /= max(n, 1)
    powers: list[float] = []
    if variance <= 1e-18:
        return [0.0] * len(FREQ_GRID)
    for freq in FREQ_GRID:
        omega = _TWO_PI * freq
        counter.add_arith()
        sum_sin2 = 0.0
        sum_cos2 = 0.0
        for time_s in timestamps:
            angle2 = 2.0 * omega * time_s
            counter.add_arith(2)
            sum_sin2 += math.sin(angle2)
            sum_cos2 += math.cos(angle2)
            counter.add_trig(2)
            counter.add_arith(2)
        tau = 0.0
        if omega != 0.0:
            counter.add_trig()
            tau = 0.5 * math.atan2(sum_sin2, sum_cos2) / omega
            counter.add_arith(3)
        yc = 0.0
        ys = 0.0
        cc = 0.0
        ss = 0.0
        for time_s, value in zip(timestamps, centered, strict=True):
            angle = omega * (time_s - tau)
            counter.add_arith(2)
            cosine = math.cos(angle)
            sine = math.sin(angle)
            counter.add_trig(2)
            yc += value * cosine
            ys += value * sine
            cc += cosine * cosine
            ss += sine * sine
            counter.add_arith(8)
        power = 0.0
        if cc > 0.0:
            power += (yc * yc) / cc
            counter.add_arith(3)
        if ss > 0.0:
            power += (ys * ys) / ss
            counter.add_arith(3)
        counter.add_arith(2)
        powers.append(power / (2.0 * variance))
        counter.add_candidate()
    return powers


def hybrid_irregular(
    timestamps: Sequence[float],
    samples: Sequence[float],
    counter: OpCounter,
) -> ModeEstimate:
    """Lomb-Scargle periodogram with a windowed temporal cross-check."""

    start_ops = counter.total
    powers = lomb_scargle_powers(timestamps, samples, counter)
    best_index = 0
    best_power = powers[0]
    for index, power in enumerate(powers):
        counter.add_arith()
        if power > best_power:
            best_power = power
            best_index = index
    ls_freq = FREQ_GRID[best_index]
    if 0 < best_index < len(powers) - 1:
        delta = _parabolic(
            powers[best_index - 1],
            powers[best_index],
            powers[best_index + 1],
            counter,
        )
        ls_freq = ls_freq + delta
        counter.add_arith(2)
    median_power = _median(list(powers), counter)
    counter.add_arith()
    ls_snr = best_power / median_power if median_power > 0.0 else 0.0
    temporal = temporal_windowed(timestamps, samples, counter)
    chosen = ls_freq
    snr = ls_snr
    if temporal.frequency_hz is not None:
        gap = abs(temporal.frequency_hz - ls_freq)
        counter.add_arith(2)
        if gap <= 2.0:
            chosen = 0.5 * (temporal.frequency_hz + ls_freq)
            snr = max(ls_snr, temporal.snr)
            counter.add_arith(3)
        elif temporal.snr > ls_snr:
            chosen = temporal.frequency_hz
            snr = temporal.snr
            counter.add_arith()
    confidence = spectral_confidence(snr)
    if temporal.frequency_hz is not None:
        confidence = max(confidence, temporal.confidence)
        counter.add_arith()
    residual = 1.0 - confidence
    counter.add_arith(3)
    if chosen < FREQ_MIN_HZ or chosen > FREQ_MAX_HZ:
        chosen_out: float | None = None
    else:
        chosen_out = chosen
    # Duration is referenced so the periodogram stays tied to the sealed window.
    counter.add_arith()
    _ = DURATION_S
    return ModeEstimate(chosen_out, snr, residual, confidence, counter.total - start_ops)


def run_mode(
    mode: str,
    timestamps: Sequence[float],
    samples: Sequence[float],
    counter: OpCounter,
) -> ModeEstimate:
    if mode == MODE_SPECTRAL:
        return spectral_harmonic(timestamps, samples, counter)
    if mode == MODE_TEMPORAL:
        return temporal_windowed(timestamps, samples, counter)
    if mode == MODE_HYBRID:
        return hybrid_irregular(timestamps, samples, counter)
    raise ValueError(mode)


def apply_gate(
    estimate: ModeEstimate,
    confidence_floor: float,
    residual_ceil: float,
    counter: OpCounter,
) -> tuple[bool, float | None]:
    """Return (abstained, frequency). Abstention stores no frequency."""

    counter.add_arith(2)
    if estimate.frequency_hz is None:
        return True, None
    if estimate.confidence < confidence_floor or estimate.residual > residual_ceil:
        return True, None
    return False, estimate.frequency_hz
