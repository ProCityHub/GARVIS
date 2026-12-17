"""Chapter 31 recognizers. Each policy sees samples and returns a prediction.

A0 is the fixed harmonic template. A1 routes. A2 reassesses. A3 does both.
C2 always spends the full reassessment depth. C1 is the same procedure as A3
with the escalation mask supplied by the caller, so the trigger rate can be
matched without this module drawing that mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from research.escalation_ablation.signals import (
    ALTERNATE_WEIGHTS,
    CREST_POWER_RATIO,
    F0_MAX_HZ,
    F0_MIN_HZ,
    GRID_HZ,
    HARMONIC_WEIGHTS,
    MAX_CHEAP_PEAKS,
    MAX_REASSESSMENT_MODES,
    N_SAMPLES,
    NYQUIST_BIN,
    PEAK_POWER_FRACTION,
    SNR_CAP,
    Threshold,
    commits,
    cos,
    sin,
    trigger_score,
)

_TWO_PI = 6.283185307179586


class Policy(NamedTuple):
    """One cell of the factorial, or the always-max-depth control."""

    name: str
    adaptive_route: bool
    reassess: bool
    always_max_depth: bool


class Decision(NamedTuple):
    """Commit-or-abstain outcome for one score map."""

    abstained: bool
    frequency_hz: float | None
    tentative_hz: float | None
    margin: float
    snr: float
    gap_hz: float | None
    trigger_score: float


class RawPrediction(NamedTuple):
    """Arm output before the reference is opened.

    ``margin``, ``snr``, and ``gap_hz`` describe the first pass. Tuning
    replays the commit rule from those three fields and does not read
    ``abstained``.
    """

    abstained: bool
    frequency_hz: float | None
    tentative_hz: float | None
    evaluations: int
    fourier_passes: int
    trigger_score: float
    escalated: bool
    first_pass_hz: float | None
    reassessment_modes: int
    margin: float
    snr: float
    gap_hz: float | None


A0 = Policy("A0", adaptive_route=False, reassess=False, always_max_depth=False)
A1 = Policy("A1", adaptive_route=True, reassess=False, always_max_depth=False)
A2 = Policy("A2", adaptive_route=False, reassess=True, always_max_depth=False)
A3 = Policy("A3", adaptive_route=True, reassess=True, always_max_depth=False)
C2 = Policy("C2", adaptive_route=False, reassess=True, always_max_depth=True)
POLICIES: tuple[Policy, ...] = (A0, A1, A2, A3, C2)
ARM_NAMES: tuple[str, ...] = ("A0", "A1", "A2", "A3", "C1", "C2")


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


def _hann_window(n: int) -> list[float]:
    window: list[float] = []
    for index in range(n):
        window.append(0.5 - 0.5 * cos(_TWO_PI * index / (n - 1)))
    return window


def _twiddle_tables(n: int) -> tuple[dict[int, float], dict[int, float]]:
    real: dict[int, float] = {}
    imag: dict[int, float] = {}
    length = 2
    while length <= n:
        angle = -_TWO_PI / length
        real[length] = cos(angle)
        imag[length] = sin(angle)
        length <<= 1
    return real, imag


_BITREV = _bit_reverse_indices(N_SAMPLES)
_HANN = _hann_window(N_SAMPLES)
_WLEN_RE, _WLEN_IM = _twiddle_tables(N_SAMPLES)


def _sqrt(value: float) -> float:
    """Fixed-iteration square root. Non-positive inputs return 0."""

    if value <= 0.0:
        return 0.0
    guess = value if value < 1.0 else 0.5 * (value + 1.0)
    for _ in range(12):
        guess = 0.5 * (guess + value / guess)
    return guess


def fourier_power(samples: Sequence[float], hann: bool) -> list[float]:
    """One Fourier pass. Returns power at bins ``0 .. Nyquist``."""

    if len(samples) != N_SAMPLES:
        raise ValueError(f"expected {N_SAMPLES} samples")
    real = [0.0] * N_SAMPLES
    imag = [0.0] * N_SAMPLES
    if hann:
        for index, sample in enumerate(samples):
            real[_BITREV[index]] = sample * _HANN[index]
    else:
        for index, sample in enumerate(samples):
            real[_BITREV[index]] = sample
    length = 2
    while length <= N_SAMPLES:
        half = length >> 1
        wlen_re = _WLEN_RE[length]
        wlen_im = _WLEN_IM[length]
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
        length <<= 1
    power: list[float] = []
    for bin_index in range(NYQUIST_BIN + 1):
        power.append(real[bin_index] * real[bin_index] + imag[bin_index] * imag[bin_index])
    return power


def _median(values: list[float]) -> float:
    if not values:
        raise ValueError("median of an empty sample is undefined")
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def _peak_facts(power: Sequence[float]) -> tuple[list[int], float, float]:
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


def _is_cheap(power: Sequence[float]) -> bool:
    peaks, max_power, median_power = _peak_facts(power)
    return len(peaks) <= MAX_CHEAP_PEAKS and max_power >= CREST_POWER_RATIO * median_power


def _choose_weights(power: Sequence[float]) -> tuple[float, float]:
    peaks, _, _ = _peak_facts(power)
    if not peaks:
        return HARMONIC_WEIGHTS
    best = max(peaks, key=lambda bin_index: (power[bin_index], -bin_index))
    if best % 2 == 0:
        half = best // 2
        if power[best] > 2.0 * power[half]:
            return ALTERNATE_WEIGHTS
    return HARMONIC_WEIGHTS


def _alternate(weights: tuple[float, float]) -> tuple[float, float]:
    if weights == HARMONIC_WEIGHTS:
        return ALTERNATE_WEIGHTS
    return HARMONIC_WEIGHTS


def _in_grid(frequency: int) -> bool:
    return F0_MIN_HZ <= frequency <= F0_MAX_HZ


def subharmonic_candidates(peak_bins: Sequence[int]) -> list[int]:
    """Candidate fundamentals implied by spectral peaks."""

    found: set[int] = set()
    for peak in peak_bins:
        for divisor in (1, 2, 3, 4):
            if peak % divisor != 0:
                continue
            candidate = peak // divisor
            if _in_grid(candidate):
                found.add(candidate)
    return sorted(found)


def _half_and_third(frequency: int) -> list[int]:
    found: list[int] = []
    for divisor in (2, 3):
        if frequency % divisor != 0:
            continue
        candidate = frequency // divisor
        if _in_grid(candidate):
            found.append(candidate)
    return found


def harmonic_score(power: Sequence[float], frequency: int, weights: tuple[float, float]) -> float:
    """Weighted sum of harmonic magnitudes. Out-of-band partials add nothing."""

    total = 0.0
    for harmonic, weight in enumerate(weights, start=1):
        if weight == 0.0:
            continue
        bin_index = harmonic * frequency
        if bin_index > NYQUIST_BIN:
            continue
        total += weight * _sqrt(power[bin_index])
    return total


def score_candidates(
    power: Sequence[float],
    candidates: Sequence[int],
    weights: tuple[float, float],
) -> tuple[dict[int, float], int]:
    """Score each candidate once. The count is the candidate–peak cost."""

    scores: dict[int, float] = {}
    for frequency in candidates:
        scores[int(frequency)] = harmonic_score(power, int(frequency), weights)
    return scores, len(candidates)


def score_stats(
    scores: dict[int, float],
) -> tuple[float | None, float, float, float | None]:
    """Tentative frequency, margin, capped SNR, and gap. Ties break toward lower Hz."""

    if not scores:
        return None, 0.0, 0.0, None
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    frequency, top = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0.0
    gap = abs(frequency - ordered[1][0]) if len(ordered) > 1 else None
    margin = 0.0 if top <= 0.0 else (top - second) / top
    median_score = _median([value for _, value in ordered])
    if median_score <= 0.0:
        snr = SNR_CAP if top > 0.0 else 0.0
    else:
        snr = top / median_score
        if snr > SNR_CAP:
            snr = SNR_CAP
    return float(frequency), margin, snr, None if gap is None else float(gap)


def decide(scores: dict[int, float], threshold: Threshold) -> Decision:
    """Apply the shared commit rule. Ambiguous gaps abstain."""

    tentative, margin, snr, gap = score_stats(scores)
    accepted = commits(margin, snr, gap, tentative, threshold)
    return Decision(
        abstained=not accepted,
        frequency_hz=tentative if accepted else None,
        tentative_hz=tentative,
        margin=margin,
        snr=snr,
        gap_hz=gap,
        trigger_score=trigger_score(margin, snr, gap),
    )


def _top_frequencies(scores: dict[int, float], limit: int) -> list[int]:
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [frequency for frequency, _ in ordered[:limit]]


def _route(
    samples: Sequence[float],
    policy: Policy,
) -> tuple[dict[int, float], int, int, tuple[float, float], list[float], list[float] | None]:
    """First pass.

    Returns scores, candidate evaluations, Fourier passes, weights, the
    rectangular spectrum, and the Hann spectrum when a second pass was run.
    """

    rectangular = fourier_power(samples, hann=False)
    passes = 1
    weights = _choose_weights(rectangular) if policy.adaptive_route else HARMONIC_WEIGHTS
    cheap = policy.adaptive_route and not policy.always_max_depth and _is_cheap(rectangular)
    if cheap:
        peaks, _, _ = _peak_facts(rectangular)
        candidates = subharmonic_candidates(peaks)
        scores, evaluations = score_candidates(rectangular, candidates, weights)
        return scores, evaluations, passes, weights, rectangular, None

    scores, evaluations = score_candidates(rectangular, GRID_HZ, weights)
    deep = policy.always_max_depth or policy.adaptive_route
    if not deep:
        return scores, evaluations, passes, weights, rectangular, None
    hann_power = fourier_power(samples, hann=True)
    passes += 1
    hann_scores, hann_evaluations = score_candidates(hann_power, GRID_HZ, weights)
    evaluations += hann_evaluations
    rect_top = max(scores.values()) if scores else 0.0
    hann_top = max(hann_scores.values()) if hann_scores else 0.0
    if hann_top > rect_top:
        scores = hann_scores
    return scores, evaluations, passes, weights, rectangular, hann_power


def recognize(
    samples: Sequence[float],
    policy: Policy,
    threshold: Threshold,
    *,
    escalate: bool | None = None,
) -> RawPrediction:
    """Predict a fundamental, or abstain. ``samples`` is the only signal input."""

    scores, evaluations, passes, weights, _rectangular, hann_power = _route(samples, policy)
    first = decide(scores, threshold)
    if policy.always_max_depth:
        do_escalate = True
    elif escalate is not None:
        do_escalate = escalate
    elif policy.reassess:
        do_escalate = first.abstained
    else:
        do_escalate = False

    official = first
    modes = 0
    if do_escalate:
        routed_keys = list(scores)
        current_scores = dict(scores)
        current_weights = _alternate(weights)
        hann_done = hann_power is not None
        decision = first
        for mode in range(1, MAX_REASSESSMENT_MODES + 1):
            if mode > 1 and not policy.always_max_depth and not decision.abstained:
                break
            if mode == 1:
                current_scores, spent = score_candidates(_rectangular, routed_keys, current_weights)
                evaluations += spent
            elif mode == 2:
                extra: list[int] = []
                for candidate in _top_frequencies(current_scores, 3):
                    extra.extend(_half_and_third(candidate))
                fresh = [
                    frequency for frequency in sorted(set(extra)) if frequency not in current_scores
                ]
                added, spent = score_candidates(_rectangular, fresh, HARMONIC_WEIGHTS)
                evaluations += spent
                current_scores.update(added)
            else:
                if not hann_done:
                    hann_power = fourier_power(samples, hann=True)
                    passes += 1
                    hann_done = True
                assert hann_power is not None
                top = _top_frequencies(current_scores, 5)
                replaced, spent = score_candidates(hann_power, top, HARMONIC_WEIGHTS)
                evaluations += spent
                current_scores.update(replaced)
            decision = decide(current_scores, threshold)
            modes = mode
        official = decision

    official_hz: float | None = None if official.abstained else official.frequency_hz
    return RawPrediction(
        abstained=official.abstained,
        frequency_hz=official_hz,
        tentative_hz=first.tentative_hz,
        evaluations=evaluations,
        fourier_passes=passes,
        trigger_score=first.trigger_score,
        escalated=do_escalate,
        first_pass_hz=first.tentative_hz,
        reassessment_modes=modes,
        margin=first.margin,
        snr=first.snr,
        gap_hz=first.gap_hz,
    )
