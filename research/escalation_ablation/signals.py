"""Synthetic harmonic signals and the frozen Chapter 31 decision rule.

The waveform generator is the only place that knows the reference frequency.
Arms receive samples. The reference stays inside ``HiddenReference`` until
the caller presents a SHA-256 digest of the prediction it is about to score.

Noise is an Irwin–Hall draw, not ``random.Random.gauss``, so the stream does
not call libm trigonometry. Sinusoids use a fixed Taylor recurrence.
"""

from __future__ import annotations

import hashlib
import random
from typing import NamedTuple

STUDY_ID = "P-EA-031"
FROZEN_ON = "2026-12-16"

N_SAMPLES = 256
SAMPLE_RATE_HZ = 256
NYQUIST_BIN = N_SAMPLES // 2
DURATION_S = N_SAMPLES / SAMPLE_RATE_HZ

F0_MIN_HZ = 24
F0_MAX_HZ = 60
GRID_HZ: tuple[int, ...] = tuple(range(F0_MIN_HZ, F0_MAX_HZ + 1))
TOLERANCE_HZ = 2.0
MAX_REASSESSMENT_MODES = 3

HARMONIC_WEIGHTS: tuple[float, float] = (1.0, 0.5)
ALTERNATE_WEIGHTS: tuple[float, float] = (0.0, 1.0)

N_PER_SEED = 200
N_SEEDS = 10
N_ORACLE = 200
SIGNALS_PER_ARM = N_PER_SEED * N_SEEDS

TUNING_SEEDS: tuple[int, ...] = tuple(range(31_031_001, 31_031_011))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(31_031_101, 31_031_111))
ORACLE_SEED = 31_031_903
SHUFFLE_SEED = 31_031_902
C1_SEED = 31_031_904
BOOTSTRAP_SEED = 31_031_901
BOOTSTRAP_RESAMPLES = 10_000

MARGIN_GRID: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30)
SNR_GRID: tuple[float, ...] = (1.25, 2.0, 3.0, 4.0)
ABSTENTION_CONSTRAINT = 0.50
SNR_REF = 3.0
SNR_CAP = 1_000_000.0

PEAK_POWER_FRACTION = 0.0625
CREST_POWER_RATIO = 64.0
MAX_CHEAP_PEAKS = 4

CLEAR_NOISE = 0.05
MODERATE_NOISE = 0.45
AMBIGUOUS_NOISE = 0.08
LOW_SNR_NOISE = 1.80

H4_MIN_CLASS = 30
H4_AUROC_MIN = 0.70
SHUFFLE_ACC_MIN = 0.02
SHUFFLE_ACC_MAX = 0.20

KIND_CLEAR = "clear"
KIND_MODERATE = "moderate"
KIND_MISSING = "missing_fundamental"
KIND_DUAL = "dual_candidate"
KIND_LOW = "low_snr"
DETERMINATE_KINDS = frozenset({KIND_CLEAR, KIND_MODERATE})
AMBIGUOUS_KINDS = frozenset({KIND_MISSING, KIND_DUAL, KIND_LOW})

_PI = 3.141592653589793
_HALF_PI = 1.5707963267948966
_TWO_PI = 6.283185307179586
_SHA256 = 64

_STREAM_STRIDE = 1_000_003


class Threshold(NamedTuple):
    """Shared commit rule. Selected on tuning seeds, then frozen for the run."""

    margin: float
    snr_min: float


class RevealedReference(NamedTuple):
    """Label block. Constructed only after a prediction digest is accepted."""

    kind: str
    determinate: bool
    ambiguous: bool
    reference_hz: float | None


class HiddenReference:
    """Reference frequency sealed until a prediction digest is presented."""

    def __init__(
        self,
        kind: str,
        determinate: bool,
        ambiguous: bool,
        reference_hz: float | None,
    ) -> None:
        self._kind = kind
        self._determinate = determinate
        self._ambiguous = ambiguous
        self._reference_hz = reference_hz
        self.revealed = False

    def __repr__(self) -> str:
        return f"HiddenReference(sealed={not self.revealed})"

    def reveal(self, prediction_hash: str) -> RevealedReference:
        """Open the seal. ``prediction_hash`` must already be a SHA-256 digest."""

        if not _is_sha256(prediction_hash):
            raise RuntimeError("reference stays hidden until the prediction hash is frozen")
        self.revealed = True
        return RevealedReference(
            kind=self._kind,
            determinate=self._determinate,
            ambiguous=self._ambiguous,
            reference_hz=self._reference_hz,
        )


class SealedSignal:
    """Samples plus a seal factory. The reference fields are name-mangled."""

    def __init__(
        self,
        samples: tuple[float, ...],
        kind: str,
        determinate: bool,
        ambiguous: bool,
        reference_hz: float | None,
    ) -> None:
        self.samples = samples
        self.__kind = kind
        self.__determinate = determinate
        self.__ambiguous = ambiguous
        self.__reference_hz = reference_hz

    def seal(self) -> HiddenReference:
        """Return a fresh seal. Each arm must open its own."""

        return HiddenReference(
            self.__kind,
            self.__determinate,
            self.__ambiguous,
            self.__reference_hz,
        )


def _is_sha256(value: str) -> bool:
    if len(value) != _SHA256:
        return False
    for character in value:
        if character not in "0123456789abcdef":
            return False
    return True


def sin(theta: float) -> float:
    """Deterministic sine. Range reduction uses the fixed ``_PI`` literal."""

    turns = theta % _TWO_PI
    if turns > _PI:
        turns -= _TWO_PI
    sign = 1.0
    if turns < 0.0:
        turns = -turns
        sign = -1.0
    if turns > _HALF_PI:
        turns = _PI - turns
    square = turns * turns
    term = turns
    total = turns
    for k in range(1, 10):
        term *= -square / ((2 * k) * (2 * k + 1))
        total += term
    return sign * total


def cos(theta: float) -> float:
    """Deterministic cosine via the sine shift."""

    return sin(theta + _HALF_PI)


def stream_seed(seed: int, index: int) -> int:
    """Independent stream for one signal. Does not advance any other seed."""

    return seed * _STREAM_STRIDE + index


def kind_for(index: int) -> str:
    """Frozen mixture. Index modulo 100, the same on every seed."""

    bucket = index % 100
    if bucket < 40:
        return KIND_CLEAR
    if bucket < 65:
        return KIND_MODERATE
    if bucket < 77:
        return KIND_MISSING
    if bucket < 89:
        return KIND_DUAL
    return KIND_LOW


def canonical_prediction(
    arm: str,
    seed: int,
    index: int,
    abstained: bool,
    frequency_hz: float | None,
) -> str:
    """Byte string that is hashed before the reference is opened."""

    if abstained or frequency_hz is None:
        token = "abstain"
    else:
        token = f"{frequency_hz:.1f}"
    return f"{arm}|{seed}|{index}|{token}"


def prediction_digest(
    arm: str,
    seed: int,
    index: int,
    abstained: bool,
    frequency_hz: float | None,
) -> str:
    """SHA-256 of :func:`canonical_prediction`."""

    text = canonical_prediction(arm, seed, index, abstained, frequency_hz)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def gap_is_ambiguous(gap_hz: float | None) -> bool:
    """True when the top two candidates are within the book's 2 Hz tolerance."""

    return gap_hz is not None and gap_hz <= TOLERANCE_HZ


def commits(
    margin: float,
    snr: float,
    gap_hz: float | None,
    tentative_hz: float | None,
    threshold: Threshold,
) -> bool:
    """Commit rule shared by every arm. A close pair is never forced."""

    if tentative_hz is None:
        return False
    if gap_is_ambiguous(gap_hz):
        return False
    if margin < threshold.margin:
        return False
    if snr < threshold.snr_min:
        return False
    return True


def trigger_score(margin: float, snr: float, gap_hz: float | None) -> float:
    """First-pass uncertainty in ``[0, 1]``. Higher means less trustworthy."""

    margin_term = min(1.0, max(0.0, 1.0 - margin))
    if snr >= SNR_REF:
        snr_term = 0.0
    else:
        snr_term = min(1.0, max(0.0, 1.0 - snr / SNR_REF))
    close_term = 1.0 if gap_is_ambiguous(gap_hz) else 0.0
    return max(margin_term, snr_term, close_term)


def _unit_noise(generator: random.Random) -> float:
    total = 0.0
    for _ in range(12):
        total += generator.random()
    return total - 6.0


def _add_tone(
    buffer: list[float],
    amplitude: float,
    harmonic: int,
    phase: float,
) -> None:
    if amplitude == 0.0 or harmonic <= 0 or harmonic > NYQUIST_BIN:
        return
    step = _TWO_PI * harmonic / N_SAMPLES
    step_re = cos(step)
    step_im = sin(step)
    point_re = cos(phase)
    point_im = sin(phase)
    for index in range(N_SAMPLES):
        buffer[index] += amplitude * point_im
        next_re = point_re * step_re - point_im * step_im
        point_im = point_re * step_im + point_im * step_re
        point_re = next_re


def _dual_partner(f0: int, generator: random.Random) -> int:
    delta = 5 + generator.randrange(4)
    if f0 + delta <= F0_MAX_HZ:
        return f0 + delta
    return f0 - delta


def generate_signal(seed: int, index: int, *, profile: str = "mixture") -> SealedSignal:
    """One sealed waveform.

    ``profile="mixture"`` uses the frozen kind schedule. ``profile="oracle"``
    is a noise-free clear tone. The samples tuple has no label fields.
    """

    if profile not in {"mixture", "oracle"}:
        raise ValueError("profile must be 'mixture' or 'oracle'")
    if index < 0:
        raise ValueError("index must be non-negative")
    generator = random.Random(stream_seed(seed, index))
    kind = KIND_CLEAR if profile == "oracle" else kind_for(index)
    f0 = GRID_HZ[generator.randrange(len(GRID_HZ))]
    partner = _dual_partner(f0, generator) if kind == KIND_DUAL else None
    buffer = [0.0] * N_SAMPLES

    def phase() -> float:
        return generator.random() * _TWO_PI

    if kind == KIND_MISSING:
        _add_tone(buffer, 1.0, 2 * f0, phase())
        third = 3 * f0
        if third <= NYQUIST_BIN:
            _add_tone(buffer, 0.45, third, phase())
    elif kind == KIND_DUAL:
        assert partner is not None
        _add_tone(buffer, 1.0, f0, phase())
        _add_tone(buffer, 0.5, 2 * f0, phase())
        _add_tone(buffer, 0.95, partner, phase())
        _add_tone(buffer, 0.475, 2 * partner, phase())
    else:
        _add_tone(buffer, 1.0, f0, phase())
        _add_tone(buffer, 0.5, 2 * f0, phase())

    if profile == "oracle":
        noise_scale = 0.0
    elif kind == KIND_CLEAR:
        noise_scale = CLEAR_NOISE
    elif kind == KIND_MODERATE:
        noise_scale = MODERATE_NOISE
    elif kind == KIND_LOW:
        noise_scale = LOW_SNR_NOISE
    else:
        noise_scale = AMBIGUOUS_NOISE
    if noise_scale > 0.0:
        for index_n in range(N_SAMPLES):
            buffer[index_n] += noise_scale * _unit_noise(generator)

    determinate = kind in DETERMINATE_KINDS
    ambiguous = kind in AMBIGUOUS_KINDS
    if determinate == ambiguous:
        raise RuntimeError("signal class must be determinate or ambiguous, not both")
    reference = float(f0) if determinate else None
    return SealedSignal(tuple(buffer), kind, determinate, ambiguous, reference)


def generate_batch(seed: int, count: int, *, profile: str = "mixture") -> list[SealedSignal]:
    """Signals ``0 .. count-1`` for one seed, in index order."""

    return [generate_signal(seed, index, profile=profile) for index in range(count)]
