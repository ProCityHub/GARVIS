"""Synthetic Chapter 49 signal worlds and the sealed reference.

The generator is the only place that knows the reference frequency and
the regime. Arms receive timestamps and samples. The reference stays
inside ``HiddenReference`` until the caller presents a SHA-256 digest of
the prediction it is about to score.

The waveforms are synthetic. They are not recorded episodes. Magnitudes
are not required to match any unpublished figure. Software modes in this
package are not equated with fixed cognitive frequencies.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import NamedTuple

STUDY_ID = "P-FMS-049"
FROZEN_ON = "2026-12-23"

N_SAMPLES = 256
SAMPLE_RATE_HZ = 256.0
DURATION_S = N_SAMPLES / SAMPLE_RATE_HZ
NOMINAL_DT = 1.0 / SAMPLE_RATE_HZ
NYQUIST_HZ = SAMPLE_RATE_HZ / 2.0

N_WORLDS = 24
N_HELD_OUT_SEEDS = 5
N_TUNING_SEEDS = 3
SIGNALS_PER_EPISODE = 60
SIGNALS_PER_REGIME = 12
EPISODES_PER_ARM = N_WORLDS * N_HELD_OUT_SEEDS
SIGNALS_PER_ARM = EPISODES_PER_ARM * SIGNALS_PER_EPISODE

TOLERANCE_HZ = 2.0
FREQ_MIN_HZ = 12.0
FREQ_MAX_HZ = 56.0
FREQ_STEP_HZ = 1.0
FREQ_GRID: tuple[float, ...] = tuple(
    FREQ_MIN_HZ + index * FREQ_STEP_HZ
    for index in range(int((FREQ_MAX_HZ - FREQ_MIN_HZ) / FREQ_STEP_HZ) + 1)
)

TUNING_SEEDS: tuple[int, ...] = (49_049_001, 49_049_002, 49_049_003)
HELD_OUT_SEEDS: tuple[int, ...] = (
    49_049_101,
    49_049_102,
    49_049_103,
    49_049_104,
    49_049_105,
)

N_BOOTSTRAP = 10_000
BOOTSTRAP_SEEDS: dict[str, int] = {
    "h1_ops_hybrid_cluster": 49_049_901,
    "h1_ops_hybrid_naive": 49_049_902,
    "h1_ops_posthoc_cluster": 49_049_903,
    "h1_ops_posthoc_naive": 49_049_904,
    "h2_spectral_cluster": 49_049_905,
    "h2_spectral_naive": 49_049_906,
    "h2_temporal_cluster": 49_049_907,
    "h2_temporal_naive": 49_049_908,
    "h4_shuffle_cluster": 49_049_909,
    "h4_shuffle_naive": 49_049_910,
    "h4_random_cluster": 49_049_911,
    "h4_random_naive": 49_049_912,
    "h5_ops_cluster": 49_049_913,
    "h5_ops_naive": 49_049_914,
    "h5_acc_cluster": 49_049_915,
    "h5_acc_naive": 49_049_916,
}

RANDOM_ARM_SEED = 49_049_921
SHUFFLE_FEEDBACK_SEED = 49_049_922

REGIME_STATIONARY = "stationary_harmonic"
REGIME_CHIRP = "nonstationary_chirp"
REGIME_DUAL = "overlapping_dual_source"
REGIME_IRREGULAR = "irregular_inharmonic"
REGIME_NOISE = "ambiguous_noise"
DETERMINATE_REGIMES: tuple[str, ...] = (
    REGIME_STATIONARY,
    REGIME_CHIRP,
    REGIME_DUAL,
    REGIME_IRREGULAR,
)
ALL_REGIMES: tuple[str, ...] = DETERMINATE_REGIMES + (REGIME_NOISE,)

AMBIGUOUS = "AMBIGUOUS"
_SHA256 = 64
_STREAM_STRIDE = 1_000_003
_TWO_PI = 6.283185307179586

# 4 bands x 2 noise floors x 3 jitter scales = 24 worlds.
_BANDS: tuple[tuple[float, float], ...] = (
    (16.0, 28.0),
    (22.0, 34.0),
    (28.0, 40.0),
    (34.0, 46.0),
)
_NOISE_FLOORS: tuple[float, ...] = (0.06, 0.18)
_JITTER_SCALES: tuple[float, ...] = (0.0, 0.18, 0.42)
_PARTIAL_RATIO_SETS: tuple[tuple[float, ...], ...] = (
    (1.0, 1.47, 2.13),
    (1.0, 1.53, 2.27),
    (1.0, 1.61, 2.41),
    (1.0, 1.39, 2.09),
)


class WorldSpec(NamedTuple):
    """One independent signal-world configuration."""

    world_id: int
    f_min_hz: float
    f_max_hz: float
    noise_floor: float
    jitter_scale: float
    chirp_span_hz: float
    dual_sep_hz: float
    partial_ratios: tuple[float, ...]
    quadratic_chirp: bool


class VisibleSignal(NamedTuple):
    """What an arm is allowed to see."""

    timestamps: tuple[float, ...]
    samples: tuple[float, ...]
    world_id: int
    seed: int
    signal_index: int


class RevealedReference(NamedTuple):
    """Label block. Constructed only after a prediction digest is accepted."""

    regime: str
    determinate: bool
    ambiguous: bool
    reference_hz: float | None
    world_id: int
    seed: int
    signal_index: int


class HiddenReference:
    """Reference sealed until a prediction digest is presented."""

    def __init__(
        self,
        regime: str,
        determinate: bool,
        ambiguous: bool,
        reference_hz: float | None,
        world_id: int,
        seed: int,
        signal_index: int,
    ) -> None:
        self._regime = regime
        self._determinate = determinate
        self._ambiguous = ambiguous
        self._reference_hz = reference_hz
        self._world_id = world_id
        self._seed = seed
        self._index = signal_index
        self.revealed = False

    def __repr__(self) -> str:
        return f"HiddenReference(sealed={not self.revealed})"

    def reveal(self, prediction_hash: str) -> RevealedReference:
        """Open the seal. ``prediction_hash`` must already be a SHA-256 digest."""

        if not is_sha256(prediction_hash):
            raise RuntimeError("reference stays hidden until the prediction hash is frozen")
        self.revealed = True
        return RevealedReference(
            regime=self._regime,
            determinate=self._determinate,
            ambiguous=self._ambiguous,
            reference_hz=self._reference_hz,
            world_id=self._world_id,
            seed=self._seed,
            signal_index=self._index,
        )


def is_sha256(value: str) -> bool:
    if len(value) != _SHA256:
        return False
    for character in value:
        if character not in "0123456789abcdef":
            return False
    return True


def prediction_digest(
    arm: str,
    world_id: int,
    seed: int,
    index: int,
    abstained: bool,
    frequency_hz: float | None,
    mode: str,
) -> str:
    """Hash the frozen prediction. The seal opens only after this digest exists."""

    if abstained or frequency_hz is None:
        payload = f"{arm}|{world_id}|{seed}|{index}|{AMBIGUOUS}|{mode}"
    else:
        payload = f"{arm}|{world_id}|{seed}|{index}|{frequency_hz:.4f}|{mode}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_worlds() -> tuple[WorldSpec, ...]:
    worlds: list[WorldSpec] = []
    world_id = 0
    for band in _BANDS:
        for noise in _NOISE_FLOORS:
            for jitter in _JITTER_SCALES:
                worlds.append(
                    WorldSpec(
                        world_id=world_id,
                        f_min_hz=band[0],
                        f_max_hz=band[1],
                        noise_floor=noise,
                        jitter_scale=jitter,
                        chirp_span_hz=16.0 + float(world_id % 5),
                        dual_sep_hz=7.0 + float(world_id % 4),
                        partial_ratios=_PARTIAL_RATIO_SETS[world_id % 4],
                        quadratic_chirp=(world_id % 2 == 1),
                    )
                )
                world_id += 1
    if len(worlds) != N_WORLDS:
        raise RuntimeError("world table must contain 24 configurations")
    return tuple(worlds)


WORLDS: tuple[WorldSpec, ...] = build_worlds()


def regime_for(index: int) -> str:
    if index < 0 or index >= SIGNALS_PER_EPISODE:
        raise ValueError(index)
    return ALL_REGIMES[index // SIGNALS_PER_REGIME]


def stream_seed(seed: int, world_id: int, index: int) -> int:
    return seed * _STREAM_STRIDE + world_id * 10_007 + index


def _draw_frequency(rng: random.Random, world: WorldSpec) -> float:
    span = world.f_max_hz - world.f_min_hz
    return world.f_min_hz + rng.random() * span


def _uniform_timestamps() -> tuple[float, ...]:
    return tuple(index * NOMINAL_DT for index in range(N_SAMPLES))


def _irregular_timestamps(rng: random.Random, jitter_scale: float) -> tuple[float, ...]:
    """Monotone warped clock plus jitter. Average rate stays near the nominal rate."""

    scale = jitter_scale if jitter_scale >= 0.55 else 0.62
    gamma = 0.62 + 0.18 * rng.random() if rng.random() < 0.5 else 1.28 + 0.22 * rng.random()
    stamps: list[float] = []
    for index in range(N_SAMPLES):
        unit = index / (N_SAMPLES - 1)
        warped = DURATION_S * (unit**gamma)
        jitter = 0.0
        if 0 < index < N_SAMPLES - 1:
            jitter = (rng.random() * 2.0 - 1.0) * scale * NOMINAL_DT
        stamps.append(warped + jitter)
    stamps[0] = 0.0
    for index in range(1, N_SAMPLES):
        if stamps[index] <= stamps[index - 1]:
            stamps[index] = stamps[index - 1] + 0.20 * NOMINAL_DT
    duration = stamps[-1]
    scale_t = DURATION_S / duration if duration > 0.0 else 1.0
    return tuple(stamp * scale_t for stamp in stamps)


def _irwin_hall(rng: random.Random) -> float:
    total = 0.0
    for _ in range(12):
        total += rng.random()
    return total - 6.0


def _add_noise(samples: list[float], rng: random.Random, scale: float) -> None:
    if scale <= 0.0:
        return
    for index in range(len(samples)):
        samples[index] += scale * _irwin_hall(rng)


def _harmonic_sample(freq_hz: float, time_s: float, phase: float, n_harmonics: int) -> float:
    value = math.sin(_TWO_PI * freq_hz * time_s + phase)
    if n_harmonics >= 2:
        value += 0.45 * math.sin(_TWO_PI * 2.0 * freq_hz * time_s + phase * 1.3)
    if n_harmonics >= 3:
        value += 0.22 * math.sin(_TWO_PI * 3.0 * freq_hz * time_s + phase * 0.7)
    return value


def _chirp_phase(world: WorldSpec, f_mid: float, time_s: float, phase: float) -> float:
    span = world.chirp_span_hz
    # Quadratic sweep: f(t) = f_mid - 0.25*span + span * t^2, so f(0.5) = f_mid.
    # The spectral centroid is not the midpoint instantaneous frequency.
    f0 = f_mid - 0.25 * span
    return _TWO_PI * (f0 * time_s + span * (time_s**3) / 3.0) + phase


def generate_signal(
    world: WorldSpec, seed: int, index: int
) -> tuple[VisibleSignal, HiddenReference]:
    """Draw one sealed signal. The arm never receives the hidden fields."""

    rng = random.Random(stream_seed(seed, world.world_id, index))
    regime = regime_for(index)
    samples = [0.0] * N_SAMPLES
    reference_hz: float | None
    determinate = regime != REGIME_NOISE

    if regime == REGIME_STATIONARY:
        timestamps = _uniform_timestamps()
        f0 = _draw_frequency(rng, world)
        phase = rng.random() * _TWO_PI
        n_harmonics = 2
        for i, time_s in enumerate(timestamps):
            samples[i] = _harmonic_sample(f0, time_s, phase, n_harmonics)
        _add_noise(samples, rng, world.noise_floor)
        reference_hz = f0
    elif regime == REGIME_CHIRP:
        timestamps = _uniform_timestamps()
        f_mid = _draw_frequency(rng, world)
        phase = rng.random() * _TWO_PI
        for i, time_s in enumerate(timestamps):
            samples[i] = math.sin(_chirp_phase(world, f_mid, time_s, phase))
            samples[i] += 0.30 * math.sin(2.0 * _chirp_phase(world, f_mid, time_s, phase))
        _add_noise(samples, rng, world.noise_floor)
        reference_hz = f_mid
    elif regime == REGIME_DUAL:
        timestamps = _uniform_timestamps()
        f_a = _draw_frequency(rng, world)
        f_b = f_a + world.dual_sep_hz
        if f_b > FREQ_MAX_HZ - 1.0:
            f_b = f_a - world.dual_sep_hz
        phase_a = rng.random() * _TWO_PI
        phase_b = rng.random() * _TWO_PI
        amp_a = 1.0
        amp_b = 0.82
        if rng.random() < 0.5:
            amp_a, amp_b = amp_b, amp_a
            f_ref = f_b
        else:
            f_ref = f_a
        for i, time_s in enumerate(timestamps):
            samples[i] = amp_a * _harmonic_sample(f_a, time_s, phase_a, 2)
            samples[i] += amp_b * _harmonic_sample(f_b, time_s, phase_b, 2)
        _add_noise(samples, rng, world.noise_floor)
        reference_hz = f_ref
    elif regime == REGIME_IRREGULAR:
        timestamps = _irregular_timestamps(rng, world.jitter_scale)
        f0 = _draw_frequency(rng, world)
        phase = rng.random() * _TWO_PI
        ratios = world.partial_ratios
        amps = (1.00, 0.42, 0.28)
        for i, time_s in enumerate(timestamps):
            value = 0.0
            for ratio, amp in zip(ratios, amps, strict=True):
                value += amp * math.sin(_TWO_PI * ratio * f0 * time_s + phase * ratio)
            samples[i] = value
        _add_noise(samples, rng, world.noise_floor)
        reference_hz = f0
    else:
        timestamps = _uniform_timestamps()
        kind = index % 3
        if kind == 0:
            for i in range(N_SAMPLES):
                samples[i] = _irwin_hall(rng)
        elif kind == 1:
            f0 = _draw_frequency(rng, world)
            phase = rng.random() * _TWO_PI
            for i, time_s in enumerate(timestamps):
                samples[i] = 0.08 * math.sin(_TWO_PI * f0 * time_s + phase)
            _add_noise(samples, rng, 1.35)
        else:
            for i in range(N_SAMPLES):
                samples[i] = 0.04 * _irwin_hall(rng)
            _add_noise(samples, rng, 1.10)
        reference_hz = None

    visible = VisibleSignal(
        timestamps=timestamps,
        samples=tuple(samples),
        world_id=world.world_id,
        seed=seed,
        signal_index=index,
    )
    hidden = HiddenReference(
        regime=regime,
        determinate=determinate,
        ambiguous=not determinate,
        reference_hz=reference_hz,
        world_id=world.world_id,
        seed=seed,
        signal_index=index,
    )
    return visible, hidden


def worlds_payload() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for world in WORLDS:
        rows.append(
            {
                "world_id": world.world_id,
                "f_min_hz": world.f_min_hz,
                "f_max_hz": world.f_max_hz,
                "noise_floor": world.noise_floor,
                "jitter_scale": world.jitter_scale,
                "chirp_span_hz": world.chirp_span_hz,
                "dual_sep_hz": world.dual_sep_hz,
                "partial_ratios": list(world.partial_ratios),
                "quadratic_chirp": world.quadratic_chirp,
            }
        )
    return rows
