"""Frozen synthetic generator for P-EMO-060.

Three worlds are defined here before any scoring run. Observations carry
Irwin-Hall noise and a missingness mask. Latent d and u are distractors.
The generator uses only the Python standard library.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, NamedTuple

_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
CONFIG: dict[str, Any] = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))

STUDY_ID = str(CONFIG["study_id"])
CHOICES = tuple(CONFIG["choices"])
N_CONTEXTS = int(CONFIG["n_contexts"])
N_TRAIN = int(CONFIG["n_train"])
N_TEST = int(CONFIG["n_test"])
OBS_NOISE_SCALE = float(CONFIG["obs_noise_scale"])
MCAR_RATE = float(CONFIG["mcar_rate"])
MNAR_BASE = float(CONFIG["mnar_base"])
MNAR_Q_SLOPE = float(CONFIG["mnar_q_slope"])
AMBIVALENCE_MIX = float(CONFIG["ambivalence_mix"])
AMBIVALENCE_LOW = float(CONFIG["ambivalence_low"])
W_H_THRESHOLD = float(CONFIG["w_h_threshold"])
W_H_D_THRESHOLD = float(CONFIG["w_h_d_threshold"])
W_D_THRESHOLD = float(CONFIG["w_d_threshold"])
N_TUNING_SEEDS = int(CONFIG["n_tuning_seeds"])
N_HELD_OUT_SEEDS = int(CONFIG["n_held_out_seeds"])
TUNING_SEEDS = tuple(int(CONFIG["tuning_seed_start"]) + i for i in range(N_TUNING_SEEDS))
HELD_OUT_SEEDS = tuple(int(CONFIG["held_out_seed_start"]) + i for i in range(N_HELD_OUT_SEEDS))
WORLDS = tuple(CONFIG["worlds"])
REGIMES = tuple(CONFIG["regimes"])
WORLD_INDEX = {name: index for index, name in enumerate(WORLDS)}
REGIME_INDEX = {name: index for index, name in enumerate(REGIMES)}
IDENTITY_P = float(CONFIG["identity_example_p"])
IDENTITY_Q = float(CONFIG["identity_example_q"])
IDENTITY_D = float(CONFIG["identity_example_d"])
IDENTITY_H = float(CONFIG["identity_example_h"])
FLOAT_TOL = float(CONFIG["float_tol"])

APPROACH = 0
AVOID = 1
FREEZE = 2
CHANNELS = ("v", "a", "P", "Q", "d")


class LatentState(NamedTuple):
    """Latent generator state e = (v, a, P, Q, d, u)."""

    v: float
    a: float
    p: float
    q: float
    d: float
    u: float
    context: int
    choice: int


class Observation(NamedTuple):
    """Noisy, possibly incomplete observation presented to an arm."""

    context: int
    v: float | None
    a: float | None
    p: float | None
    q: float | None
    d: float | None
    miss_v: bool
    miss_a: bool
    miss_p: bool
    miss_q: bool
    miss_d: bool
    choice: int
    world: str
    regime: str
    seed: int
    trial_index: int
    split: str


def clip(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def irwin_hall(rng: random.Random) -> float:
    """Mean-zero Irwin-Hall draw from twelve uniforms. No libm Gaussian."""

    return sum(rng.random() for _ in range(12)) - 6.0


def net_direction(p: float, q: float) -> float:
    return p - q


def ambivalence(p: float, q: float) -> float:
    return p + q


def identity_example() -> tuple[float, float]:
    return net_direction(IDENTITY_P, IDENTITY_Q), ambivalence(IDENTITY_P, IDENTITY_Q)


def identities_hold() -> bool:
    d_value, h_value = identity_example()
    return (
        math.isclose(d_value, IDENTITY_D, abs_tol=FLOAT_TOL)
        and math.isclose(h_value, IDENTITY_H, abs_tol=FLOAT_TOL)
        and math.isclose(net_direction(0.4, 0.1), 0.3, abs_tol=FLOAT_TOL)
        and math.isclose(ambivalence(0.4, 0.1), 0.5, abs_tol=FLOAT_TOL)
    )


def stream_seed(seed: int, world: str, regime: str, split: str) -> int:
    split_bit = 0 if split == "train" else 1
    return (
        seed * 1_000_003
        + WORLD_INDEX[world] * 10_007
        + REGIME_INDEX[regime] * 1_009
        + split_bit * 97
        + 17
    )


def choose_w_h(p: float, q: float) -> int:
    h_value = ambivalence(p, q)
    d_value = net_direction(p, q)
    if h_value >= W_H_THRESHOLD:
        return FREEZE
    if d_value >= W_H_D_THRESHOLD:
        return APPROACH
    if d_value <= -W_H_D_THRESHOLD:
        return AVOID
    return FREEZE


def choose_w_d(p: float, q: float) -> int:
    d_value = net_direction(p, q)
    if d_value >= W_D_THRESHOLD:
        return APPROACH
    if d_value <= -W_D_THRESHOLD:
        return AVOID
    return FREEZE


def choose_w_ctx(context: int) -> int:
    mapping = (APPROACH, AVOID, FREEZE, APPROACH)
    return mapping[context]


def world_choice(world: str, latent: LatentState) -> int:
    if world == "W_H":
        return choose_w_h(latent.p, latent.q)
    if world == "W_D":
        return choose_w_d(latent.p, latent.q)
    if world == "W_ctx":
        return choose_w_ctx(latent.context)
    raise ValueError(f"unknown world {world}")


def draw_latent(rng: random.Random, world: str) -> LatentState:
    context = rng.randrange(N_CONTEXTS)
    if rng.random() < AMBIVALENCE_MIX:
        p = AMBIVALENCE_LOW + (1.0 - AMBIVALENCE_LOW) * rng.random()
        q = AMBIVALENCE_LOW + (1.0 - AMBIVALENCE_LOW) * rng.random()
    else:
        p = rng.random()
        q = rng.random()
    d_latent = rng.random()
    u_latent = rng.uniform(-1.0, 1.0)
    v_latent = clip(0.35 * (p - q) + 0.65 * rng.uniform(-1.0, 1.0), -1.0, 1.0)
    a_latent = clip(0.30 * 0.5 * (p + q) + 0.70 * rng.random(), 0.0, 1.0)
    latent = LatentState(
        v=v_latent,
        a=a_latent,
        p=p,
        q=q,
        d=d_latent,
        u=u_latent,
        context=context,
        choice=0,
    )
    return latent._replace(choice=world_choice(world, latent))


def observe_channel(
    rng: random.Random, latent_value: float, low: float, high: float, u_latent: float
) -> float:
    noise = OBS_NOISE_SCALE * irwin_hall(rng) + 0.02 * u_latent
    return clip(latent_value + noise, low, high)


def missing_probability(regime: str, q_latent: float) -> float:
    if regime == "mcar":
        return MCAR_RATE
    if regime == "mnar":
        return clip(MNAR_BASE + MNAR_Q_SLOPE * q_latent, 0.0, 0.95)
    raise ValueError(f"unknown regime {regime}")


def make_observation(
    rng: random.Random,
    latent: LatentState,
    world: str,
    regime: str,
    seed: int,
    index: int,
    split: str,
) -> Observation:
    v_obs = observe_channel(rng, latent.v, -1.0, 1.0, latent.u)
    a_obs = observe_channel(rng, latent.a, 0.0, 1.0, latent.u)
    p_obs = observe_channel(rng, latent.p, 0.0, 1.0, latent.u)
    q_obs = observe_channel(rng, latent.q, 0.0, 1.0, latent.u)
    d_obs = observe_channel(rng, latent.d, 0.0, 1.0, latent.u)
    miss_p = missing_probability(regime, latent.q)
    miss_v = rng.random() < miss_p
    miss_a = rng.random() < miss_p
    miss_p_flag = rng.random() < miss_p
    miss_q = rng.random() < miss_p
    miss_d = rng.random() < miss_p
    return Observation(
        context=latent.context,
        v=None if miss_v else v_obs,
        a=None if miss_a else a_obs,
        p=None if miss_p_flag else p_obs,
        q=None if miss_q else q_obs,
        d=None if miss_d else d_obs,
        miss_v=miss_v,
        miss_a=miss_a,
        miss_p=miss_p_flag,
        miss_q=miss_q,
        miss_d=miss_d,
        choice=latent.choice,
        world=world,
        regime=regime,
        seed=seed,
        trial_index=index,
        split=split,
    )


def generate_split(
    world: str, regime: str, seed: int, split: str, n_rows: int
) -> list[Observation]:
    rng = random.Random(stream_seed(seed, world, regime, split))
    rows: list[Observation] = []
    for index in range(n_rows):
        latent = draw_latent(rng, world)
        rows.append(make_observation(rng, latent, world, regime, seed, index, split))
    return rows


def generate_latents(
    world: str, regime: str, seed: int, split: str, n_rows: int
) -> list[LatentState]:
    """Replay the latent stream that produced a split. Used only by the oracle."""

    rng = random.Random(stream_seed(seed, world, regime, split))
    latents: list[LatentState] = []
    for _index in range(n_rows):
        latent = draw_latent(rng, world)
        # Consume the same observation draws so the RNG stays aligned if reused.
        observe_channel(rng, latent.v, -1.0, 1.0, latent.u)
        observe_channel(rng, latent.a, 0.0, 1.0, latent.u)
        observe_channel(rng, latent.p, 0.0, 1.0, latent.u)
        observe_channel(rng, latent.q, 0.0, 1.0, latent.u)
        observe_channel(rng, latent.d, 0.0, 1.0, latent.u)
        for _channel in CHANNELS:
            rng.random()
        latents.append(latent)
    return latents


def oracle_choice(world: str, latent: LatentState) -> int:
    return world_choice(world, latent)


def shuffle_push_pull(rows: list[Observation], shuffle_seed: int) -> list[Observation]:
    """Permute observed (P, Q) pairs and their missingness as a block.

    Context, v, a, d, and the choice stay on the original row. The
    association between (P, Q) and the choice is destroyed. Marginals of
    (P, Q) and of the missingness of P and Q are preserved.
    """

    rng = random.Random(shuffle_seed)
    pairs = [(row.p, row.q, row.miss_p, row.miss_q) for row in rows]
    rng.shuffle(pairs)
    shuffled: list[Observation] = []
    for row, (p_value, q_value, miss_p, miss_q) in zip(rows, pairs):
        shuffled.append(row._replace(p=p_value, q=q_value, miss_p=miss_p, miss_q=miss_q))
    return shuffled


def shuffle_seed_for(world: str, regime: str, seed: int, split: str) -> int:
    split_bit = 0 if split == "train" else 1
    return (
        int(CONFIG["shuffle_seed_base"])
        + WORLD_INDEX[world] * 17
        + REGIME_INDEX[regime] * 3
        + split_bit
        + seed * 13
    )
