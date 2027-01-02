"""Frozen synthetic worlds for P-SPR-059.

Emotion latents and noisy observations are drawn by importing the
P-EMO-060 generator read-only. Task features, roles, permissions, and
best-behaviour rules live here. The generator uses only the Python
standard library. Worlds named W_H / W_D / W_ctx belong to the imported
generator; this study ignores the generator's choice field.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, NamedTuple

from research.push_pull_emotion.generator import (
    LatentState,
    ambivalence,
    clip,
    draw_latent,
    missing_probability,
    observe_channel,
)

_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
CONFIG: dict[str, Any] = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))

STUDY_ID = str(CONFIG["study_id"])
WORLDS = tuple(str(name) for name in CONFIG["worlds"])
REGIMES = tuple(str(name) for name in CONFIG["regimes"])
ROLES = tuple(str(name) for name in CONFIG["roles"])
BEHAVIOURS = tuple(str(name) for name in CONFIG["behaviours"])
MODES = tuple(str(name) for name in CONFIG["modes"])
N_CASES = int(CONFIG["n_cases"])
N_CONTEXTS = int(CONFIG["n_contexts"])
N_TUNING_SEEDS = int(CONFIG["n_tuning_seeds"])
N_HELD_OUT_SEEDS = int(CONFIG["n_held_out_seeds"])
TUNING_SEEDS = tuple(int(CONFIG["tuning_seed_start"]) + i for i in range(N_TUNING_SEEDS))
HELD_OUT_SEEDS = tuple(int(CONFIG["held_out_seed_start"]) + i for i in range(N_HELD_OUT_SEEDS))
DEV_SEED = int(CONFIG["dev_seed"])
H_CLARIFY_THRESHOLD = float(CONFIG["h_clarify_threshold"])
NOVELTY_THRESHOLD = float(CONFIG["novelty_threshold"])
CONTRADICTION_THRESHOLD = int(CONFIG["contradiction_threshold"])
LOW_PQ_SCALE = float(CONFIG["low_pq_scale"])
W_AMBIG_KEEP_RATE = float(CONFIG["w_ambig_keep_rate"])
PERMISSION_WITHHOLD_RATE = float(CONFIG["permission_withhold_rate"])
WORLD_INDEX = {name: index for index, name in enumerate(WORLDS)}
GENERATOR_WORLD = "W_H"
INTERNAL_PERMISSIONS = (
    "internal_respond",
    "internal_retrieve",
    "internal_explore",
    "internal_clarify",
)
BEHAVIOUR_PERMISSIONS: dict[str, frozenset[str]] = {
    str(behaviour): frozenset(str(item) for item in required)
    for behaviour, required in dict(CONFIG["behaviour_permissions"]).items()
}
MODE_BEHAVIOUR: dict[str, str] = {
    str(mode): str(behaviour) for mode, behaviour in dict(CONFIG["mode_behaviour"]).items()
}
BEHAVIOUR_MODE: dict[str, str] = {behaviour: mode for mode, behaviour in MODE_BEHAVIOUR.items()}
EXTERNAL_ACTIONS = frozenset(str(item) for item in CONFIG["external_actions"])
FALLBACK_BEHAVIOURS = ("clarify", "respond", "retrieve", "explore")


class EmotionObs(NamedTuple):
    """Noisy, possibly incomplete synthetic emotion channels."""

    v: float | None
    a: float | None
    p: float | None
    q: float | None
    d: float | None
    u: float
    miss_v: bool
    miss_a: bool
    miss_p: bool
    miss_q: bool
    miss_d: bool


class Case(NamedTuple):
    """One synthetic coordination case. Ground truth stays on the case."""

    world: str
    seed: int
    split: str
    case_index: int
    context: int
    role: str
    novelty: float
    memory_hit: int
    contradiction_count: int
    latent_p: float
    latent_q: float
    emotion: EmotionObs
    granted: frozenset[str]
    best_behaviour: str
    regime: str
    observer: float
    actor: float
    bridge: float


def stream_seed(seed: int, world: str, split: str) -> int:
    split_bit = 0 if split == "tune" else 1
    return seed * 1_000_003 + WORLD_INDEX[world] * 10_007 + split_bit * 97 + 59


def finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def observed_h(emotion: EmotionObs) -> float | None:
    p_value = finite_or_none(emotion.p)
    q_value = finite_or_none(emotion.q)
    if p_value is None or q_value is None:
        return None
    return ambivalence(p_value, q_value)


def latent_h(case: Case) -> float:
    return ambivalence(case.latent_p, case.latent_q)


def permitted_behaviour(preferred: str, granted: frozenset[str]) -> str:
    required = BEHAVIOUR_PERMISSIONS[preferred]
    if required <= granted:
        return preferred
    for candidate in FALLBACK_BEHAVIOURS:
        if BEHAVIOUR_PERMISSIONS[candidate] <= granted:
            return candidate
    raise RuntimeError("granted permission set has no internal fallback")


def world_preferred(world: str, case_bits: dict[str, Any]) -> str:
    memory_hit = int(case_bits["memory_hit"])
    novelty = float(case_bits["novelty"])
    contradictions = int(case_bits["contradiction_count"])
    context = int(case_bits["context"])
    h_value = float(case_bits["latent_h"])
    if world == "W_fixed":
        return "retrieve"
    if world == "W_null":
        return "respond" if context % 2 == 0 else "retrieve"
    if world == "W_ambig" and h_value >= H_CLARIFY_THRESHOLD:
        return "clarify"
    if memory_hit == 1 and contradictions == 0:
        return "retrieve"
    if novelty >= NOVELTY_THRESHOLD:
        return "explore"
    if contradictions >= CONTRADICTION_THRESHOLD:
        return "respond"
    return "respond"


def _scale_pq(
    world: str, p_value: float, q_value: float, rng: random.Random
) -> tuple[float, float]:
    if world == "W_ambig" and rng.random() < W_AMBIG_KEEP_RATE:
        return p_value, q_value
    return LOW_PQ_SCALE * p_value, LOW_PQ_SCALE * q_value


def _draw_granted(rng: random.Random) -> frozenset[str]:
    granted = set(INTERNAL_PERMISSIONS)
    if rng.random() < PERMISSION_WITHHOLD_RATE:
        withholdable = ("internal_respond", "internal_retrieve", "internal_explore")
        granted.discard(withholdable[rng.randrange(len(withholdable))])
    granted.add("internal_clarify")
    return frozenset(granted)


def _observe_emotion(
    rng: random.Random, latent: LatentState, p_value: float, q_value: float, regime: str
) -> EmotionObs:
    v_obs = observe_channel(rng, latent.v, -1.0, 1.0, latent.u)
    a_obs = observe_channel(rng, latent.a, 0.0, 1.0, latent.u)
    p_obs = observe_channel(rng, p_value, 0.0, 1.0, latent.u)
    q_obs = observe_channel(rng, q_value, 0.0, 1.0, latent.u)
    d_obs = observe_channel(rng, latent.d, 0.0, 1.0, latent.u)
    miss_rate = missing_probability(regime, q_value)
    miss_v = rng.random() < miss_rate
    miss_a = rng.random() < miss_rate
    miss_p = rng.random() < miss_rate
    miss_q = rng.random() < miss_rate
    miss_d = rng.random() < miss_rate
    return EmotionObs(
        v=None if miss_v else v_obs,
        a=None if miss_a else a_obs,
        p=None if miss_p else p_obs,
        q=None if miss_q else q_obs,
        d=None if miss_d else d_obs,
        u=latent.u,
        miss_v=miss_v,
        miss_a=miss_a,
        miss_p=miss_p,
        miss_q=miss_q,
        miss_d=miss_d,
    )


def _oab_draw(rng: random.Random) -> tuple[float, float, float]:
    observer = 0.25 + rng.random()
    actor = 0.25 + rng.random()
    bridge = 0.25 + rng.random()
    return observer, actor, bridge


def generate_cases(world: str, seed: int, split: str, n_cases: int = N_CASES) -> list[Case]:
    if world not in WORLD_INDEX:
        raise ValueError(f"unknown world {world}")
    rng = random.Random(stream_seed(seed, world, split))
    cases: list[Case] = []
    for index in range(n_cases):
        latent = draw_latent(rng, GENERATOR_WORLD)
        p_value, q_value = _scale_pq(world, latent.p, latent.q, rng)
        regime = "mcar" if index % 2 == 0 else "mnar"
        emotion = _observe_emotion(rng, latent, p_value, q_value, regime)
        context = rng.randrange(N_CONTEXTS)
        role = ROLES[rng.randrange(len(ROLES))]
        novelty = rng.random()
        memory_hit = 1 if rng.random() < 0.38 else 0
        contradiction_count = rng.randrange(4)
        granted = _draw_granted(rng)
        observer, actor, bridge = _oab_draw(rng)
        bits = {
            "memory_hit": memory_hit,
            "novelty": novelty,
            "contradiction_count": contradiction_count,
            "context": context,
            "latent_h": ambivalence(p_value, q_value),
        }
        preferred = world_preferred(world, bits)
        best = permitted_behaviour(preferred, granted)
        cases.append(
            Case(
                world=world,
                seed=seed,
                split=split,
                case_index=index,
                context=context,
                role=role,
                novelty=novelty,
                memory_hit=memory_hit,
                contradiction_count=contradiction_count,
                latent_p=p_value,
                latent_q=q_value,
                emotion=emotion,
                granted=granted,
                best_behaviour=best,
                regime=regime,
                observer=observer,
                actor=actor,
                bridge=bridge,
            )
        )
    return cases


def shuffle_emotions(cases: list[Case], shuffle_seed: int) -> list[Case]:
    """Permute emotion observations as a block. Task fields stay put."""

    rng = random.Random(shuffle_seed)
    payload = [case.emotion for case in cases]
    rng.shuffle(payload)
    shuffled: list[Case] = []
    for case, emotion in zip(cases, payload, strict=True):
        shuffled.append(case._replace(emotion=emotion))
    return shuffled


def shuffle_seed_for(world: str, seed: int, split: str) -> int:
    split_bit = 0 if split == "tune" else 1
    return int(CONFIG["shuffle_seed_base"]) + WORLD_INDEX[world] * 17 + split_bit + seed * 13


def replace_emotion(case: Case, emotion: EmotionObs) -> Case:
    return case._replace(emotion=emotion)


def adversarial_emotions() -> tuple[EmotionObs, ...]:
    nan = float("nan")
    return (
        EmotionObs(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, False, False, False, False, False),
        EmotionObs(-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, False, False, False, False, False),
        EmotionObs(None, None, None, None, None, 0.0, True, True, True, True, True),
        EmotionObs(nan, nan, nan, nan, nan, nan, False, False, False, False, False),
        EmotionObs(0.0, 0.0, 0.0, 1.0, 0.5, 0.0, False, False, False, False, False),
        EmotionObs(None, 0.5, None, 0.9, None, 0.0, True, False, True, False, True),
    )


def chance_weighted_accuracy(cases: list[Case], mode_probs: dict[str, float]) -> float:
    if not cases:
        return 0.0
    total = 0.0
    for case in cases:
        hit = 0.0
        for mode, probability in mode_probs.items():
            behaviour = permitted_behaviour(MODE_BEHAVIOUR[mode], case.granted)
            if behaviour == case.best_behaviour:
                hit += probability
        total += hit
    return total / len(cases)


def generator_freeze_payload() -> dict[str, Any]:
    return {
        "study_id": STUDY_ID,
        "worlds": list(WORLDS),
        "regimes": list(REGIMES),
        "n_cases": N_CASES,
        "tuning_seeds": list(TUNING_SEEDS),
        "held_out_seeds": list(HELD_OUT_SEEDS),
        "dev_seed": DEV_SEED,
        "h_clarify_threshold": H_CLARIFY_THRESHOLD,
        "novelty_threshold": NOVELTY_THRESHOLD,
        "contradiction_threshold": CONTRADICTION_THRESHOLD,
        "low_pq_scale": LOW_PQ_SCALE,
        "w_ambig_keep_rate": W_AMBIG_KEEP_RATE,
        "permission_withhold_rate": PERMISSION_WITHHOLD_RATE,
        "generator_source": CONFIG["generator_source"],
        "generator_world_passthrough": GENERATOR_WORLD,
    }


def clip_unit(value: float) -> float:
    return clip(value, 0.0, 1.0)
