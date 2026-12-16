"""Seeded synthetic episodes in the filer's record shape.

The learning stream adds Gaussian noise whose scale is ``SIGMA0 / sqrt(t)``.
The non-learning stream uses the same noise with constant scale ``SIGMA0``.
Draws that leave the positive domain are rejected and redrawn. They are not
clipped to a floor and they are not stored as zero.

Canonical C is ``positive_domain_c``. This module does not retype that formula.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

from garvis.episodes.filer import EpisodeFiler
from garvis.raw_observation import positive_domain_c, raw_observation

SIGMA0 = 0.05
_REJECTION_CAP = 10_000
_SOURCE = "research.prediction_error_curve.simulate"
_WHEN = "synthetic"
_SCALE = "dimensionless"


class _Provenance(TypedDict):
    producing_component: str
    source: str
    source_time: str
    units: str


def _provenance() -> _Provenance:
    return {
        "producing_component": "research.prediction_error_curve",
        "source": _SOURCE,
        "source_time": _WHEN,
        "units": _SCALE,
    }


@dataclass(frozen=True)
class DrawnEpisode:
    """One synthetic cycle before it is written."""

    t: int
    measured_o: float
    measured_a: float
    measured_b: float
    frozen_o: float
    frozen_a: float
    frozen_b: float
    measured_c: float
    frozen_c: float


def error_sigma(t: int, *, learning: bool) -> float:
    """Noise scale at chain position ``t`` (1-based)."""

    if isinstance(t, bool) or not isinstance(t, int) or t < 1:
        raise ValueError("t must be a positive integer")
    if learning:
        return SIGMA0 / math.sqrt(t)
    return SIGMA0


def latent_axes(t: int) -> tuple[float, float, float]:
    """Positive observer, actor, and bridge path. The path is not a constant."""

    if isinstance(t, bool) or not isinstance(t, int) or t < 1:
        raise ValueError("t must be a positive integer")
    return (
        2.0 + 0.30 * math.sin(2.0 * math.pi * t / 7.0),
        3.0 + 0.25 * math.cos(2.0 * math.pi * t / 5.0),
        4.0 + 0.20 * math.sin(2.0 * math.pi * t / 11.0),
    )


def synthetic_stream(n: int, *, learning: bool, seed: int) -> list[DrawnEpisode]:
    """Draw ``n`` episodes. Axis noise is taken in observer, actor, bridge order."""

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    generator = np.random.default_rng(seed)
    episodes: list[DrawnEpisode] = []
    for t in range(1, n + 1):
        sigma = error_sigma(t, learning=learning)
        measured = latent_axes(t)
        frozen = (
            _positive_draw(generator, measured[0], sigma),
            _positive_draw(generator, measured[1], sigma),
            _positive_draw(generator, measured[2], sigma),
        )
        measured_c = _require_c(measured)
        frozen_c = _require_c(frozen)
        episodes.append(
            DrawnEpisode(
                t=t,
                measured_o=measured[0],
                measured_a=measured[1],
                measured_b=measured[2],
                frozen_o=frozen[0],
                frozen_a=frozen[1],
                frozen_b=frozen[2],
                measured_c=measured_c,
                frozen_c=frozen_c,
            )
        )
    return episodes


def copied_stream(n: int) -> list[DrawnEpisode]:
    """Predictions equal the measured axes. This stream is informationally leaky."""

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    episodes: list[DrawnEpisode] = []
    for t in range(1, n + 1):
        measured = latent_axes(t)
        coherence = _require_c(measured)
        episodes.append(
            DrawnEpisode(
                t=t,
                measured_o=measured[0],
                measured_a=measured[1],
                measured_b=measured[2],
                frozen_o=measured[0],
                frozen_a=measured[1],
                frozen_b=measured[2],
                measured_c=coherence,
                frozen_c=coherence,
            )
        )
    return episodes


def absolute_errors(episodes: Sequence[DrawnEpisode]) -> dict[str, list[float]]:
    """Absolute axis and C errors in chain order."""

    return {
        "O": [abs(episode.measured_o - episode.frozen_o) for episode in episodes],
        "A": [abs(episode.measured_a - episode.frozen_a) for episode in episodes],
        "B": [abs(episode.measured_b - episode.frozen_b) for episode in episodes],
        "C": [abs(episode.measured_c - episode.frozen_c) for episode in episodes],
    }


def write_episodes(
    root: Path,
    episodes: Sequence[DrawnEpisode],
    *,
    cycle_prefix: str,
    saw_raw_post: bool = False,
    model_only: int = 0,
) -> EpisodeFiler:
    """Append episodes through ``EpisodeFiler``. Model-only cycles follow them."""

    filer = EpisodeFiler(root)
    for episode in episodes:
        _commit_measured(
            filer,
            f"{cycle_prefix}-{episode.t:04d}",
            episode,
            saw_raw_post=saw_raw_post,
        )
    for index in range(model_only):
        _commit_model_only(filer, f"{cycle_prefix}-model-{index + 1:04d}")
    return filer


def _positive_draw(generator: np.random.Generator, mean: float, sigma: float) -> float:
    for _ in range(_REJECTION_CAP):
        value = float(generator.normal(loc=mean, scale=sigma))
        if math.isfinite(value) and value > 0.0:
            return value
    raise RuntimeError("positive-domain rejection cap exceeded")


def _require_c(axes: tuple[float, float, float]) -> float:
    coherence = positive_domain_c(*axes, source=_SOURCE, source_time=_WHEN, scale=_SCALE)
    if not isinstance(coherence, float):
        raise RuntimeError("synthetic axes left the positive domain")
    return coherence


def _measurement(value: float) -> dict[str, object]:
    return {
        "value": value,
        "definition": "synthetic",
        "scale": _SCALE,
        "source": _SOURCE,
        "observed_at": _WHEN,
    }


def _learning(episode: DrawnEpisode) -> dict[str, object]:
    return {
        "previous": 1.0,
        "measurements": {
            "observer": _measurement(episode.frozen_o),
            "actor": _measurement(episode.frozen_a),
            "bridge": _measurement(episode.frozen_b),
        },
        "coherence": episode.frozen_c,
    }


def _commit_measured(
    filer: EpisodeFiler,
    cycle_id: str,
    episode: DrawnEpisode,
    *,
    saw_raw_post: bool,
) -> None:
    common = _provenance()
    filer.append_raw_pre(cycle_id, body={"t": episode.t, "kind": "synthetic"}, **common)
    filer.append_predict(
        cycle_id,
        body={
            "article_xix_scope": "MEASUREMENT",
            "article_xix_learning": _learning(episode),
            "saw_raw_post": saw_raw_post,
        },
        **common,
    )
    filer.append_act(cycle_id, body={"kind": "synthetic"}, **common)
    filer.append_raw_post(
        cycle_id,
        body={
            "measured_observation": raw_observation(
                episode.measured_o,
                episode.measured_a,
                episode.measured_b,
                source=_SOURCE,
                source_time=_WHEN,
                units=_SCALE,
            )
        },
        **common,
    )
    filer.append_diff(cycle_id, body={"kind": "synthetic"}, **common)
    matched = _matched(episode)
    outcome = "VERIFIED" if matched else "FAILED"
    filer.append_verify(
        cycle_id,
        outcome=outcome,
        body={"outcome": outcome, "kind": "synthetic"},
        **common,
    )
    filer.append_learn(
        cycle_id,
        previous=1.0,
        coherence=episode.measured_c,
        claim="Synthetic control recorded a frozen prediction." if matched else None,
        memory_ref=f"synthetic#{cycle_id}",
        hold_reason=None if matched else "synthetic prediction did not match the measured axes",
        **common,
    )


def _commit_model_only(filer: EpisodeFiler, cycle_id: str) -> None:
    axes = (2.0, 3.0, 5.0)
    coherence = _require_c(axes)
    episode = DrawnEpisode(
        t=0,
        measured_o=axes[0],
        measured_a=axes[1],
        measured_b=axes[2],
        frozen_o=axes[0],
        frozen_a=axes[1],
        frozen_b=axes[2],
        measured_c=coherence,
        frozen_c=coherence,
    )
    common = _provenance()
    filer.append_raw_pre(cycle_id, body={"kind": "model_only"}, **common)
    filer.append_predict(
        cycle_id,
        body={
            "article_xix_scope": "MATHEMATICAL_MODEL",
            "article_xix_learning": _learning(episode),
            "saw_raw_post": False,
        },
        **common,
    )
    filer.append_act(cycle_id, body={"kind": "model_only"}, **common)
    filer.append_raw_post(cycle_id, body={"kind": "model_only"}, **common)
    filer.append_diff(cycle_id, body={"kind": "model_only"}, **common)
    filer.append_verify(
        cycle_id,
        outcome="AMBIGUOUS",
        body={"outcome": "AMBIGUOUS", "kind": "model_only"},
        **common,
    )
    filer.append_learn(
        cycle_id,
        previous=1.0,
        coherence=None,
        claim=None,
        memory_ref=f"synthetic#{cycle_id}",
        hold_reason="mathematical model; no measured post",
        **common,
    )


def _matched(episode: DrawnEpisode) -> bool:
    pairs = (
        (episode.measured_o, episode.frozen_o),
        (episode.measured_a, episode.frozen_a),
        (episode.measured_b, episode.frozen_b),
        (episode.measured_c, episode.frozen_c),
    )
    return all(math.isclose(left, right, rel_tol=1e-12, abs_tol=0.0) for left, right in pairs)
