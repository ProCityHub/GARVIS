"""Classify a filed episode before any committed RSI move.

EMPIRICAL means a measured RAW_POST was compared with the PREDICT record
whose hash was frozen before ACT. MODEL_ONLY means the only pass available
is the heartbeat's own mathematical self-check. This module does not apply
``rsi_transition`` and it does not read a caller-supplied verified flag.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence, TypedDict

from garvis.episodes.filer import EpisodeFiler, EpisodeOrderError
from garvis.raw_observation import positive_domain_c

EMPIRICAL = "EMPIRICAL"
MODEL_ONLY = "MODEL_ONLY"
REASON_MODEL_ONLY = "model_only"
REASON_UNDEFINED_C = "undefined_c"
REASON_PREDICT_NOT_FROZEN = "predict_not_frozen"
REASON_MEASURED_DISAGREES = "measured_post_disagrees"
REASON_CHAIN_BROKEN = "chain_broken"
REASON_INCOMPLETE = "incomplete"


class VerificationIdentity(TypedDict):
    predict_sha256: str | None
    predict_frozen_before_act: bool
    episode_nonce: str | None
    chain_intact: bool
    caller_claimed_verified: bool


@dataclass(frozen=True)
class RSIVerification:
    """One comparison of a frozen PREDICT with the measured RAW_POST.

    ``caller_claimed_verified`` is recorded when a caller said the cycle was
    verified. It is not an input to ``committed_advance_allowed``.
    """

    kind: str
    outcome: str
    predict_sha256: str | None
    predict_frozen_before_act: bool
    episode_nonce: str | None
    chain_intact: bool
    coherence: float | None
    reason: str
    caller_claimed_verified: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def committed_advance_allowed(record: RSIVerification) -> bool:
    """Return whether this record may move committed RSI.

    The caller-supplied verified flag is deliberately unread. A model-only
    pass, a broken chain, a PREDICT that was not frozen before ACT, and an
    undefined coherence all stay here.
    """

    return (
        record.kind == EMPIRICAL
        and record.outcome == "VERIFIED"
        and record.predict_frozen_before_act
        and record.chain_intact
        and record.coherence is not None
        and bool(record.episode_nonce)
        and bool(record.predict_sha256)
    )


def assess_episode(filer: EpisodeFiler, cycle_id: str) -> RSIVerification:
    """Replay one episode and classify it. A broken chain cannot verify."""

    try:
        records = filer.replay(cycle_id)
        filer.validate_chain(cycle_id)
    except EpisodeOrderError:
        return _rejected(REASON_CHAIN_BROKEN)
    return assess_records(records)


def assess_records(records: Sequence[Mapping[str, object]]) -> RSIVerification:
    """Classify records that have already passed the hash chain."""

    predict = _first(records, "PREDICT")
    act = _first(records, "ACT")
    raw_post = _first(records, "RAW_POST")
    if predict is None or act is None or raw_post is None:
        return _rejected(REASON_INCOMPLETE, records, chain_intact=True)
    predict_sha = _text(predict.get("sha256"))
    nonce = _text(predict.get("episode_nonce"))
    frozen = _predict_frozen_before_act(records, predict, act, predict_sha)
    predict_body = predict.get("body") if isinstance(predict.get("body"), Mapping) else {}
    post_body = raw_post.get("body") if isinstance(raw_post.get("body"), Mapping) else {}
    scope = _text(predict_body.get("article_xix_scope")) if isinstance(predict_body, Mapping) else None
    measured = post_body.get("measured_observation") if isinstance(post_body, Mapping) else None
    caller_flag = _caller_flag(predict_body, post_body)
    base: VerificationIdentity = {
        "predict_sha256": predict_sha,
        "predict_frozen_before_act": frozen,
        "episode_nonce": nonce,
        "chain_intact": True,
        "caller_claimed_verified": caller_flag,
    }
    if scope == "MATHEMATICAL_MODEL" or not isinstance(measured, Mapping):
        return RSIVerification(
            kind=MODEL_ONLY,
            outcome="AMBIGUOUS",
            coherence=None,
            reason=REASON_MODEL_ONLY,
            **base,
        )
    if not frozen or not predict_sha:
        return RSIVerification(
            kind=EMPIRICAL,
            outcome="AMBIGUOUS",
            coherence=None,
            reason=REASON_PREDICT_NOT_FROZEN,
            **base,
        )
    return _compare_measured(measured, predict_body if isinstance(predict_body, Mapping) else {}, base)


def _compare_measured(
    measured: Mapping[str, object],
    predict_body: Mapping[str, object],
    base: VerificationIdentity,
) -> RSIVerification:
    raw_o = measured.get("raw_o")
    raw_a = measured.get("raw_a")
    raw_b = measured.get("raw_b")
    measured_c = positive_domain_c(
        raw_o,
        raw_a,
        raw_b,
        source="episode.raw_post",
        source_time="unavailable",
        scale="dimensionless",
    )
    if measured_c is None:
        return RSIVerification(
            kind=EMPIRICAL,
            outcome="AMBIGUOUS",
            coherence=None,
            reason=REASON_UNDEFINED_C,
            **base,
        )
    frozen_axes = _frozen_axes(predict_body)
    frozen_c = _frozen_coherence(predict_body)
    axes_match = frozen_axes is not None and _axes_match((raw_o, raw_a, raw_b), frozen_axes)
    coherence_match = frozen_c is not None and math.isclose(
        measured_c, frozen_c, rel_tol=1e-12, abs_tol=0.0
    )
    if not axes_match or not coherence_match:
        return RSIVerification(
            kind=EMPIRICAL,
            outcome="FAILED",
            coherence=None,
            reason=REASON_MEASURED_DISAGREES,
            **base,
        )
    return RSIVerification(
        kind=EMPIRICAL,
        outcome="VERIFIED",
        coherence=measured_c,
        reason="measured_raw_post_matches_frozen_predict",
        **base,
    )


def _rejected(
    reason: str,
    records: Sequence[Mapping[str, object]] = (),
    *,
    chain_intact: bool = False,
) -> RSIVerification:
    predict = _first(records, "PREDICT") if records else None
    return RSIVerification(
        kind=MODEL_ONLY,
        outcome="AMBIGUOUS",
        predict_sha256=None if predict is None else _text(predict.get("sha256")),
        predict_frozen_before_act=False,
        episode_nonce=None if predict is None else _text(predict.get("episode_nonce")),
        chain_intact=chain_intact,
        coherence=None,
        reason=reason,
    )


def _predict_frozen_before_act(
    records: Sequence[Mapping[str, object]],
    predict: Mapping[str, object],
    act: Mapping[str, object],
    predict_sha: str | None,
) -> bool:
    if not predict_sha or predict.get("corrects"):
        return False
    try:
        predict_at = next(
            index
            for index, record in enumerate(records)
            if record is predict or record.get("record_id") == predict.get("record_id")
        )
        act_at = next(
            index
            for index, record in enumerate(records)
            if record is act or record.get("record_id") == act.get("record_id")
        )
    except StopIteration:
        return False
    if predict_at >= act_at:
        return False
    references = act.get("references")
    if not isinstance(references, list):
        return False
    return f"predict_sha256:{predict_sha}" in references


def _frozen_axes(predict_body: Mapping[str, object]) -> tuple[float, float, float] | None:
    learning = predict_body.get("article_xix_learning")
    if not isinstance(learning, Mapping):
        return None
    measurements = learning.get("measurements")
    if not isinstance(measurements, Mapping):
        return None
    axes: list[float] = []
    for key in ("observer", "actor", "bridge"):
        item = measurements.get(key)
        if not isinstance(item, Mapping):
            return None
        number = _finite(item.get("value"))
        if number is None:
            return None
        axes.append(number)
    return axes[0], axes[1], axes[2]


def _frozen_coherence(predict_body: Mapping[str, object]) -> float | None:
    learning = predict_body.get("article_xix_learning")
    if not isinstance(learning, Mapping):
        return None
    return _finite(learning.get("coherence"))


def _axes_match(measured: tuple[object, object, object], frozen: tuple[float, float, float]) -> bool:
    for raw, expected in zip(measured, frozen, strict=True):
        number = _finite(raw)
        if number is None or not math.isclose(number, expected, rel_tol=1e-12, abs_tol=0.0):
            return False
    return True


def _caller_flag(predict_body: object, post_body: object) -> bool:
    for body in (predict_body, post_body):
        if isinstance(body, Mapping) and body.get("verified") is True:
            return True
        if isinstance(body, Mapping):
            learning = body.get("article_xix_learning")
            if isinstance(learning, Mapping) and learning.get("verified") is True:
                return True
    return False


def _first(records: Sequence[Mapping[str, object]], stage: str) -> Mapping[str, object] | None:
    for record in records:
        if record.get("stage") == stage and not record.get("corrects"):
            return record
    return None


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number
