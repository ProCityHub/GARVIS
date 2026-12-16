"""Read filed episodes without writing them.

Chain order, hash checks, and the freeze check come from ``EpisodeFiler``
and ``assess_records``. This module does not recompute a chain digest and
does not apply an RSI update.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from garvis.episodes.filer import EpisodeFiler, EpisodeOrderError
from garvis.episodes.rsi_verification import assess_records
from garvis.raw_observation import positive_domain_c

_SOURCE = "research.prediction_error_curve"
_SOURCE_TIME = "filed"
_SCALE = "dimensionless"


@dataclass(frozen=True)
class Observation:
    """One cycle in checkpoint order.

    ``frozen`` and ``measured`` are null when the episode is excluded or has
    no positive-domain score. A null score is not stored as ``0.0``.
    """

    t: int
    cycle_id: str
    frozen: dict[str, float] | None
    measured: dict[str, float] | None
    lane: str | None
    exclusion_reason: str | None
    predict_frozen_before_act: bool
    saw_raw_post: bool

    def as_tuple(
        self,
    ) -> tuple[int, dict[str, float] | None, dict[str, float] | None, str | None, str | None]:
        """Return ``(t, frozen, measured, lane, exclusion_reason)``."""

        return (self.t, self.frozen, self.measured, self.lane, self.exclusion_reason)


def open_filer(root: Path) -> EpisodeFiler:
    """Open an existing episode directory.

    ``EpisodeFiler`` creates a missing directory. Reading a path that is not
    already a directory is refused so a typo cannot start a new filer.
    """

    path = Path(root)
    if not path.is_dir():
        raise FileNotFoundError(f"episode directory does not exist: {path}")
    return EpisodeFiler(path)


def cycle_ids(filer: EpisodeFiler) -> list[str]:
    """Checkpoint order of first appearance. That order is chain position."""

    ordered: list[str] = []
    seen: set[str] = set()
    for row in filer._checkpoints():
        if not isinstance(row, Mapping):
            continue
        cycle_id = row.get("cycle_id")
        if isinstance(cycle_id, str) and cycle_id not in seen:
            seen.add(cycle_id)
            ordered.append(cycle_id)
    return ordered


def iter_observations(filer: EpisodeFiler) -> Iterator[Observation]:
    """Yield one observation per committed cycle, in chain position."""

    seen_nonces: set[str] = set()
    for position, cycle_id in enumerate(cycle_ids(filer), start=1):
        yield _observe(filer, cycle_id, position, seen_nonces)


def _observe(
    filer: EpisodeFiler,
    cycle_id: str,
    position: int,
    seen_nonces: set[str],
) -> Observation:
    try:
        records = filer.replay(cycle_id)
    except EpisodeOrderError as exc:
        reason = "replayed" if "replay hash mismatch" in str(exc) else "broken_chain"
        return _excluded(position, cycle_id, reason)
    except ValueError:
        return _excluded(position, cycle_id, "broken_chain")
    try:
        filer.validate_chain(cycle_id)
    except EpisodeOrderError as exc:
        return _excluded(position, cycle_id, _classify_chain(records, exc))
    try:
        assessment = assess_records(records)
    except OverflowError:
        return _excluded(position, cycle_id, "undefined_c")
    nonce = assessment.episode_nonce
    if isinstance(nonce, str) and nonce in seen_nonces:
        return _excluded(position, cycle_id, "replayed")
    if isinstance(nonce, str):
        seen_nonces.add(nonce)
    predict = _first(records, "PREDICT")
    if predict is not None and predict.get("sha256_basis") != "body":
        return _excluded(position, cycle_id, "unbound_predict")
    if assessment.reason == "incomplete":
        if _first(records, "PREDICT") is None:
            return _excluded(position, cycle_id, "missing_frozen_predict")
        return _excluded(position, cycle_id, "incomplete")
    if assessment.reason == "predict_not_frozen" or not assessment.predict_frozen_before_act:
        return _excluded(position, cycle_id, "missing_frozen_predict")
    frozen, measured = _values(records)
    saw_raw_post = _saw_raw_post(records)
    if assessment.kind == "MODEL_ONLY":
        return Observation(
            t=position,
            cycle_id=cycle_id,
            frozen=frozen,
            measured=measured,
            lane="MODEL_ONLY",
            exclusion_reason=None,
            predict_frozen_before_act=True,
            saw_raw_post=saw_raw_post,
        )
    if assessment.reason == "undefined_c" or frozen is None or measured is None:
        return _excluded(position, cycle_id, "undefined_c", saw_raw_post=saw_raw_post)
    return Observation(
        t=position,
        cycle_id=cycle_id,
        frozen=frozen,
        measured=measured,
        lane="EMPIRICAL",
        exclusion_reason=None,
        predict_frozen_before_act=True,
        saw_raw_post=saw_raw_post,
    )


def _excluded(
    position: int,
    cycle_id: str,
    reason: str,
    *,
    saw_raw_post: bool = False,
) -> Observation:
    return Observation(
        t=position,
        cycle_id=cycle_id,
        frozen=None,
        measured=None,
        lane=None,
        exclusion_reason=reason,
        predict_frozen_before_act=False,
        saw_raw_post=saw_raw_post,
    )


def _classify_chain(records: list[dict[str, Any]], exc: EpisodeOrderError) -> str:
    """Split the filer's chain error without recomputing the chain digest.

    A previous-hash that does not land on the prior record is stale. A
    replay hash mismatch is a replay. Any other filer rejection is a broken
    chain. The digest itself is left to ``validate_chain``.
    """

    text = str(exc)
    if "replay hash mismatch" in text:
        return "replayed"
    if "nonce" in text:
        return "broken_chain"
    previous = ""
    for record in records:
        if record.get("prev_sha256") != previous:
            return "stale"
        digest = record.get("sha256")
        if not isinstance(digest, str) or not digest:
            return "broken_chain"
        previous = digest
    return "broken_chain"


def _values(
    records: list[dict[str, Any]],
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    predict = _first(records, "PREDICT")
    post = _first(records, "RAW_POST")
    if predict is None or post is None:
        return None, None
    frozen_axes = _frozen_axes(_body(predict))
    measured_axes = _measured_axes(_body(post))
    if frozen_axes is None or measured_axes is None:
        return None, None
    frozen_c = positive_domain_c(
        *frozen_axes,
        source=_SOURCE,
        source_time=_SOURCE_TIME,
        scale=_SCALE,
    )
    measured_c = positive_domain_c(
        *measured_axes,
        source=_SOURCE,
        source_time=_SOURCE_TIME,
        scale=_SCALE,
    )
    if frozen_c is None or measured_c is None:
        return None, None
    frozen = {"O": frozen_axes[0], "A": frozen_axes[1], "B": frozen_axes[2], "C": frozen_c}
    measured = {
        "O": measured_axes[0],
        "A": measured_axes[1],
        "B": measured_axes[2],
        "C": measured_c,
    }
    return frozen, measured


def _frozen_axes(body: Mapping[str, Any]) -> tuple[float, float, float] | None:
    learning = body.get("article_xix_learning")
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
        number = _positive_number(item.get("value"))
        if number is None:
            return None
        axes.append(number)
    return axes[0], axes[1], axes[2]


def _measured_axes(body: Mapping[str, Any]) -> tuple[float, float, float] | None:
    measured = body.get("measured_observation")
    if not isinstance(measured, Mapping):
        return None
    axes: list[float] = []
    for key in ("raw_o", "raw_a", "raw_b"):
        number = _positive_number(measured.get(key))
        if number is None:
            return None
        axes.append(number)
    return axes[0], axes[1], axes[2]


def _saw_raw_post(records: list[dict[str, Any]]) -> bool:
    predict = _first(records, "PREDICT")
    if predict is None:
        return False
    return _body(predict).get("saw_raw_post") is True


def _body(record: Mapping[str, Any]) -> Mapping[str, Any]:
    body = record.get("body")
    if isinstance(body, Mapping):
        return body
    return {}


def _first(records: list[dict[str, Any]], stage: str) -> dict[str, Any] | None:
    for record in records:
        if record.get("stage") == stage and not record.get("corrects"):
            return record
    return None


def _positive_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if number <= 0.0 or number != number or number in (float("inf"), float("-inf")):
        return None
    return number
