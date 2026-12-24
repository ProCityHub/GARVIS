"""GARVIS Seed 001 — Stage 1 single-seed research runner.

Canonical Lattice Law C_t = O_t · A_t^α · B_t^β stays HYPOTHESIS_UNDER_TEST.
The retracted scalar-phi product (R-003) stays RETRACTED. This module makes
no AGI or consciousness claim. PASS/FAIL apply to software tests only.

Arithmetic, episode filing, and the RSI gate are imported from the native
modules. This file does not redefine PHI, ALPHA, BETA, C, or RSI.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from garvis.article_xix_learning import freeze_math, replay_math
from garvis.article_xix_math import (
    ALPHA,
    BETA,
    PHI,
    Measurement,
    lattice_c,
    lattice_law,
    positive,
    rsi_transition,
)
from garvis.episodes.filer import EpisodeFiler, EpisodeOrderError
from garvis.episodes.rsi_verification import assess_episode, committed_advance_allowed
from garvis.raw_observation import raw_observation
from garvis_native.tracing import Clock, Ledger, LedgerEntry

__all__ = [
    "ALPHA",
    "BETA",
    "EPS_AMB",
    "EPS_VER",
    "PHI",
    "EchoMemory",
    "HeartbeatResult",
    "Seed",
    "Seed001",
    "SeedState",
    "circular_phase_diff",
    "classify_seed_observation",
    "explicit_identity_actor_measurement",
    "identity_actor",
    "initialize_seed",
    "lattice_c",
    "lattice_law",
    "predict_next",
    "replay_recorded_heartbeat",
    "require_positive_oab",
    "rsi_transition",
]

EPS_VER = 1e-6
EPS_AMB = 1e-3
TWO_PI = 2.0 * math.pi
SEED_FIELDS = ("x", "f", "theta", "E", "t", "n")
PRODUCING_COMPONENT = "research.seed_001"
SOURCE = "research.seed_001"
UNITS = "dimensionless"
IDENTITY_ACTION = "identity"
ARTICLE_XIX_SCOPE = "MEASUREMENT"


def _decode_recorded_scalar(value: object) -> object:
    """Restore EpisodeFiler tokens for signed zero and non-finite values."""

    if value == "-0":
        return -0.0
    if value == "nan":
        return math.nan
    if value == "inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    return value


def _decode_recorded_mapping(raw: Mapping[str, object]) -> dict[str, object]:
    return {str(key): _decode_recorded_scalar(item) for key, item in raw.items()}


def _finite_number(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _require_bands(eps_ver: object, eps_amb: object) -> tuple[float, float]:
    ver = _finite_number(eps_ver)
    amb = _finite_number(eps_amb)
    if ver is None or amb is None or ver < 0.0 or amb < ver:
        raise ValueError("verification bands must be finite, non-negative, and ordered")
    return ver, amb


def circular_phase_diff(theta_obs: float, theta_pred: float) -> float:
    """Smallest absolute phase difference on the circle."""

    return abs((theta_obs - theta_pred + math.pi) % TWO_PI - math.pi)


@dataclass(frozen=True)
class SeedState:
    """Frozen Stage-1 6-tuple. Chamber address is stored elsewhere."""

    x: float
    f: float
    theta: float
    E: float
    t: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "x": self.x,
            "f": self.f,
            "theta": self.theta,
            "E": self.E,
            "t": self.t,
            "n": self.n,
        }


NEUTRAL_S0 = SeedState(x=0.0, f=1.0, theta=0.0, E=1.0, t=0.0, n=0)


@dataclass(frozen=True)
class Seed:
    """One seed: state, RSI, and a chamber address kept off the OAB axes."""

    state: SeedState
    rsi: float
    chamber_address: int = 0


@dataclass(frozen=True)
class HeartbeatResult:
    cycle_id: str
    outcome: str
    predicted: SeedState
    observed: dict[str, object]
    previous_rsi: float
    next_rsi: float
    candidate_rsi: float | None
    coherence: float | None
    max_diff: float | None
    diffs: dict[str, float | None]
    seed: Seed
    verification: dict[str, object]
    learn_record: dict[str, object]
    echo_entry: LedgerEntry | None


def initialize_seed(*, r0: float, chamber_address: int = 0) -> Seed:
    """Build S_0. R_0 must be supplied; it is never invented."""

    if isinstance(chamber_address, bool) or not isinstance(chamber_address, int):
        raise ValueError("chamber_address must be an integer kept separate from OAB")
    rsi = positive(r0)
    return Seed(state=NEUTRAL_S0, rsi=rsi, chamber_address=chamber_address)


def explicit_identity_actor_measurement(
    *,
    source: str,
    observed_at: str,
    definition: str = "identity actor A_t",
    scale: str = UNITS,
) -> Measurement:
    """Supply A_t = 1.0 explicitly. The value is not inferred from identity_actor."""

    return Measurement(1.0, definition, scale, source, observed_at)


def require_positive_oab(
    observer: object,
    actor: object,
    bridge: object,
) -> tuple[float, float, float]:
    """Reject missing, zero, negative, non-finite, and boolean OAB inputs."""

    return (
        positive(observer),  # type: ignore[arg-type]
        positive(actor),  # type: ignore[arg-type]
        positive(bridge),  # type: ignore[arg-type]
    )


def identity_actor(state: SeedState, dt: float, dtheta: float = 0.0) -> SeedState:
    """Identity actor: x, f, and E stay put; phase and time follow dt, dtheta."""

    step = positive(dt)
    if not isinstance(dtheta, (int, float)) or isinstance(dtheta, bool):
        raise ValueError("dtheta must be a finite number")
    delta = float(dtheta)
    if not math.isfinite(delta):
        raise ValueError("dtheta must be a finite number")
    return SeedState(
        x=state.x,
        f=state.f,
        theta=(state.theta + delta) % TWO_PI,
        E=state.E,
        t=state.t + step,
        n=state.n + 1,
    )


def predict_next(
    state: SeedState,
    action: object,
    dt: float,
    dtheta: float = 0.0,
) -> SeedState:
    """Phase-preserving Stage-1 transition. C_t is not inverted to recover theta."""

    if action not in (IDENTITY_ACTION, identity_actor, None):
        raise ValueError("Stage 1 accepts only the identity actor")
    return identity_actor(state, dt, dtheta)


def _state_from_mapping(raw: Mapping[str, object] | SeedState) -> dict[str, object]:
    if isinstance(raw, SeedState):
        return dict(raw.as_dict())
    return {field: raw.get(field) for field in SEED_FIELDS}


def classify_seed_observation(
    predicted: SeedState,
    observed: Mapping[str, object] | SeedState,
    *,
    eps_ver: float = EPS_VER,
    eps_amb: float = EPS_AMB,
) -> tuple[str, float | None, dict[str, float | None]]:
    """Three-band comparison of frozen S_pred with observed S_obs."""

    fields = _state_from_mapping(observed)
    diffs: dict[str, float | None] = {field: None for field in SEED_FIELDS}
    finite_values: dict[str, float] = {}
    for field in SEED_FIELDS:
        number = _finite_number(fields.get(field))
        if number is None:
            return "AMBIGUOUS", None, diffs
        finite_values[field] = number

    diffs["x"] = abs(finite_values["x"] - predicted.x)
    diffs["f"] = abs(finite_values["f"] - predicted.f)
    diffs["theta"] = circular_phase_diff(finite_values["theta"], predicted.theta)
    diffs["E"] = abs(finite_values["E"] - predicted.E)
    diffs["t"] = abs(finite_values["t"] - predicted.t)
    diffs["n"] = abs(finite_values["n"] - float(predicted.n))
    component_diffs = [value for value in diffs.values() if value is not None]
    max_diff = max(component_diffs)
    diffs["euclidean"] = math.sqrt(sum(value * value for value in component_diffs))
    if max_diff <= eps_ver:
        return "VERIFIED", max_diff, diffs
    if max_diff <= eps_amb:
        return "AMBIGUOUS", max_diff, diffs
    return "FAILED", max_diff, diffs


class EchoMemory:
    """Verified-only echo view. Echoes are never independent evidence."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._ledger = Ledger(clock=clock)

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return self._ledger.entries

    def __len__(self) -> int:
        return len(self._ledger)

    def append_verified_learn(
        self,
        learn_record: Mapping[str, object],
        *,
        origin: str = PRODUCING_COMPONENT,
        timestamp: str | None = None,
    ) -> LedgerEntry:
        if learn_record.get("stage") != "LEARN" or learn_record.get("status") != "accepted":
            raise ValueError("EchoMemory accepts only VERIFIED accepted LEARN records")
        payload = {
            "record_id": learn_record.get("record_id"),
            "cycle_id": learn_record.get("cycle_id"),
            "episode_nonce": learn_record.get("episode_nonce"),
            "sha256": learn_record.get("sha256"),
            "chain_sha256": learn_record.get("chain_sha256"),
            "prev_sha256": learn_record.get("prev_sha256"),
            "corrects": learn_record.get("corrects"),
            "body": learn_record.get("body"),
            "independent_evidence": False,
        }
        return self._ledger.append(
            kind="echo",
            origin=origin,
            payload=payload,
            independent_evidence=False,
            timestamp=timestamp,
        )

    def verified_learn_records(self) -> tuple[LedgerEntry, ...]:
        return tuple(entry for entry in self._ledger.entries if entry.kind == "echo")


def _provenance(source_time: str | None) -> dict[str, Any]:
    return {
        "producing_component": PRODUCING_COMPONENT,
        "source": SOURCE,
        "source_time": source_time,
        "units": UNITS,
    }


def _measurements(
    observer: Measurement,
    actor: Measurement,
    bridge: Measurement,
) -> dict[str, Measurement]:
    require_positive_oab(observer.value, actor.value, bridge.value)
    return {"observer": observer, "actor": actor, "bridge": bridge}


def _cycle_id(filer: EpisodeFiler, cycle_id: str | None) -> str:
    if cycle_id is not None:
        return cycle_id
    used = {path.name for path in filer.root.iterdir() if path.is_dir()}
    attempt = 1
    while True:
        candidate = f"seed001-a{attempt}"
        if candidate not in used:
            return candidate
        attempt += 1


def _combine_outcome(seed_outcome: str, gate_allows: bool, gate_outcome: str) -> str:
    if seed_outcome == "FAILED":
        return "FAILED"
    if seed_outcome == "AMBIGUOUS":
        return "AMBIGUOUS"
    if seed_outcome == "VERIFIED" and gate_allows:
        return "VERIFIED"
    if gate_outcome == "FAILED":
        return "FAILED"
    return "AMBIGUOUS"


def _as_float(value: object) -> float:
    decoded = _decode_recorded_scalar(value)
    if isinstance(decoded, bool) or not isinstance(decoded, (int, float)):
        raise TypeError("expected a finite number")
    number = float(decoded)
    if not math.isfinite(number):
        raise TypeError("expected a finite number")
    return number


def _as_int(value: object) -> int:
    decoded = _decode_recorded_scalar(value)
    if isinstance(decoded, bool) or not isinstance(decoded, int):
        raise TypeError("expected an integer")
    return decoded


def _seed_state_from_mapping(raw: Mapping[str, object]) -> SeedState:
    decoded = _decode_recorded_mapping(raw)
    return SeedState(
        x=_as_float(decoded["x"]),
        f=_as_float(decoded["f"]),
        theta=_as_float(decoded["theta"]),
        E=_as_float(decoded["E"]),
        t=_as_float(decoded["t"]),
        n=_as_int(decoded["n"]),
    )


def _recorded_bands(records: list[dict[str, object]]) -> tuple[float, float] | None:
    diff = next(
        (
            record
            for record in records
            if record.get("stage") == "DIFF" and not record.get("corrects")
        ),
        None,
    )
    if diff is None:
        return EPS_VER, EPS_AMB
    body = diff.get("body")
    if not isinstance(body, Mapping):
        return None
    eps_ver = _finite_number(body.get("eps_ver"))
    eps_amb = _finite_number(body.get("eps_amb"))
    if eps_ver is None or eps_amb is None or eps_ver < 0.0 or eps_amb < eps_ver:
        return None
    return eps_ver, eps_amb


class Seed001:
    """Single-seed heartbeat runner over the native Evidence Ledger."""

    def __init__(
        self,
        root: Path,
        *,
        r0: float,
        chamber_address: int = 0,
        clock: Clock | None = None,
        source_time: str | None = "seed-001",
    ) -> None:
        self.filer = EpisodeFiler(Path(root))
        self.echo = EchoMemory(clock=clock)
        self.seed = initialize_seed(r0=r0, chamber_address=chamber_address)
        self.source_time = source_time
        self.clock = clock

    def run_heartbeat(
        self,
        *,
        observer: Measurement,
        bridge: Measurement,
        actor: Measurement,
        dt: float,
        dtheta: float = 0.0,
        observation: Mapping[str, object] | SeedState | None = None,
        observed_oab: tuple[object, object, object] | None = None,
        cycle_id: str | None = None,
        eps_ver: float = EPS_VER,
        eps_amb: float = EPS_AMB,
    ) -> HeartbeatResult:
        if actor.value != 1.0:
            raise ValueError("Stage 1 identity actor requires explicit A_t = 1.0")
        eps_ver, eps_amb = _require_bands(eps_ver, eps_amb)
        measurements = _measurements(observer, actor, bridge)
        predicted = predict_next(self.seed.state, IDENTITY_ACTION, dt, dtheta)
        identity_next = identity_actor(self.seed.state, dt, dtheta)
        if identity_next != predicted:
            raise RuntimeError("identity actor and predict_next diverged")

        previous = self.seed.rsi
        witness = freeze_math(previous, measurements)
        coherence = lattice_law(observer, actor, bridge)
        frozen_c = witness["coherence"]
        numeric_c = lattice_c(observer.value, actor.value, bridge.value)
        if frozen_c != coherence or numeric_c != coherence:
            raise RuntimeError("canonical C mismatch across imported lattice functions")
        if not isinstance(coherence, float):
            raise ValueError("frozen coherence must be a finite scalar")

        identity = _cycle_id(self.filer, cycle_id)
        common = _provenance(self.source_time)
        self.filer.append_raw_pre(
            identity,
            body={
                "seed_state": self.seed.state.as_dict(),
                "rsi": previous,
                "chamber_address": self.seed.chamber_address,
                "observer": observer.value,
                "actor": actor.value,
                "bridge": bridge.value,
            },
            **common,
        )
        predict_body = {
            "article_xix_scope": ARTICLE_XIX_SCOPE,
            "article_xix_learning": witness,
            "seed_state": self.seed.state.as_dict(),
            "predicted_state": predicted.as_dict(),
            "chamber_address": self.seed.chamber_address,
            "dt": float(positive(dt)),
            "dtheta": float(dtheta),
            "action": IDENTITY_ACTION,
            "actor_value": actor.value,
            "coherence": coherence,
            "rsi": previous,
        }
        self.filer.append_predict(identity, body=predict_body, **common)
        self.filer.append_act(
            identity,
            body={
                "action": IDENTITY_ACTION,
                "actor_value": actor.value,
                "predicted_state": predicted.as_dict(),
                "receipt": "identity_actor",
            },
            **common,
        )

        observed_fields: dict[str, object]
        if observation is None:
            # Absent post-action state stays missing. Predictions are not observations.
            observed_fields = {field: None for field in SEED_FIELDS}
        else:
            observed_fields = _state_from_mapping(observation)

        if observed_oab is None:
            raw_o: object = None
            raw_a: object = None
            raw_b: object = None
        else:
            raw_o, raw_a, raw_b = observed_oab
        measured = raw_observation(
            raw_o,
            raw_a,
            raw_b,
            phase=observed_fields.get("theta"),
            phase_unit="radian",
            units=UNITS,
            source=SOURCE,
            source_time=self.source_time,
        )
        self.filer.append_raw_post(
            identity,
            body={
                "measured_observation": measured,
                "observed_state": observed_fields,
                "chamber_address": self.seed.chamber_address,
            },
            **common,
        )

        seed_outcome, max_diff, diffs = classify_seed_observation(
            predicted,
            observed_fields,
            eps_ver=eps_ver,
            eps_amb=eps_amb,
        )
        self.filer.append_diff(
            identity,
            body={
                "predicted_state": predicted.as_dict(),
                "observed_state": observed_fields,
                "diffs": diffs,
                "max_diff": max_diff,
                "eps_ver": eps_ver,
                "eps_amb": eps_amb,
                "seed_outcome": seed_outcome,
            },
            **common,
        )

        gate = assess_episode(self.filer, identity)
        gate_allows = committed_advance_allowed(gate)
        outcome = _combine_outcome(seed_outcome, gate_allows, gate.outcome)
        self.filer.append_verify(
            identity,
            outcome=outcome,
            body={
                "seed_outcome": seed_outcome,
                "max_diff": max_diff,
                "rsi_verification": gate.as_dict(),
                "committed_advance_allowed": gate_allows,
                "predicted_state": predicted.as_dict(),
                "observed_state": observed_fields,
            },
            **common,
        )

        learn_record = self.filer.append_learn(
            identity,
            previous=previous,
            coherence=coherence,
            claim="verified seed heartbeat" if outcome == "VERIFIED" else None,
            memory_ref=f"seed_001:{identity}",
            hold_reason=(
                None
                if outcome == "VERIFIED"
                else f"seed heartbeat {outcome}; Article XIX held the previous state"
            ),
            **common,
        )

        transition = rsi_transition(previous, coherence, outcome)
        next_rsi = previous
        next_state = self.seed.state
        echo_entry: LedgerEntry | None = None
        accepted = outcome == "VERIFIED" and transition.updated and gate_allows
        if accepted:
            next_rsi = transition.next_state
            next_state = predicted
        self.seed = Seed(
            state=next_state,
            rsi=next_rsi,
            chamber_address=self.seed.chamber_address,
        )
        if accepted:
            try:
                echo_entry = self.echo.append_verified_learn(learn_record)
            except Exception:
                # EchoMemory is a derived view. The accepted LEARN is already filed.
                echo_entry = None
        return HeartbeatResult(
            cycle_id=identity,
            outcome=outcome,
            predicted=predicted,
            observed=observed_fields,
            previous_rsi=previous,
            next_rsi=next_rsi,
            candidate_rsi=transition.candidate,
            coherence=coherence,
            max_diff=max_diff,
            diffs=diffs,
            seed=self.seed,
            verification=gate.as_dict(),
            learn_record=learn_record,
            echo_entry=echo_entry,
        )

    def append_predict_correction(
        self,
        cycle_id: str,
        *,
        note: str,
    ) -> dict[str, object]:
        frozen = self.filer.frozen_predict(cycle_id)
        if frozen is None:
            raise EpisodeOrderError("no frozen PREDICT to correct")
        body = frozen.get("body")
        corrected = dict(body) if isinstance(body, Mapping) else {}
        corrected["note"] = note
        return self.filer.append_correction(
            cycle_id,
            "PREDICT",
            corrects=str(frozen["record_id"]),
            body=corrected,
            **_provenance(self.source_time),
        )


def replay_recorded_heartbeat(
    filer: EpisodeFiler,
    cycle_id: str,
    *,
    previous_rsi: float,
) -> dict[str, Any]:
    """Replay a recorded episode. Tampered witnesses hold R."""

    hold: dict[str, Any] = {
        "previous": previous_rsi,
        "candidate": None,
        "next_state": previous_rsi,
        "verification": "AMBIGUOUS",
        "updated": False,
        "predicted_state": None,
        "coherence": None,
        "chain_intact": False,
        "witness_hashes": [],
    }
    try:
        records = filer.replay(cycle_id)
        filer.validate_chain(cycle_id)
    except EpisodeOrderError:
        return hold

    hashes = [
        {
            "record_id": record.get("record_id"),
            "stage": record.get("stage"),
            "sha256": record.get("sha256"),
            "prev_sha256": record.get("prev_sha256"),
            "chain_sha256": record.get("chain_sha256"),
            "episode_nonce": record.get("episode_nonce"),
            "corrects": record.get("corrects"),
        }
        for record in records
    ]
    predict = next(
        (
            record
            for record in records
            if record.get("stage") == "PREDICT" and not record.get("corrects")
        ),
        None,
    )
    verify = next(
        (
            record
            for record in records
            if record.get("stage") == "VERIFY" and not record.get("corrects")
        ),
        None,
    )
    raw_post = next(
        (
            record
            for record in records
            if record.get("stage") == "RAW_POST" and not record.get("corrects")
        ),
        None,
    )
    if predict is None or verify is None or raw_post is None:
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        return hold

    body = predict.get("body")
    if not isinstance(body, Mapping):
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        return hold
    witness = body.get("article_xix_learning")
    if not isinstance(witness, Mapping):
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        return hold

    predicted_state: dict[str, float | int] | None = None
    predicted_raw = body.get("predicted_state")
    seed_raw = body.get("seed_state")
    dt = body.get("dt")
    dtheta = body.get("dtheta", 0.0)
    recomputed: SeedState | None = None
    if not (
        isinstance(predicted_raw, Mapping)
        and isinstance(seed_raw, Mapping)
        and isinstance(dt, (int, float))
        and not isinstance(dt, bool)
    ):
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        hold["coherence"] = witness.get("coherence")
        return hold
    try:
        recorded = _seed_state_from_mapping(predicted_raw)
        recomputed = predict_next(
            _seed_state_from_mapping(seed_raw),
            IDENTITY_ACTION,
            float(dt),
            (
                float(dtheta)
                if isinstance(dtheta, (int, float)) and not isinstance(dtheta, bool)
                else 0.0
            ),
        )
    except (KeyError, TypeError, ValueError):
        recorded = None
        recomputed = None
    if recorded is None or recomputed is None or recorded != recomputed:
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        hold["coherence"] = witness.get("coherence")
        return hold
    predicted_state = recorded.as_dict()

    post_body = raw_post.get("body")
    observed_raw = post_body.get("observed_state") if isinstance(post_body, Mapping) else None
    bands = _recorded_bands(records)
    if not isinstance(observed_raw, Mapping) or bands is None:
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        hold["coherence"] = witness.get("coherence")
        hold["predicted_state"] = predicted_state
        return hold
    observed = _decode_recorded_mapping(observed_raw)
    seed_outcome, _max_diff, _diffs = classify_seed_observation(
        recomputed,
        observed,
        eps_ver=bands[0],
        eps_amb=bands[1],
    )
    gate = assess_episode(filer, cycle_id)
    gate_allows = committed_advance_allowed(gate)
    outcome = _combine_outcome(seed_outcome, gate_allows, gate.outcome)
    recorded_status = str(verify.get("status"))
    if recorded_status != outcome:
        hold["witness_hashes"] = hashes
        hold["chain_intact"] = True
        hold["coherence"] = witness.get("coherence")
        hold["predicted_state"] = predicted_state
        hold["gate"] = gate.as_dict()
        return hold

    replayed = replay_math(
        previous_rsi,
        witness,
        outcome == "VERIFIED",
        outcome=outcome if outcome in ("VERIFIED", "FAILED", "AMBIGUOUS") else None,
    )
    if outcome == "VERIFIED" and not gate_allows:
        replayed = {
            "previous": previous_rsi,
            "candidate": replayed.get("candidate"),
            "next_state": previous_rsi,
            "verification": "AMBIGUOUS",
            "updated": False,
        }

    return {
        "previous": previous_rsi,
        "candidate": replayed.get("candidate"),
        "next_state": replayed.get("next_state"),
        "verification": replayed.get("verification"),
        "updated": replayed.get("updated"),
        "predicted_state": predicted_state,
        "coherence": witness.get("coherence"),
        "chain_intact": True,
        "witness_hashes": hashes,
        "gate": gate.as_dict(),
    }
