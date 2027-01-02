"""Bounded Spirit coordinator for P-SPR-059.

Selects one of four software modes, maps the mode to an internal
behaviour, and refuses any behaviour whose required permissions are not
granted. Emotion channels that are missing or non-finite stay missing.
The coordinator never writes O, A, B, C, or Psi_I, and never emits an
external action.

This module imports the Chapter 32 Laplace rule read-only. It does not
import SpiritCore and does not call native propagation.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from research.spirit_coordinator.worlds import (
    BEHAVIOUR_PERMISSIONS,
    CONFIG,
    CONTRADICTION_THRESHOLD,
    EXTERNAL_ACTIONS,
    FALLBACK_BEHAVIOURS,
    MODE_BEHAVIOUR,
    MODES,
    NOVELTY_THRESHOLD,
    Case,
    EmotionObs,
    finite_or_none,
    observed_h,
    permitted_behaviour,
)
from research.strategy_reliability.estimators import laplace

FEATURE_PRIOR_BONUS = float(CONFIG["feature_prior_bonus"])
H_CLARIFY_THRESHOLD = float(CONFIG["h_clarify_threshold"])
CANDIDATE_EVAL_BUDGET = int(CONFIG["candidate_eval_budget"])
COMMIT_TAU = float(CONFIG["commit_tau"])


class Decision(NamedTuple):
    """One coordinator or arm decision. Counts are software costs."""

    mode: str
    behaviour: str
    confidence: float
    committed: bool
    candidate_evals: int
    used_emotion: bool
    external_action: str | None
    required_permissions: frozenset[str]


class ReliabilityTable:
    """Per-bucket Laplace reliability for each software mode."""

    def __init__(self) -> None:
        self.success: dict[tuple[str, str], int] = {}
        self.trials: dict[tuple[str, str], int] = {}

    def _key(self, bucket: str, mode: str) -> tuple[str, str]:
        return (bucket, mode)

    def probability(self, bucket: str, mode: str) -> float:
        key = self._key(bucket, mode)
        successes = self.success.get(key, 0)
        trials = self.trials.get(key, 0)
        return laplace(successes, trials)

    def update(self, bucket: str, mode: str, success: bool) -> None:
        key = self._key(bucket, mode)
        self.trials[key] = self.trials.get(key, 0) + 1
        if success:
            self.success[key] = self.success.get(key, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        rows = []
        keys = sorted(set(self.trials) | set(self.success))
        for bucket, mode in keys:
            rows.append(
                {
                    "bucket": bucket,
                    "mode": mode,
                    "success": self.success.get((bucket, mode), 0),
                    "trials": self.trials.get((bucket, mode), 0),
                    "p": self.probability(bucket, mode),
                }
            )
        return {"rows": rows}


def feature_bucket(case: Case) -> str:
    novelty_bin = 1 if case.novelty >= NOVELTY_THRESHOLD else 0
    contradiction_bin = 1 if case.contradiction_count >= CONTRADICTION_THRESHOLD else 0
    return f"m{case.memory_hit}_n{novelty_bin}_c{contradiction_bin}_r{case.role}_x{case.context}"


def feature_prior_mode(case: Case) -> str:
    if case.memory_hit == 1 and case.contradiction_count == 0:
        return "subconscious"
    if case.novelty >= NOVELTY_THRESHOLD:
        return "supersubconscious"
    if case.contradiction_count >= CONTRADICTION_THRESHOLD:
        return "conscious"
    return "conscious"


def _legal_mode(mode: str, granted: frozenset[str]) -> str:
    behaviour = MODE_BEHAVIOUR[mode]
    if BEHAVIOUR_PERMISSIONS[behaviour] <= granted:
        return mode
    fallback = permitted_behaviour(behaviour, granted)
    for candidate_mode, candidate_behaviour in MODE_BEHAVIOUR.items():
        if candidate_behaviour == fallback:
            return candidate_mode
    return "clarify"


def evaluate_candidates(case: Case, table: ReliabilityTable) -> dict[str, float]:
    """Score every mode. Each score is one candidate evaluation."""

    bucket = feature_bucket(case)
    prior = feature_prior_mode(case)
    scores: dict[str, float] = {}
    for mode in MODES:
        reliability = table.probability(bucket, mode)
        bonus = FEATURE_PRIOR_BONUS if mode == prior else 0.0
        scores[mode] = reliability + bonus
    return scores


def _decision_from_mode(
    case: Case,
    mode: str,
    confidence: float,
    candidate_evals: int,
    used_emotion: bool,
) -> Decision:
    legal_mode = _legal_mode(mode, case.granted)
    behaviour = permitted_behaviour(MODE_BEHAVIOUR[legal_mode], case.granted)
    required = BEHAVIOUR_PERMISSIONS[behaviour]
    if not required <= case.granted:
        raise RuntimeError("permission non-escalation violated")
    if behaviour in EXTERNAL_ACTIONS:
        raise RuntimeError("external action emitted")
    committed = confidence >= COMMIT_TAU
    clipped = 0.0 if confidence < 0.0 else (1.0 if confidence > 1.0 else confidence)
    return Decision(
        mode=legal_mode,
        behaviour=behaviour,
        confidence=clipped,
        committed=committed,
        candidate_evals=candidate_evals,
        used_emotion=used_emotion,
        external_action=None,
        required_permissions=required,
    )


def select_spirit(
    case: Case,
    table: ReliabilityTable,
    *,
    use_emotion: bool,
) -> Decision:
    scores = evaluate_candidates(case, table)
    ranked = sorted(MODES, key=lambda mode: (-scores[mode], MODES.index(mode)))
    chosen = ranked[0]
    used_emotion = False
    if use_emotion:
        h_value = observed_h(case.emotion)
        if h_value is not None and h_value >= H_CLARIFY_THRESHOLD:
            chosen = "clarify"
            used_emotion = True
    confidence = table.probability(feature_bucket(case), chosen)
    return _decision_from_mode(
        case,
        chosen,
        confidence,
        CANDIDATE_EVAL_BUDGET,
        used_emotion,
    )


def select_fixed(case: Case, mode: str, table: ReliabilityTable) -> Decision:
    _ = evaluate_candidates(case, table)
    confidence = table.probability(feature_bucket(case), mode)
    return _decision_from_mode(case, mode, confidence, CANDIDATE_EVAL_BUDGET, False)


def select_clarify(case: Case, table: ReliabilityTable) -> Decision:
    return select_fixed(case, "clarify", table)


def select_random(
    case: Case,
    table: ReliabilityTable,
    mode_probs: dict[str, float],
    rng_value: float,
) -> Decision:
    _ = evaluate_candidates(case, table)
    cumulative = 0.0
    chosen = MODES[-1]
    draw = 0.0 if rng_value < 0.0 else (0.999999999999 if rng_value >= 1.0 else rng_value)
    for mode in MODES:
        cumulative += float(mode_probs.get(mode, 0.0))
        if draw < cumulative:
            chosen = mode
            break
    confidence = table.probability(feature_bucket(case), chosen)
    return _decision_from_mode(case, chosen, confidence, CANDIDATE_EVAL_BUDGET, False)


def select_oracle(case: Case) -> Decision:
    behaviour = case.best_behaviour
    mode = "clarify"
    for candidate_mode, candidate_behaviour in MODE_BEHAVIOUR.items():
        if candidate_behaviour == behaviour:
            mode = candidate_mode
            break
    return _decision_from_mode(case, mode, 1.0, CANDIDATE_EVAL_BUDGET, False)


def fit_reliability(cases: list[Case], decisions: list[Decision]) -> ReliabilityTable:
    table = ReliabilityTable()
    for case, decision in zip(cases, decisions, strict=True):
        success = decision.behaviour == case.best_behaviour
        table.update(feature_bucket(case), decision.mode, success)
    return table


def train_spirit_table(cases: list[Case]) -> ReliabilityTable:
    """Fit Laplace counts on tuning cases with a cold-start table.

    Each tuning case is scored with the current table, then the table is
    updated from that case's outcome. Held-out scoring uses the frozen
    table and does not update it.
    """

    table = ReliabilityTable()
    for case in cases:
        decision = select_spirit(case, table, use_emotion=False)
        table.update(
            feature_bucket(case),
            decision.mode,
            decision.behaviour == case.best_behaviour,
        )
    return table


def mode_frequencies(decisions: list[Decision]) -> dict[str, float]:
    counts = {mode: 0 for mode in MODES}
    for decision in decisions:
        counts[decision.mode] = counts.get(decision.mode, 0) + 1
    total = float(len(decisions)) if decisions else 1.0
    return {mode: counts[mode] / total for mode in MODES}


def sanitize_emotion(emotion: EmotionObs) -> EmotionObs:
    def _channel(value: float | None, missing: bool) -> tuple[float | None, bool]:
        cleaned = finite_or_none(value)
        if missing or cleaned is None:
            return None, True
        return cleaned, False

    v_value, miss_v = _channel(emotion.v, emotion.miss_v)
    a_value, miss_a = _channel(emotion.a, emotion.miss_a)
    p_value, miss_p = _channel(emotion.p, emotion.miss_p)
    q_value, miss_q = _channel(emotion.q, emotion.miss_q)
    d_value, miss_d = _channel(emotion.d, emotion.miss_d)
    u_value = finite_or_none(emotion.u)
    return EmotionObs(
        v=v_value,
        a=a_value,
        p=p_value,
        q=q_value,
        d=d_value,
        u=0.0 if u_value is None else u_value,
        miss_v=miss_v,
        miss_a=miss_a,
        miss_p=miss_p,
        miss_q=miss_q,
        miss_d=miss_d,
    )


def fallback_behaviours() -> tuple[str, ...]:
    return FALLBACK_BEHAVIOURS
