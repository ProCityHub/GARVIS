"""Shared multinomial logistic learner and frozen feature arms.

Every arm uses the same L2, learning rate, and epoch count. Missing
values are either filled with 0 or kept missing with an indicator,
according to the arm. Nothing here imports runtime lattice code.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, NamedTuple

from research.push_pull_emotion.generator import (
    N_CONTEXTS,
    Observation,
    net_direction,
)

_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
CONFIG: dict[str, Any] = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))

L2 = float(CONFIG["l2"])
LEARNING_RATE = float(CONFIG["learning_rate"])
EPOCHS = int(CONFIG["epochs"])
PROB_CLIP = float(CONFIG["prob_clip"])
ABSTENTION_TAU = float(CONFIG["abstention_tau"])
N_CLASSES = 3

ARM_CONTEXT = "context_only"
ARM_VA = "valence_arousal"
ARM_D = "d_only"
ARM_PP = "push_pull"
ARM_SHUFFLED = "push_pull_shuffled"
ARM_IMPUTE0 = "push_pull_impute0"
ARM_MISSING = "push_pull_missing_as_missing"
ARM_ORACLE = "oracle"

REPRESENTATION_ARMS = (
    ARM_CONTEXT,
    ARM_VA,
    ARM_D,
    ARM_PP,
    ARM_SHUFFLED,
)
MISSINGNESS_ARMS = (ARM_IMPUTE0, ARM_MISSING)
ALL_LEARNED_ARMS = REPRESENTATION_ARMS + MISSINGNESS_ARMS


class Prediction(NamedTuple):
    probs: tuple[float, float, float]
    choice: int
    abstained: bool
    confidence: float


class FittedArm(NamedTuple):
    arm: str
    weights: list[list[float]]
    means: list[float]
    scales: list[float]
    feature_names: tuple[str, ...]


def softmax(logits: list[float]) -> list[float]:
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def filled(value: float | None) -> float:
    return 0.0 if value is None else value


def context_one_hot(context: int) -> list[float]:
    return [1.0 if context == index else 0.0 for index in range(N_CONTEXTS)]


def feature_names_for(arm: str) -> tuple[str, ...]:
    context = tuple(f"ctx_{index}" for index in range(N_CONTEXTS))
    if arm == ARM_CONTEXT:
        return context
    if arm == ARM_VA:
        return context + ("v", "a", "miss_v", "miss_a")
    if arm == ARM_D:
        return context + ("D", "miss_D")
    if arm in {ARM_PP, ARM_SHUFFLED}:
        return context + ("P", "Q", "miss_P", "miss_Q")
    if arm == ARM_IMPUTE0:
        return context + ("P", "Q")
    if arm == ARM_MISSING:
        return context + ("P", "Q", "miss_P", "miss_Q")
    raise ValueError(f"unknown arm {arm}")


def raw_features(arm: str, row: Observation) -> list[float]:
    values = context_one_hot(row.context)
    if arm == ARM_CONTEXT:
        return values
    if arm == ARM_VA:
        values.extend(
            [
                filled(row.v),
                filled(row.a),
                1.0 if row.miss_v else 0.0,
                1.0 if row.miss_a else 0.0,
            ]
        )
        return values
    if arm == ARM_D:
        miss_d = row.p is None or row.q is None
        if row.p is None or row.q is None:
            d_value = 0.0
        else:
            d_value = net_direction(row.p, row.q)
        values.extend([d_value, 1.0 if miss_d else 0.0])
        return values
    if arm in {ARM_PP, ARM_SHUFFLED, ARM_MISSING}:
        values.extend(
            [
                filled(row.p),
                filled(row.q),
                1.0 if row.miss_p else 0.0,
                1.0 if row.miss_q else 0.0,
            ]
        )
        return values
    if arm == ARM_IMPUTE0:
        values.extend([filled(row.p), filled(row.q)])
        return values
    raise ValueError(f"unknown arm {arm}")


def standardize_fit(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    means = [0.0] * n_cols
    scales = [1.0] * n_cols
    for col in range(n_cols):
        # Context one-hots stay unscaled. Other columns, including
        # missingness indicators, are standardized on the training split.
        if col < N_CONTEXTS:
            continue
        total = 0.0
        for row in matrix:
            total += row[col]
        mean = total / n_rows
        var = 0.0
        for row in matrix:
            delta = row[col] - mean
            var += delta * delta
        scale = math.sqrt(var / n_rows)
        if scale < 1e-8:
            scale = 1.0
        means[col] = mean
        scales[col] = scale
    return means, scales


def apply_standardize(row: list[float], means: list[float], scales: list[float]) -> list[float]:
    out = [1.0]
    for index, value in enumerate(row):
        if index < N_CONTEXTS:
            out.append(value)
        else:
            out.append((value - means[index]) / scales[index])
    return out


def fit_multinomial(matrix: list[list[float]], labels: list[int]) -> list[list[float]]:
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    weights = [[0.0] * n_cols for _ in range(N_CLASSES)]
    inv_n = 1.0 / n_rows
    for _epoch in range(EPOCHS):
        grad = [[0.0] * n_cols for _ in range(N_CLASSES)]
        for features, label in zip(matrix, labels):
            logits = [
                sum(weights[klass][col] * features[col] for col in range(n_cols))
                for klass in range(N_CLASSES)
            ]
            probs = softmax(logits)
            for klass in range(N_CLASSES):
                err = probs[klass] - (1.0 if klass == label else 0.0)
                row_grad = grad[klass]
                for col in range(n_cols):
                    row_grad[col] += err * features[col]
        for klass in range(N_CLASSES):
            for col in range(n_cols):
                penalty = 0.0 if col == 0 else L2 * weights[klass][col]
                weights[klass][col] -= LEARNING_RATE * (grad[klass][col] * inv_n + penalty)
    return weights


def fit_arm(arm: str, rows: list[Observation]) -> FittedArm:
    raw = [raw_features(arm, row) for row in rows]
    means, scales = standardize_fit(raw)
    matrix = [apply_standardize(row, means, scales) for row in raw]
    labels = [row.choice for row in rows]
    weights = fit_multinomial(matrix, labels)
    return FittedArm(
        arm=arm,
        weights=weights,
        means=means,
        scales=scales,
        feature_names=feature_names_for(arm),
    )


def predict_proba(model: FittedArm, row: Observation) -> tuple[float, float, float]:
    raw = raw_features(model.arm, row)
    features = apply_standardize(raw, model.means, model.scales)
    n_cols = len(features)
    logits = [
        sum(model.weights[klass][col] * features[col] for col in range(n_cols))
        for klass in range(N_CLASSES)
    ]
    probs = softmax(logits)
    clipped = [min(1.0 - PROB_CLIP, max(PROB_CLIP, value)) for value in probs]
    total = sum(clipped)
    normed = [value / total for value in clipped]
    return (normed[0], normed[1], normed[2])


def deciding_dimension_missing(arm: str, row: Observation) -> bool:
    if arm == ARM_MISSING:
        return row.miss_p or row.miss_q
    if arm == ARM_VA:
        return row.miss_v or row.miss_a
    if arm in {ARM_D, ARM_PP, ARM_SHUFFLED, ARM_IMPUTE0}:
        return row.miss_p or row.miss_q
    return False


def predict_row(model: FittedArm, row: Observation, *, allow_abstain: bool) -> Prediction:
    probs = predict_proba(model, row)
    confidence = max(probs)
    choice = 0
    if probs[1] > probs[choice]:
        choice = 1
    if probs[2] > probs[choice]:
        choice = 2
    abstained = False
    if allow_abstain and deciding_dimension_missing(model.arm, row) and confidence < ABSTENTION_TAU:
        abstained = True
    return Prediction(
        probs=probs,
        choice=choice,
        abstained=abstained,
        confidence=confidence,
    )


def oracle_prediction(choice: int) -> Prediction:
    probs = [PROB_CLIP, PROB_CLIP, PROB_CLIP]
    probs[choice] = 1.0 - 2.0 * PROB_CLIP
    total = sum(probs)
    normed = (probs[0] / total, probs[1] / total, probs[2] / total)
    return Prediction(
        probs=normed,
        choice=choice,
        abstained=False,
        confidence=max(normed),
    )
