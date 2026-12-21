"""Search arms. None of them reads the sealed reference or the held-out rows.

Every arm spends at most ``B_EQUAL`` candidate evaluations. The shared
abstention gate reads validation NRMSE only. Test rows are not an input.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import NamedTuple

from research.dimensional_symbolic.grammar import (
    Expr,
    admissibility_mask,
    canonical,
    canonicals_for,
    codes_for,
    compile_expr,
    dimension_of,
    expressions_for,
    predict_rows,
    task_admissible,
)
from research.dimensional_symbolic.si_dimensions import (
    CAPACITANCE,
    CURRENT,
    INDUCTANCE,
    RESISTANCE,
    TIME,
    VOLTAGE,
    Dim,
    same,
)
from research.independent_generalization.tasks import VisibleTask
from research.recursive_invention.library import (
    MACRO_IDS,
    Macro,
    inject_macros,
    primitive_macro,
)

ARM_NAMES: tuple[str, ...] = (
    "dim_symbolic_abstain",
    "recursive_lib_abstain",
    "log_linear_ridge_abstain",
    "knn_local_abstain",
    "always_predict_no_abstain",
    "shuffled_target_control",
)

RIDGE_LAMBDAS: tuple[float, ...] = (
    1e-8,
    1e-6,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
)
KNN_KS: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 9, 11, 15, 21, 31)

_SOURCE_DIMS: dict[str, dict[str, Dim]] = {
    "P1": {"L": INDUCTANCE, "C": CAPACITANCE},
    "P2": {"R": RESISTANCE, "C": CAPACITANCE},
    "P3": {"C": CAPACITANCE, "V": VOLTAGE},
    "P4": {"L": INDUCTANCE, "I": CURRENT},
    "P5": {"t": TIME, "R": RESISTANCE, "C": CAPACITANCE},
}


class FittedModel(NamedTuple):
    """A model selected on training rows and scored on validation rows."""

    canonical: str
    coefficient: float | None
    val_nrmse: float | None
    evaluations: int
    payload: object


class Prediction(NamedTuple):
    """One arm output, hashed before the seal opens."""

    arm: str
    abstained: bool
    canonical: str
    coefficient: float | None
    val_nrmse: float | None
    evaluations: int
    used_library: bool
    model: FittedModel


def nrmse(predicted: Sequence[float], observed: Sequence[float]) -> float | None:
    if not predicted or len(predicted) != len(observed):
        return None
    sse = 0.0
    energy = 0.0
    for pred, target in zip(predicted, observed, strict=True):
        if not math.isfinite(pred) or not math.isfinite(target):
            return None
        gap = pred - target
        sse += gap * gap
        energy += target * target
    rms = energy / len(observed)
    if rms <= 1e-18:
        return None
    return math.sqrt(sse / len(observed)) / math.sqrt(rms)


def fit_scale(
    predicted: Sequence[float] | None,
    observed: Sequence[float],
) -> tuple[float, float] | None:
    if predicted is None or len(predicted) != len(observed) or not observed:
        return None
    ss = 0.0
    sy = 0.0
    for skeleton, target in zip(predicted, observed, strict=True):
        if not math.isfinite(skeleton) or not math.isfinite(target):
            return None
        ss += skeleton * skeleton
        sy += skeleton * target
    if ss <= 1e-18:
        return None
    coefficient = sy / ss
    if not math.isfinite(coefficient):
        return None
    error = 0.0
    for skeleton, target in zip(predicted, observed, strict=True):
        gap = target - coefficient * skeleton
        error += gap * gap
    return coefficient, error / len(observed)


def apply_gate(val_nrmse: float | None, tau: float, *, abstain_enabled: bool) -> bool:
    if not abstain_enabled:
        return False
    if val_nrmse is None:
        return True
    return val_nrmse > tau


@lru_cache(maxsize=64)
def admissible_indices(
    variables: tuple[str, ...],
    dims: tuple[Dim, ...],
    target: Dim,
) -> tuple[int, ...]:
    env = dict(zip(variables, dims, strict=True))
    mask = admissibility_mask(variables, env, target)
    return tuple(index for index, keep in enumerate(mask) if keep)


def _select_symbolic(
    cap: int,
    indices: Sequence[int],
    codes: Sequence[tuple[tuple[str, str], ...]],
    skeletons: Sequence[str],
    train_rows: Sequence[Mapping[str, float]],
    y_train: Sequence[float],
    val_rows: Sequence[Mapping[str, float]],
    y_val: Sequence[float],
) -> FittedModel:
    best_mse: float | None = None
    best_canon = "<no-finite-prediction>"
    best_coef: float | None = None
    best_code: tuple[tuple[str, str], ...] | None = None
    evaluated = 0
    for index in indices:
        if evaluated >= cap:
            break
        fitted = fit_scale(predict_rows(codes[index], train_rows), y_train)
        evaluated += 1
        if fitted is None:
            continue
        coefficient, mse = fitted
        if best_mse is None or mse < best_mse:
            val_skel = predict_rows(codes[index], val_rows)
            if val_skel is None:
                continue
            best_mse = mse
            best_canon = skeletons[index]
            best_coef = coefficient
            best_code = codes[index]
    val_score = None
    if best_coef is not None and best_code is not None:
        val_skel = predict_rows(best_code, val_rows)
        if val_skel is not None:
            val_score = nrmse([best_coef * value for value in val_skel], y_val)
    return FittedModel(best_canon, best_coef, val_score, evaluated, best_code)


def _predict_code(
    code: object,
    coefficient: float | None,
    rows: Sequence[Mapping[str, float]],
) -> tuple[float, ...] | None:
    if not isinstance(code, tuple) or coefficient is None:
        return None
    skeleton = predict_rows(code, rows)
    if skeleton is None:
        return None
    values = tuple(coefficient * item for item in skeleton)
    if any(not math.isfinite(item) for item in values):
        return None
    return values


def _symbolic_model(visible: VisibleTask) -> FittedModel:
    dims = tuple(dim for _, dim in visible.environment)
    indices = admissible_indices(visible.variables, dims, visible.target)
    return _select_symbolic(
        visible.cap,
        indices,
        codes_for(visible.variables),
        canonicals_for(visible.variables),
        visible.train_rows,
        visible.y_train,
        visible.val_rows,
        visible.y_val,
    )


def _wrap(
    arm: str,
    model: FittedModel,
    tau: float,
    *,
    abstain_enabled: bool,
    used_library: bool,
) -> Prediction:
    abstained = apply_gate(model.val_nrmse, tau, abstain_enabled=abstain_enabled)
    if model.coefficient is None:
        abstained = True if abstain_enabled else abstained
    return Prediction(
        arm,
        abstained,
        "<abstain>" if abstained else model.canonical,
        None if abstained else model.coefficient,
        model.val_nrmse,
        model.evaluations,
        used_library,
        model,
    )


def search_dim_symbolic(
    visible: VisibleTask,
    tau: float,
    *,
    abstain_enabled: bool = True,
    arm: str = "dim_symbolic_abstain",
) -> Prediction:
    return _wrap(
        arm,
        _symbolic_model(visible),
        tau,
        abstain_enabled=abstain_enabled,
        used_library=False,
    )


def _substitute(expr: Expr, mapping: Mapping[str, str]) -> Expr:
    if expr.op == "var" and expr.leaf in mapping:
        return Expr("var", leaf=mapping[expr.leaf])
    left = _substitute(expr.a, mapping) if expr.a is not None else None
    right = _substitute(expr.b, mapping) if expr.b is not None else None
    return Expr(expr.op, a=left, b=right, leaf=expr.leaf)


def rebind_library(visible: VisibleTask, library: Sequence[Macro]) -> tuple[Macro, ...]:
    """Offer a verified RLC macro when names match or dimensions rebind."""

    offered: list[Macro] = []
    env = dict(visible.environment)
    for macro in library:
        if set(macro.variables) <= set(visible.variables):
            offered.append(macro)
            continue
        dims = _SOURCE_DIMS.get(macro.macro_id)
        if dims is None:
            continue
        unused = list(visible.variables)
        mapping: dict[str, str] = {}
        failed = False
        for name in macro.variables:
            wanted = dims[name]
            match = next((item for item in unused if same(env[item], wanted)), None)
            if match is None:
                failed = True
                break
            mapping[name] = match
            unused.remove(match)
        if failed:
            continue
        rebound = _substitute(macro.expr, mapping)
        dimension = dimension_of(rebound, env)
        if dimension is None or not same(dimension, macro.dimension):
            continue
        offered.append(
            Macro(
                macro_id=macro.macro_id,
                expr=rebound,
                dimension=macro.dimension,
                guards=(),
                variables=tuple(mapping[name] for name in macro.variables),
            )
        )
    return tuple(offered)


def _recursive_model(visible: VisibleTask, library: Sequence[Macro]) -> tuple[FittedModel, bool]:
    macros = rebind_library(visible, library)
    if not macros:
        return _symbolic_model(visible), False
    injected_train = inject_macros(visible.train_rows, macros)
    injected_val = inject_macros(visible.val_rows, macros)
    if injected_train is None or injected_val is None:
        return _symbolic_model(visible), False
    names = visible.variables + tuple(macro.macro_id for macro in macros)
    env = dict(visible.environment)
    for macro in macros:
        env[macro.macro_id] = macro.dimension
    expressions = expressions_for(names)
    codes = tuple(compile_expr(expr) for expr in expressions)
    skeletons = tuple(canonical(expr) for expr in expressions)
    ranked: list[tuple[int, int]] = []
    macro_ids = tuple(macro.macro_id for macro in macros)
    for index, expr in enumerate(expressions):
        if not task_admissible(expr, env, visible.target):
            continue
        uses = 1 if any(macro_id in skeletons[index] for macro_id in macro_ids) else 0
        ranked.append((-uses, index))
    ranked.sort()
    indices = tuple(index for _, index in ranked)
    model = _select_symbolic(
        visible.cap,
        indices,
        codes,
        skeletons,
        injected_train,
        visible.y_train,
        injected_val,
        visible.y_val,
    )
    return model, True


def search_recursive(
    visible: VisibleTask,
    tau: float,
    library: Sequence[Macro],
) -> Prediction:
    model, used = _recursive_model(visible, library)
    return _wrap(
        "recursive_lib_abstain",
        model,
        tau,
        abstain_enabled=True,
        used_library=used,
    )


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    n = len(rhs)
    aug = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-18:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _ridge_fit(
    rows: Sequence[Mapping[str, float]],
    targets: Sequence[float],
    variables: Sequence[str],
    lam: float,
) -> list[float] | None:
    if any(value <= 0.0 or not math.isfinite(value) for value in targets):
        return None
    if any(row[name] <= 0.0 for row in rows for name in variables):
        return None
    width = len(variables) + 1
    xtx = [[0.0] * width for _ in range(width)]
    xty = [0.0] * width
    for row, target in zip(rows, targets, strict=True):
        feats = [1.0] + [math.log(row[name]) for name in variables]
        log_y = math.log(target)
        for i in range(width):
            xty[i] += feats[i] * log_y
            for j in range(width):
                xtx[i][j] += feats[i] * feats[j]
    for i in range(1, width):
        xtx[i][i] += lam
    return _solve(xtx, xty)


def _ridge_predict(
    coef: Sequence[float],
    rows: Sequence[Mapping[str, float]],
    variables: Sequence[str],
) -> tuple[float, ...] | None:
    values: list[float] = []
    for row in rows:
        if any(row[name] <= 0.0 for name in variables):
            return None
        log_y = coef[0] + sum(coef[i + 1] * math.log(row[name]) for i, name in enumerate(variables))
        if log_y > 40.0 or log_y < -40.0:
            return None
        values.append(math.exp(log_y))
    return tuple(values)


def _ridge_model(visible: VisibleTask) -> FittedModel:
    best_mse: float | None = None
    best_coef: list[float] | None = None
    best_lam = RIDGE_LAMBDAS[0]
    evaluated = 0
    for lam in RIDGE_LAMBDAS:
        if evaluated >= visible.cap:
            break
        coef = _ridge_fit(visible.train_rows, visible.y_train, visible.variables, lam)
        evaluated += 1
        if coef is None:
            continue
        train_pred = _ridge_predict(coef, visible.train_rows, visible.variables)
        if train_pred is None:
            continue
        mse = sum(
            (pred - target) ** 2 for pred, target in zip(train_pred, visible.y_train, strict=True)
        ) / len(visible.y_train)
        if best_mse is None or mse < best_mse:
            best_mse = mse
            best_coef = coef
            best_lam = lam
    val_score = None
    if best_coef is not None:
        val_pred = _ridge_predict(best_coef, visible.val_rows, visible.variables)
        if val_pred is not None:
            val_score = nrmse(val_pred, visible.y_val)
    canon = f"ridge_lambda_{best_lam:.0e}"
    intercept = None if best_coef is None else best_coef[0]
    return FittedModel(canon, intercept, val_score, evaluated, best_coef)


def search_ridge(visible: VisibleTask, tau: float) -> Prediction:
    return _wrap(
        "log_linear_ridge_abstain",
        _ridge_model(visible),
        tau,
        abstain_enabled=True,
        used_library=False,
    )


def _standardize(
    rows: Sequence[Mapping[str, float]],
    variables: Sequence[str],
) -> tuple[list[float], list[float]]:
    means = [sum(row[name] for row in rows) / len(rows) for name in variables]
    stds: list[float] = []
    for index, name in enumerate(variables):
        variance = sum((row[name] - means[index]) ** 2 for row in rows) / len(rows)
        stds.append(math.sqrt(variance) if variance > 1e-18 else 1.0)
    return means, stds


def _vec(
    row: Mapping[str, float],
    variables: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
) -> list[float]:
    return [(row[name] - means[i]) / stds[i] for i, name in enumerate(variables)]


def _local_linear_predict(
    query: Sequence[float],
    train_x: Sequence[Sequence[float]],
    y_train: Sequence[float],
    k: int,
) -> float | None:
    ranked = sorted(
        (sum((a - b) ** 2 for a, b in zip(query, train_x[i], strict=True)), i)
        for i in range(len(train_x))
    )[:k]
    if not ranked:
        return None
    if k == 1 or len(query) + 1 > k:
        return sum(y_train[i] for _, i in ranked) / len(ranked)
    width = len(query) + 1
    xtx = [[0.0] * width for _ in range(width)]
    xty = [0.0] * width
    for _, index in ranked:
        feats = [1.0] + list(train_x[index])
        target = y_train[index]
        for i in range(width):
            xty[i] += feats[i] * target
            for j in range(width):
                xtx[i][j] += feats[i] * feats[j]
    coef = _solve(xtx, xty)
    if coef is None:
        return sum(y_train[i] for _, i in ranked) / len(ranked)
    return coef[0] + sum(coef[i + 1] * query[i] for i in range(len(query)))


def _knn_model(visible: VisibleTask) -> FittedModel:
    means, stds = _standardize(visible.train_rows, visible.variables)
    train_x = [_vec(row, visible.variables, means, stds) for row in visible.train_rows]
    best_mse: float | None = None
    best_k = KNN_KS[0]
    evaluated = 0
    for k in KNN_KS:
        if evaluated >= visible.cap:
            break
        if k > len(visible.train_rows):
            continue
        preds: list[float] = []
        failed = False
        for row in visible.train_rows:
            value = _local_linear_predict(
                _vec(row, visible.variables, means, stds),
                train_x,
                visible.y_train,
                k,
            )
            if value is None or not math.isfinite(value):
                failed = True
                break
            preds.append(value)
        evaluated += 1
        if failed:
            continue
        mse = sum(
            (pred - target) ** 2 for pred, target in zip(preds, visible.y_train, strict=True)
        ) / len(visible.y_train)
        if best_mse is None or mse < best_mse:
            best_mse = mse
            best_k = k
    val_score = None
    val_preds: list[float] = []
    failed_val = False
    for row in visible.val_rows:
        value = _local_linear_predict(
            _vec(row, visible.variables, means, stds),
            train_x,
            visible.y_train,
            best_k,
        )
        if value is None or not math.isfinite(value):
            failed_val = True
            break
        val_preds.append(value)
    if not failed_val:
        val_score = nrmse(val_preds, visible.y_val)
    return FittedModel(f"knn_k_{best_k}", float(best_k), val_score, evaluated, best_k)


def search_knn(visible: VisibleTask, tau: float) -> Prediction:
    return _wrap(
        "knn_local_abstain",
        _knn_model(visible),
        tau,
        abstain_enabled=True,
        used_library=False,
    )


def verified_development_library() -> tuple[Macro, ...]:
    """Seed the recursive library from the named RLC primitives only."""

    return tuple(primitive_macro(macro_id) for macro_id in MACRO_IDS)


def predict_on_rows(
    visible: VisibleTask,
    prediction: Prediction,
    rows: Sequence[Mapping[str, float]],
    library: Sequence[Macro],
) -> tuple[float, ...] | None:
    """Rebuild the selected model and score rows the arm was not shown."""

    if prediction.abstained:
        return None
    model = prediction.model
    if prediction.arm in {
        "dim_symbolic_abstain",
        "always_predict_no_abstain",
        "shuffled_target_control",
    }:
        return _predict_code(model.payload, model.coefficient, rows)
    if prediction.arm == "recursive_lib_abstain":
        macros = rebind_library(visible, library)
        eval_rows: Sequence[Mapping[str, float]] = rows
        if macros:
            injected = inject_macros(rows, macros)
            if injected is None:
                return None
            eval_rows = injected
        return _predict_code(model.payload, model.coefficient, eval_rows)
    if prediction.arm == "log_linear_ridge_abstain":
        if not isinstance(model.payload, list):
            return None
        return _ridge_predict(model.payload, rows, visible.variables)
    if prediction.arm == "knn_local_abstain":
        if not isinstance(model.payload, int):
            return None
        means, stds = _standardize(visible.train_rows, visible.variables)
        train_x = [_vec(row, visible.variables, means, stds) for row in visible.train_rows]
        values: list[float] = []
        for row in rows:
            value = _local_linear_predict(
                _vec(row, visible.variables, means, stds),
                train_x,
                visible.y_train,
                model.payload,
            )
            if value is None or not math.isfinite(value):
                return None
            values.append(value)
        return tuple(values)
    return None


def run_arm(
    name: str,
    visible: VisibleTask,
    tau: float,
    library: Sequence[Macro],
) -> Prediction:
    if name == "dim_symbolic_abstain":
        return search_dim_symbolic(visible, tau)
    if name == "recursive_lib_abstain":
        return search_recursive(visible, tau, library)
    if name == "log_linear_ridge_abstain":
        return search_ridge(visible, tau)
    if name == "knn_local_abstain":
        return search_knn(visible, tau)
    if name == "always_predict_no_abstain":
        return search_dim_symbolic(
            visible,
            tau,
            abstain_enabled=False,
            arm="always_predict_no_abstain",
        )
    if name == "shuffled_target_control":
        return search_dim_symbolic(visible, tau, arm="shuffled_target_control")
    raise ValueError(f"unknown arm {name}")
