"""Preregistered synthetic benchmark: golden weighting versus alternative controls.

The decision rules live in ``PREREGISTRATION.md``. This script applies them.
It does not read episodes, does not modify canonical C, and does not deploy.

Run from the repository root:

    python -m research.golden_weighting.run_benchmark --out research/golden_weighting/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, TypedDict

from research.golden_weighting.environments import (
    BOOTSTRAP_RESAMPLES,
    CHAPTER_ENVIRONMENTS,
    CHAPTER_SIGNS,
    ENVIRONMENT_NAMES,
    EVIDENCE_ENVIRONMENTS,
    FORGETTING,
    N_TRANSITIONS,
    NULL_K,
    NULL_SCALE,
    RIDGE,
    SEED_BOOTSTRAP,
    SEED_NULL,
    Transition,
    generate_all,
)
from research.golden_weighting.estimators import (
    OnlineLogLeastSquares,
    a_only,
    b_only,
    equal,
    golden,
    null_exponent_pairs,
    o_only,
    oracle,
    reversed_golden,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "environments.py",
    "estimators.py",
    "run_benchmark.py",
)
_DIRECTORY = Path(__file__).resolve().parent
_ESTIMATORS = (
    "golden",
    "equal",
    "reversed_golden",
    "a_only",
    "b_only",
    "o_only",
    "oracle",
    "adaptive",
)
_ORACLE_TOLERANCE = 1e-12


def verify_sha256sums(directory: Path | None = None) -> None:
    """Refuse to run when a hash-locked file has changed."""

    root = directory or _DIRECTORY
    listing = (root / "SHA256SUMS").read_text(encoding="utf-8")
    expected: dict[str, str] = {}
    for line in listing.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        digest, name = stripped.split(maxsplit=1)
        expected[name.strip()] = digest
    if set(expected) != set(HASHED_FILES):
        raise SystemExit("SHA256SUMS file list does not match the frozen benchmark set")
    for name in HASHED_FILES:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if expected[name] != digest:
            raise SystemExit(f"checksum mismatch for {name}")


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return math.fsum(values) / len(values)


def _sign(value: float) -> int:
    if value < 0.0:
        return -1
    if value > 0.0:
        return 1
    return 0


def squared_errors(
    predictions: list[float | None],
    targets: list[float | None],
) -> tuple[list[float], int]:
    """Squared errors on defined rows, plus the hold count.

    A prediction or target of None is a hold. It is omitted from the error
    list. An empty error list has an undefined mean, which the caller must
    leave as None rather than 0.0.
    """

    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length")
    errors: list[float] = []
    holds = 0
    for prediction, target in zip(predictions, targets):
        if (
            prediction is None
            or target is None
            or not math.isfinite(prediction)
            or not math.isfinite(target)
        ):
            holds += 1
            continue
        errors.append((prediction - target) ** 2)
    return errors, holds


def paired_differences(
    left: list[float | None],
    right: list[float | None],
    targets: list[float | None],
) -> tuple[list[float], int]:
    """Per-row (left squared error - right squared error) where all three are defined."""

    if not (len(left) == len(right) == len(targets)):
        raise ValueError("paired series must have the same length")
    differences: list[float] = []
    holds = 0
    for first, second, target in zip(left, right, targets):
        if (
            first is None
            or second is None
            or target is None
            or not math.isfinite(first)
            or not math.isfinite(second)
            or not math.isfinite(target)
        ):
            holds += 1
            continue
        differences.append((first - target) ** 2 - (second - target) ** 2)
    return differences, holds


def _percentile_type7(sorted_values: list[float], quantile: float) -> float:
    count = len(sorted_values)
    if count == 0:
        raise ValueError("percentile of an empty sample is undefined")
    if count == 1:
        return float(sorted_values[0])
    position = quantile * (count - 1)
    lower = math.floor(position)
    upper = min(lower + 1, count - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def bootstrap_mean_ci(
    values: list[float],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Paired percentile bootstrap 95% interval for the mean (Hyndman-Fan type 7)."""

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    count = len(values)
    if count == 0:
        return {
            "n": 0,
            "n_resamples": n_resamples,
            "seed": seed,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "includes_zero": None,
            "favors_equal": None,
            "favors_golden": None,
        }
    point = math.fsum(values) / count
    generator = random.Random(seed)
    replicates = [math.fsum(generator.choices(values, k=count)) / count for _ in range(n_resamples)]
    replicates.sort()
    low = _percentile_type7(replicates, 0.025)
    high = _percentile_type7(replicates, 0.975)
    return {
        "n": count,
        "n_resamples": n_resamples,
        "seed": seed,
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "includes_zero": bool(low <= 0.0 <= high),
        "favors_equal": bool(low > 0.0),
        "favors_golden": bool(high < 0.0),
    }


def _targets(rows: list[Transition]) -> list[float | None]:
    return [row.target for row in rows]


def score_environment(rows: list[Transition]) -> dict[str, list[float | None]]:
    """Prequential scores. Adaptive predicts before it updates."""

    model = OnlineLogLeastSquares(FORGETTING, RIDGE)
    columns: dict[str, list[float | None]] = {name: [] for name in _ESTIMATORS}
    for row in rows:
        predictions = {
            "golden": golden(row.observer, row.actor, row.bridge),
            "equal": equal(row.observer, row.actor, row.bridge),
            "reversed_golden": reversed_golden(row.observer, row.actor, row.bridge),
            "a_only": a_only(row.observer, row.actor, row.bridge),
            "b_only": b_only(row.observer, row.actor, row.bridge),
            "o_only": o_only(row.observer, row.actor, row.bridge),
            "oracle": oracle(row.observer, row.actor, row.bridge, row.alpha_star, row.beta_star),
            "adaptive": model.predict(row.observer, row.actor, row.bridge),
        }
        for name in _ESTIMATORS:
            columns[name].append(predictions[name])
        model.update(row.observer, row.actor, row.bridge, row.target)
    return columns


def _mse_block(
    columns: dict[str, list[float | None]],
    targets: list[float | None],
) -> dict[str, Any]:
    mse: dict[str, float | None] = {}
    holds: dict[str, int] = {}
    scored: dict[str, int] = {}
    for name in _ESTIMATORS:
        errors, hold_count = squared_errors(columns[name], targets)
        mse[name] = _mean(errors)
        holds[name] = hold_count
        scored[name] = len(errors)
    return {"mse": mse, "holds": holds, "scored": scored}


def _oracle_best(
    columns: dict[str, list[float | None]],
    targets: list[float | None],
) -> bool:
    oracle_predictions = columns["oracle"]
    for name in _ESTIMATORS:
        if name == "oracle":
            continue
        differences, _holds = paired_differences(oracle_predictions, columns[name], targets)
        # paired_differences is oracle squared error minus other squared error.
        # Oracle is best when that mean is <= tolerance (other is not lower).
        mean_gap = _mean(differences)
        if mean_gap is None or mean_gap > _ORACLE_TOLERANCE:
            return False
    return True


def _environment_report(
    name: str,
    rows: list[Transition],
    columns: dict[str, list[float | None]],
) -> dict[str, Any]:
    targets = _targets(rows)
    block = _mse_block(columns, targets)
    golden_mse = block["mse"]["golden"]
    equal_mse = block["mse"]["equal"]
    if golden_mse is None or equal_mse is None:
        gap = None
        sign = 0
    else:
        gap = golden_mse - equal_mse
        sign = _sign(gap)
    return {
        "environment": name,
        "n_transitions": len(rows),
        "input_undefined": sum(1 for row in rows if row.input_undefined),
        "mse": block["mse"],
        "holds": block["holds"],
        "scored": block["scored"],
        "golden_minus_equal": gap,
        "sign_golden_minus_equal": sign,
        "oracle_best": _oracle_best(columns, targets),
    }


def _h1_outcome(interval: dict[str, Any]) -> str:
    """Affirmative when the interval includes 0 or lies above 0 (equal better)."""

    if interval["ci_low"] is None or interval["ci_high"] is None:
        return "NOT_SUPPORTED"
    if interval["favors_golden"]:
        return "NOT_SUPPORTED"
    return "SUPPORTED"


def _evidence_rows(
    generated: dict[str, list[Transition]],
) -> list[Transition]:
    rows: list[Transition] = []
    for name in EVIDENCE_ENVIRONMENTS:
        rows.extend(generated[name])
    return rows


def _null_distribution(
    rows: list[Transition],
    pairs: list[tuple[float, float]],
) -> tuple[float | None, list[float | None]]:
    """Pooled golden MSE via lattice_c, and one MSE per random exponent pair."""

    golden_errors: list[float] = []
    logs: list[tuple[float, float, float, float]] = []
    for row in rows:
        prediction = golden(row.observer, row.actor, row.bridge)
        observed = row.observer
        acted = row.actor
        linked = row.bridge
        target = row.target
        if (
            prediction is None
            or observed is None
            or acted is None
            or linked is None
            or target is None
        ):
            continue
        golden_errors.append((prediction - target) ** 2)
        logs.append((math.log(observed), math.log(acted), math.log(linked), target))
    golden_mse = _mean(golden_errors)
    null_mses: list[float | None] = []
    for alpha, beta in pairs:
        total = 0.0
        counted = 0
        for log_o, log_a, log_b, target in logs:
            try:
                prediction = math.exp(log_o + alpha * log_a + beta * log_b)
            except OverflowError:
                continue
            if not math.isfinite(prediction):
                continue
            total += (prediction - target) ** 2
            counted += 1
        null_mses.append(total / counted if counted else None)
    return golden_mse, null_mses


def _h2_block(golden_mse: float | None, null_mses: list[float | None]) -> dict[str, Any]:
    defined = [value for value in null_mses if value is not None]
    undefined = len(null_mses) - len(defined)
    if golden_mse is None or not defined:
        return {
            "k": NULL_K,
            "defined_null_pairs": len(defined),
            "undefined_null_pairs": undefined,
            "golden_pooled_mse": golden_mse,
            "null_percentile": None,
            "count_strictly_better": None,
            "in_best_5_percent": None,
            "surprise": None,
            "outcome": "NOT_SUPPORTED",
            "null_min": None,
            "null_median": None,
            "null_max": None,
        }
    better = sum(1 for value in defined if value < golden_mse)
    percentile = 100.0 * better / NULL_K
    in_best = percentile <= 5.0
    ordered = sorted(defined)
    median = _percentile_type7(ordered, 0.5)
    return {
        "k": NULL_K,
        "scale": NULL_SCALE,
        "seed": SEED_NULL,
        "defined_null_pairs": len(defined),
        "undefined_null_pairs": undefined,
        "golden_pooled_mse": golden_mse,
        "null_percentile": percentile,
        "count_strictly_better": better,
        "in_best_5_percent": in_best,
        "surprise": in_best,
        "outcome": "NOT_SUPPORTED" if in_best else "SUPPORTED",
        "pending_replication": in_best,
        "null_min": ordered[0],
        "null_median": median,
        "null_max": ordered[-1],
    }


def _h3_block(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    per_environment: list[dict[str, Any]] = []
    matches = 0
    mismatches: list[dict[str, Any]] = []
    for name in CHAPTER_ENVIRONMENTS:
        observed = reports[name]["sign_golden_minus_equal"]
        expected = CHAPTER_SIGNS[name]
        matched = observed == expected
        if matched:
            matches += 1
        else:
            mismatches.append(
                {
                    "environment": name,
                    "expected_sign": expected,
                    "observed_sign": observed,
                    "golden_minus_equal": reports[name]["golden_minus_equal"],
                }
            )
        per_environment.append(
            {
                "environment": name,
                "expected_sign": expected,
                "observed_sign": observed,
                "golden_minus_equal": reports[name]["golden_minus_equal"],
                "matched": matched,
            }
        )
    return {
        "matches": matches,
        "required": len(CHAPTER_ENVIRONMENTS),
        "outcome": "SUPPORTED" if matches == len(CHAPTER_ENVIRONMENTS) else "NOT_SUPPORTED",
        "per_environment": per_environment,
        "mismatches": mismatches,
    }


class _PairedMeans(TypedDict):
    n: int | None
    adaptive: float | None
    golden: float | None
    equal: float | None


def _paired_means(
    columns: dict[str, list[float | None]],
    targets: list[float | None],
) -> _PairedMeans:
    """Means of squared error on rows where adaptive, golden, and equal are all defined."""

    totals = {"adaptive": 0.0, "golden": 0.0, "equal": 0.0}
    counted = 0
    for adaptive, gold, eq, target in zip(
        columns["adaptive"], columns["golden"], columns["equal"], targets
    ):
        if (
            adaptive is None
            or gold is None
            or eq is None
            or target is None
            or not math.isfinite(adaptive)
            or not math.isfinite(gold)
            or not math.isfinite(eq)
            or not math.isfinite(target)
        ):
            continue
        totals["adaptive"] += (adaptive - target) ** 2
        totals["golden"] += (gold - target) ** 2
        totals["equal"] += (eq - target) ** 2
        counted += 1
    if counted == 0:
        return {"n": None, "adaptive": None, "golden": None, "equal": None}
    return {
        "n": counted,
        "adaptive": totals["adaptive"] / counted,
        "golden": totals["golden"] / counted,
        "equal": totals["equal"] / counted,
    }


def _h4_block(
    columns_by_env: dict[str, dict[str, list[float | None]]],
    generated: dict[str, list[Transition]],
) -> dict[str, Any]:
    switching = _paired_means(columns_by_env["switching"], _targets(generated["switching"]))
    heavy = _paired_means(columns_by_env["heavy-noise"], _targets(generated["heavy-noise"]))

    def _wins(block: _PairedMeans) -> bool:
        adaptive = block["adaptive"]
        gold = block["golden"]
        eq = block["equal"]
        if adaptive is None or gold is None or eq is None:
            return False
        return adaptive < gold and adaptive < eq

    def _loses(block: _PairedMeans) -> bool:
        adaptive = block["adaptive"]
        gold = block["golden"]
        eq = block["equal"]
        if adaptive is None or gold is None or eq is None:
            return False
        return adaptive > gold and adaptive > eq

    wins_switching = _wins(switching)
    loses_heavy = _loses(heavy)
    return {
        "switching": {**switching, "beats_both_fixed": wins_switching},
        "heavy_noise": {**heavy, "loses_to_both_fixed": loses_heavy},
        "outcome": "SUPPORTED" if wins_switching and loses_heavy else "NOT_SUPPORTED",
    }


def _harness(
    reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    oracle_best = all(reports[name]["oracle_best"] for name in ENVIRONMENT_NAMES)
    golden_gap = reports["golden-target"]["golden_minus_equal"]
    golden_wins = (
        reports["golden-target"]["sign_golden_minus_equal"] == -1 and golden_gap is not None
    )
    balanced_mse = reports["balanced"]["mse"]
    equal_mse = balanced_mse["equal"]
    oracle_mse = balanced_mse["oracle"]
    equal_wins = (
        reports["balanced"]["sign_golden_minus_equal"] == 1
        and equal_mse is not None
        and oracle_mse is not None
        and equal_mse <= oracle_mse + _ORACLE_TOLERANCE
    )
    valid = oracle_best and golden_wins and equal_wins
    return {
        "oracle_best_everywhere": oracle_best,
        "golden_wins_golden_target": golden_wins,
        "equal_wins_balanced": equal_wins,
        "valid": valid,
        "check": "PASS" if valid else "FAIL",
    }


def _manifest_digest(pairs: list[tuple[float, float]]) -> str:
    payload = "\n".join(f"{alpha:.17g},{beta:.17g}" for alpha, beta in pairs)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_report() -> dict[str, Any]:
    """Run the frozen benchmark and apply the preregistered decision rules."""

    generated = generate_all()
    columns_by_env = {name: score_environment(rows) for name, rows in generated.items()}
    reports = {
        name: _environment_report(name, generated[name], columns_by_env[name])
        for name in ENVIRONMENT_NAMES
    }
    evidence = _evidence_rows(generated)
    pooled_differences: list[float] = []
    pooled_holds = 0
    for name in EVIDENCE_ENVIRONMENTS:
        differences, holds = paired_differences(
            columns_by_env[name]["golden"],
            columns_by_env[name]["equal"],
            _targets(generated[name]),
        )
        pooled_differences.extend(differences)
        pooled_holds += holds
    interval = bootstrap_mean_ci(pooled_differences)
    pairs = null_exponent_pairs(NULL_K, NULL_SCALE, SEED_NULL)
    golden_mse, null_mses = _null_distribution(evidence, pairs)
    harness = _harness(reports)
    h1_outcome = _h1_outcome(interval)
    h2 = _h2_block(golden_mse, null_mses)
    h3 = _h3_block(reports)
    h4 = _h4_block(columns_by_env, generated)
    evaluated = bool(harness["valid"])
    if not evaluated:
        h1_outcome = "NOT_EVALUATED"
        h2 = {**h2, "outcome": "NOT_EVALUATED"}
        h3 = {**h3, "outcome": "NOT_EVALUATED"}
        h4 = {**h4, "outcome": "NOT_EVALUATED"}
    h2 = {**h2, "evaluated": evaluated}
    h3 = {**h3, "evaluated": evaluated}
    h4 = {**h4, "evaluated": evaluated}
    h1_evaluated = evaluated
    return {
        "record_type": "RR",
        "status": "HYPOTHESIS_UNDER_TEST",
        "preregistration_id": "P-GW-017",
        "benchmark": "chapter_17_golden_vs_alternative_controls",
        "data": "synthetic",
        "episode_replay": False,
        "canonical_modified": False,
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "canonical_exponent_form_modified": False,
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "study_status": "HYPOTHESIS_UNDER_TEST",
        },
        "design": {
            "n_transitions": N_TRANSITIONS,
            "evidence_environments": list(EVIDENCE_ENVIRONMENTS),
            "excluded_from_h1_h2": [
                "golden-target",
                "switching",
                "heavy-noise",
            ],
            "null_k": NULL_K,
            "null_scale": NULL_SCALE,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": SEED_BOOTSTRAP,
            "forgetting": FORGETTING,
            "ridge": RIDGE,
        },
        "harness": harness,
        "h1": {
            "contrast": "pooled golden MSE minus equal MSE",
            "environments": list(EVIDENCE_ENVIRONMENTS),
            "excluded_positive_control": "golden-target",
            "paired_holds": pooled_holds,
            "interval": interval,
            "evaluated": h1_evaluated,
            "outcome": h1_outcome,
        },
        "h2": h2,
        "h3": h3,
        "h4": h4,
        "environments": [reports[name] for name in ENVIRONMENT_NAMES],
        "null_manifest_sha256": _manifest_digest(pairs),
        "null_pair_endpoints": {
            "first": {"alpha": pairs[0][0], "beta": pairs[0][1]},
            "last": {"alpha": pairs[-1][0], "beta": pairs[-1][1]},
        },
    }


def render_report(report: dict[str, Any]) -> str:
    """Deterministic JSON, with a trailing newline and sorted keys."""

    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def run() -> dict[str, Any]:
    """Verify the hash lock, then score the locked benchmark."""

    verify_sha256sums()
    first = render_report(build_report())
    second = render_report(build_report())
    if first != second:
        raise SystemExit("seeded benchmark is not byte-identical across two evaluations")
    loaded = json.loads(first)
    if not isinstance(loaded, dict):
        raise TypeError("report must be a JSON object")
    return loaded


def _print_summary(report: dict[str, Any]) -> None:
    harness = report["harness"]
    h2 = report["h2"]
    print(f"record: {report['record_type']} status: {report['status']}")
    print(f"harness: {harness['check']}")
    print(f"H1 outcome: {report['h1']['outcome']}")
    interval = report["h1"]["interval"]
    print(
        "H1 paired mean (golden - equal): "
        f"{interval['mean']}  CI [{interval['ci_low']}, {interval['ci_high']}]"
    )
    print(
        "H2 outcome: "
        f"{h2['outcome']}  null percentile: {h2['null_percentile']}  "
        f"surprise: {h2['surprise']}"
    )
    print(f"H3 outcome: {report['h3']['outcome']}  matches: {report['h3']['matches']}/4")
    for row in report["h3"]["per_environment"]:
        print(
            f"  {row['environment']}: sign {row['observed_sign']} "
            f"(expected {row['expected_sign']})  "
            f"golden - equal = {row['golden_minus_equal']}"
        )
    print(f"H4 outcome: {report['h4']['outcome']}")
    print(f"Lattice Law: {report['epistemic_status']['lattice_law']}")
    print(f"scalar-phi form: {report['epistemic_status']['scalar_phi_formula']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Chapter 17 golden-weighting benchmark.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write deterministic results JSON to this path.",
    )
    args = parser.parse_args(argv)
    report = run()
    rendered = render_report(report)
    _print_summary(report)
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
