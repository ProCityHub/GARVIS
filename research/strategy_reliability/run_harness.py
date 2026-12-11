"""Preregistered synthetic Bernoulli benchmark for strategy reliability.

FROZEN counts and ONLINE-updated counts are simulated, scored, and reported
as separate blocks. They are never averaged into a pooled primary endpoint.

The book's 20/20 illustration stays HYPOTHESIS_UNDER_TEST. This script does
not read episodes, does not import lattice runtime code, and does not deploy.

Run from the repository root:

    python -m research.strategy_reliability.run_harness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, NamedTuple

from research.strategy_reliability.calibration import (
    BOOK_ORACLE_FLOOR,
    DEFAULT_ALPHA,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_ECE_BINS,
    DEFAULT_POWER_TARGET,
    PRIMARY_H2_FORECAST,
    PRIMARY_H2_TRUE_P,
    book_oracle_floor_check,
    bootstrap_mean_ci,
    brier_score,
    count_undefined,
    expected_calibration_error,
    h2_power,
    minimum_n_for_power,
    murphy_decomposition,
    reliability_slope_intercept,
)
from research.strategy_reliability.estimators import (
    base_rate,
    constant_base_rate,
    constant_half,
    jeffreys,
    laplace,
    mle,
    shifted_probability,
    shuffled_label_predictor,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "manifest.json",
    "estimators.py",
    "calibration.py",
    "run_harness.py",
)
_DIRECTORY = Path(__file__).resolve().parent


class Trial(NamedTuple):
    """One scored forecast. ``n_before`` is the count used to form it."""

    stream: str
    true_p: float
    n_before: int
    successes: int
    outcome: int
    laplace: float
    mle: float | None
    jeffreys: float


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be an integer")


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _as_floats(value: Any, name: str) -> list[float]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return [_as_float(item, name) for item in value]


def _as_ints(value: Any, name: str) -> list[int]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return [_as_int(item, name) for item in value]


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    """Load the frozen manifest. The file, not the caller, owns the seeds."""

    manifest_path = path or (_DIRECTORY / "manifest.json")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("manifest must be a JSON object")
    return raw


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
        raise SystemExit("SHA256SUMS file list does not match the frozen harness set")
    for name in HASHED_FILES:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if expected[name] != digest:
            raise SystemExit(f"checksum mismatch for {name}")


def _bernoulli(generator: random.Random, probability: float) -> int:
    return 1 if generator.random() < probability else 0


def _binomial(generator: random.Random, trials: int, probability: float) -> int:
    if trials == 0:
        return 0
    return sum(_bernoulli(generator, probability) for _ in range(trials))


def _trial(
    stream: str,
    true_p: float,
    n_before: int,
    successes: int,
    outcome: int,
) -> Trial:
    return Trial(
        stream=stream,
        true_p=true_p,
        n_before=n_before,
        successes=successes,
        outcome=outcome,
        laplace=laplace(successes, n_before),
        mle=mle(successes, n_before),
        jeffreys=jeffreys(successes, n_before),
    )


def simulate_frozen(manifest: dict[str, Any], generator: random.Random) -> list[Trial]:
    """Frozen histories. Loop order is n, then p, then replicate."""

    trials: list[Trial] = []
    for n_before in _as_ints(manifest["frozen_n_grid"], "frozen_n_grid"):
        for true_p in _as_floats(manifest["p_grid"], "p_grid"):
            for _ in range(_as_int(manifest["replicates_per_cell"], "replicates_per_cell")):
                successes = _binomial(generator, n_before, true_p)
                outcome = _bernoulli(generator, true_p)
                trials.append(_trial("frozen", true_p, n_before, successes, outcome))
    return trials


def simulate_online(manifest: dict[str, Any], generator: random.Random) -> list[Trial]:
    """Prequential histories. The count updates only after the outcome is scored."""

    trials: list[Trial] = []
    sequences = _as_int(manifest["online_sequences_per_p"], "online_sequences_per_p")
    length = _as_int(manifest["online_length"], "online_length")
    for true_p in _as_floats(manifest["p_grid"], "p_grid"):
        for _ in range(sequences):
            successes = 0
            for n_before in range(length):
                outcome = _bernoulli(generator, true_p)
                trials.append(_trial("online", true_p, n_before, successes, outcome))
                successes += outcome
    return trials


def _select(trials: list[Trial], n_min: int, n_max: int | None) -> list[Trial]:
    selected: list[Trial] = []
    for trial in trials:
        if trial.n_before < n_min:
            continue
        if n_max is not None and trial.n_before > n_max:
            continue
        selected.append(trial)
    return selected


def _stream_block(trials: list[Trial]) -> dict[str, Any]:
    outcomes = [trial.outcome for trial in trials]
    laplace_forecasts: list[float | None] = [trial.laplace for trial in trials]
    mle_forecasts: list[float | None] = [trial.mle for trial in trials]
    jeffreys_forecasts: list[float | None] = [trial.jeffreys for trial in trials]
    recalibration = reliability_slope_intercept(laplace_forecasts, outcomes)
    return {
        "n_trials": len(trials),
        "laplace_brier": brier_score(laplace_forecasts, outcomes),
        "mle_brier": brier_score(mle_forecasts, outcomes),
        "jeffreys_brier": brier_score(jeffreys_forecasts, outcomes),
        "undefined_mle": count_undefined(mle_forecasts),
        "ece_laplace": expected_calibration_error(laplace_forecasts, outcomes),
        "murphy_laplace": murphy_decomposition(laplace_forecasts, outcomes),
        "reliability_laplace": {
            "intercept": recalibration["intercept"],
            "slope": recalibration["slope"],
            "slope_p_value": recalibration["slope_p_value"],
            "converged": recalibration["converged"],
            "undefined_count": recalibration["undefined_count"],
        },
    }


def _paired_differences(trials: list[Trial]) -> tuple[list[float], int]:
    differences: list[float] = []
    undefined = 0
    for trial in trials:
        if trial.mle is None:
            undefined += 1
            continue
        laplace_loss = (trial.laplace - trial.outcome) ** 2
        mle_loss = (trial.mle - trial.outcome) ** 2
        differences.append(laplace_loss - mle_loss)
    return differences, undefined


def _empirical_label(affirmative: bool) -> str:
    if affirmative:
        return "SUPPORTED"
    return "NOT_SUPPORTED"


def _h1_block(trials: list[Trial], manifest: dict[str, Any]) -> dict[str, Any]:
    n_min = _as_int(manifest["h1_n_min_paired"], "h1_n_min_paired")
    n_max = _as_int(manifest["h1_n_max"], "h1_n_max")
    paired = _select(trials, n_min, n_max)
    differences, undefined = _paired_differences(paired)
    seeds = manifest["seeds"]
    if not isinstance(seeds, dict):
        raise TypeError("seeds must be an object")
    interval = bootstrap_mean_ci(
        differences,
        n_resamples=_as_int(manifest["bootstrap_resamples"], "bootstrap_resamples"),
        seed=_as_int(seeds["bootstrap"], "seeds.bootstrap"),
    )
    excludes = interval["excludes_zero"]
    affirmative = excludes is True
    return {
        "stream": "frozen",
        "online_included": False,
        "n_min": n_min,
        "n_max": n_max,
        "contrast": "brier_laplace_minus_brier_mle",
        "n_pairs": len(differences),
        "undefined_mle_in_slice": undefined,
        "mean": interval["mean"],
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "ci_excludes_zero": excludes,
        "bootstrap_resamples": interval["n_resamples"],
        "bootstrap_seed": interval["seed"],
        "outcome": _empirical_label(affirmative),
    }


def _h2_block(manifest: dict[str, Any]) -> dict[str, Any]:
    true_p = _as_float(manifest["h2_true_p"], "h2_true_p")
    forecast = _as_float(manifest["h2_forecast"], "h2_forecast")
    alpha = _as_float(manifest["alpha"], "alpha")
    target = _as_float(manifest["power_target"], "power_target")
    minimum_n = minimum_n_for_power(true_p, forecast, target, alpha)
    if minimum_n is None:
        return {
            "true_p": true_p,
            "forecast": forecast,
            "alpha": alpha,
            "power_target": target,
            "test": "ece_z",
            "minimum_n": None,
            "power_at_minimum_n": None,
            "power_at_minimum_n_minus_one": None,
            "outcome": _empirical_label(False),
        }
    power_at_n = h2_power(minimum_n, true_p, forecast, alpha)
    power_below = None if minimum_n == 1 else h2_power(minimum_n - 1, true_p, forecast, alpha)
    previous_ok = minimum_n == 1 or (power_below is not None and power_below < target)
    affirmative = power_at_n is not None and power_at_n >= target and previous_ok
    return {
        "true_p": true_p,
        "forecast": forecast,
        "alpha": alpha,
        "power_target": target,
        "test": "ece_z",
        "minimum_n": minimum_n,
        "power_at_minimum_n": power_at_n,
        "power_at_minimum_n_minus_one": power_below,
        "outcome": _empirical_label(affirmative),
    }


def _score_or_none(
    forecasts: list[float] | None,
    outcomes: list[int],
) -> float | None:
    if forecasts is None:
        return None
    return brier_score(forecasts, outcomes)


def _h3_block(trials: list[Trial], manifest: dict[str, Any]) -> dict[str, Any]:
    n_min = _as_int(manifest["h1_n_min_paired"], "h1_n_min_paired")
    n_max = _as_int(manifest["h1_n_max"], "h1_n_max")
    rows = _select(trials, n_min, n_max)
    outcomes = [trial.outcome for trial in rows]
    oracle = [trial.true_p for trial in rows]
    laplace_forecasts = [trial.laplace for trial in rows]
    mle_forecasts: list[float | None] = [trial.mle for trial in rows]
    jeffreys_forecasts = [trial.jeffreys for trial in rows]
    half = constant_half(len(rows))
    base_forecasts = constant_base_rate(outcomes)
    seeds = manifest["seeds"]
    if not isinstance(seeds, dict):
        raise TypeError("seeds must be an object")
    shuffled = shuffled_label_predictor(
        oracle, _as_int(seeds["shuffled_labels"], "seeds.shuffled_labels")
    )
    injected_plus = [shifted_probability(trial.true_p, 0.10) for trial in rows]
    injected_minus = [shifted_probability(trial.true_p, -0.10) for trial in rows]
    scores: dict[str, float | None] = {
        "oracle": brier_score(oracle, outcomes),
        "laplace": brier_score(laplace_forecasts, outcomes),
        "mle": brier_score(mle_forecasts, outcomes),
        "jeffreys": brier_score(jeffreys_forecasts, outcomes),
        "constant_half": brier_score(half, outcomes),
        "base_rate": _score_or_none(base_forecasts, outcomes),
        "shuffled_label": brier_score(shuffled, outcomes),
        "injected_plus_0_10": brier_score(injected_plus, outcomes),
        "injected_minus_0_10": brier_score(injected_minus, outcomes),
    }
    defined_scores = [score for score in scores.values() if score is not None]
    oracle_score = scores["oracle"]
    base_score = scores["base_rate"]
    half_score = scores["constant_half"]
    shuffled_score = scores["shuffled_label"]
    oracle_is_best = oracle_score is not None and all(
        oracle_score <= score + 1e-12 for score in defined_scores
    )
    half_does_not_beat_base_rate = (
        half_score is not None and base_score is not None and half_score + 1e-12 >= base_score
    )
    shuffled_does_not_beat_base_rate = (
        shuffled_score is not None
        and base_score is not None
        and shuffled_score + 1e-12 >= base_score
    )
    affirmative = (
        oracle_is_best and half_does_not_beat_base_rate and shuffled_does_not_beat_base_rate
    )
    reported_base_rate = base_rate(outcomes)
    return {
        "stream": "frozen",
        "n_min": n_min,
        "n_max": n_max,
        "n_trials": len(rows),
        "outcome_base_rate": reported_base_rate,
        "brier": scores,
        "oracle_is_best": oracle_is_best,
        "constant_half_does_not_beat_base_rate": half_does_not_beat_base_rate,
        "shuffled_label_does_not_beat_base_rate": shuffled_does_not_beat_base_rate,
        "outcome": _empirical_label(affirmative),
    }


def _cell_rows(trials: list[Trial]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, int], list[Trial]] = {}
    for trial in trials:
        grouped.setdefault((trial.true_p, trial.n_before), []).append(trial)
    rows: list[dict[str, Any]] = []
    for true_p, n_before in sorted(grouped):
        block = _stream_block(grouped[(true_p, n_before)])
        block["true_p"] = true_p
        block["n_before"] = n_before
        rows.append(block)
    return rows


def _json_ready(value: Any) -> Any:
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError("non-finite float in report")
        return round(value, 10)
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported report value {type(value)!r}")


def _book_illustration(manifest: dict[str, Any]) -> dict[str, Any]:
    book = manifest["book_20_of_20"]
    if not isinstance(book, dict):
        raise TypeError("book_20_of_20 must be an object")
    successes = _as_int(book["successes"], "book_20_of_20.successes")
    trials = _as_int(book["trials"], "book_20_of_20.trials")
    floor = book_oracle_floor_check(_as_float(book["oracle_floor"], "book_20_of_20.oracle_floor"))
    return {
        "successes": successes,
        "trials": trials,
        "laplace": laplace(successes, trials),
        "mle": mle(successes, trials),
        "jeffreys": jeffreys(successes, trials),
        "status": book["status"],
        "marked_calibrated": False,
        "jensen_floor": floor,
    }


def build_report(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the frozen benchmark and apply the preregistered decision rules."""

    frozen_manifest = manifest or load_manifest()
    seeds = frozen_manifest["seeds"]
    if not isinstance(seeds, dict):
        raise TypeError("seeds must be an object")
    frozen_trials = simulate_frozen(
        frozen_manifest, random.Random(_as_int(seeds["frozen"], "seeds.frozen"))
    )
    online_trials = simulate_online(
        frozen_manifest, random.Random(_as_int(seeds["online"], "seeds.online"))
    )
    h1_max = _as_int(frozen_manifest["h1_n_max"], "h1_n_max")
    frozen_small = _select(frozen_trials, 0, h1_max)
    frozen_zero = _select(frozen_trials, 0, 0)
    frozen_large = [trial for trial in frozen_trials if trial.n_before == 200]
    online_small = _select(online_trials, 0, h1_max)
    separation_ok = bool(frozen_trials) and bool(online_trials)
    report = {
        "preregistration_id": frozen_manifest["id"],
        "benchmark": frozen_manifest["benchmark"],
        "episode_replay": frozen_manifest["episode_replay"],
        "pooled": False,
        "epistemic_status": {
            "lattice_law": frozen_manifest["lattice_law_status"],
            "scalar_phi_formula": frozen_manifest["scalar_phi_status"],
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "canonical_exponent_form_modified": False,
            "book_20_of_20": "HYPOTHESIS_UNDER_TEST",
            "book_20_of_20_marked_calibrated": False,
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
        },
        "book_20_of_20": _book_illustration(frozen_manifest),
        "h1": _h1_block(frozen_trials, frozen_manifest),
        "h2": _h2_block(frozen_manifest),
        "h3": _h3_block(frozen_trials, frozen_manifest),
        "frozen": {
            "n_le_10": _stream_block(frozen_small),
            "n_eq_0": _stream_block(frozen_zero),
            "n_eq_200": _stream_block(frozen_large),
            "cells": _cell_rows(frozen_trials),
        },
        "online": {
            "n_before_le_10": _stream_block(online_small),
            "all_prequential": _stream_block(online_trials),
        },
        "separation": {
            "frozen_trials": len(frozen_trials),
            "online_trials": len(online_trials),
            "pooled": False,
            "check": "PASS" if separation_ok else "FAIL",
        },
        "constants_echo": {
            "bootstrap_resamples": DEFAULT_BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
            "ece_bins": DEFAULT_ECE_BINS,
            "alpha": DEFAULT_ALPHA,
            "power_target": DEFAULT_POWER_TARGET,
            "h2_true_p": PRIMARY_H2_TRUE_P,
            "h2_forecast": PRIMARY_H2_FORECAST,
            "oracle_floor": BOOK_ORACLE_FLOOR,
        },
    }
    ready = _json_ready(report)
    if not isinstance(ready, dict):
        raise TypeError("report must be a JSON object")
    return ready


def render_report(report: dict[str, Any]) -> str:
    """Deterministic JSON, with a trailing newline and sorted keys."""

    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def run(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify the hash lock, then score the locked manifest.

    A caller-supplied manifest that differs from the hash-locked file is
    refused. It is not scored under the preregistration id.
    """

    verify_sha256sums()
    locked = load_manifest()
    if manifest is not None and manifest != locked:
        raise ValueError("caller-supplied manifest differs from the hash-locked manifest")
    return build_report(locked)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the strategy-reliability harness.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)
    report = run()
    rendered = render_report(report)
    minimum_n = report["h2"]["minimum_n"]
    print(f"H2 minimum N: {minimum_n}")
    print(f"H1 outcome: {report['h1']['outcome']}")
    print(f"H2 outcome: {report['h2']['outcome']}")
    print(f"H3 outcome: {report['h3']['outcome']}")
    print(f"Book 20/20 status: {report['epistemic_status']['book_20_of_20']}")
    print(f"Lattice Law: {report['epistemic_status']['lattice_law']}")
    print(f"Pooled: {report['pooled']}")
    print(rendered, end="")
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
