"""Preregistered prediction-error curve.

The default filer is a temporary synthetic directory. A caller-supplied
``--filer-dir`` is read and not written. Real-episode labels are withheld
when the synthetic controls fail.

Run from the repository root:

    python -m research.prediction_error_curve.run_curve
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from research.prediction_error_curve.analysis import (
    ALPHA,
    BENCHMARK_N,
    BOOTSTRAP_SEED,
    FALSE_POSITIVE_SEED,
    FPR_REPLICATES,
    LEAKAGE_SEED,
    LEAKAGE_TOLERANCE,
    LEARNING_STREAM_SEED,
    N_BOOTSTRAP,
    N_GRID,
    N_PERMUTATIONS,
    NONLEARNING_STREAM_SEED,
    OUTCOME_AFFIRMED,
    OUTCOME_INSUFFICIENT,
    PERMUTATION_SEED,
    POWER_REPLICATES,
    POWER_SEED,
    POWER_TARGET,
    evaluate_scored_rows,
    exclusion_counts,
    joint_h1_rejects,
    json_ready,
    leakage_check,
    stream_seed,
)
from research.prediction_error_curve.extract import Observation, iter_observations, open_filer
from research.prediction_error_curve.simulate import (
    SIGMA0,
    absolute_errors,
    copied_stream,
    synthetic_stream,
    write_episodes,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "extract.py",
    "analysis.py",
    "simulate.py",
    "run_curve.py",
)
_DIRECTORY = Path(__file__).resolve().parent
_LEAKAGE_N = 6
_MODEL_ONLY_N = 2
_WORKERS = min(4, os.cpu_count() or 1)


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


def render_report(report: Mapping[str, Any]) -> str:
    """Deterministic JSON with a trailing newline and sorted keys."""

    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def run(filer_dir: Path | None = None) -> dict[str, Any]:
    """Verify the hash lock, run the controls, then read ``filer_dir`` if given."""

    verify_sha256sums()
    if filer_dir is not None:
        filer_path = Path(filer_dir)
        if not filer_path.is_dir():
            raise FileNotFoundError(f"episode directory does not exist: {filer_path}")
    else:
        filer_path = None
    controls = _controls()
    holds = _controls_hold(controls)
    recorded: dict[str, Any]
    if filer_path is None:
        recorded = {
            "evaluated": False,
            "withheld": True,
            "reason": "no_recorded_filer",
        }
    elif not holds:
        recorded = {
            "evaluated": False,
            "withheld": True,
            "reason": "harness_invalid",
        }
    else:
        recorded = _recorded(open_filer(filer_path), minimum_n=controls["minimum_n"])
    report = {
        "preregistration_id": "P-PEC-001",
        "pooled": False,
        "harness_status": "VALID" if holds else "INVALID",
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "canonical_score_modified": False,
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "prediction_error_claim": _claim(recorded),
        },
        "constants": {
            "benchmark_n": BENCHMARK_N,
            "n_grid": list(N_GRID),
            "n_permutations": N_PERMUTATIONS,
            "n_bootstrap": N_BOOTSTRAP,
            "power_replicates": POWER_REPLICATES,
            "fpr_replicates": FPR_REPLICATES,
            "power_target": POWER_TARGET,
            "sigma0": SIGMA0,
            "leakage_tolerance": LEAKAGE_TOLERANCE,
            "alpha": ALPHA,
            "seeds": {
                "learning_stream": LEARNING_STREAM_SEED,
                "nonlearning_stream": NONLEARNING_STREAM_SEED,
                "permutation": PERMUTATION_SEED,
                "bootstrap": BOOTSTRAP_SEED,
                "power": POWER_SEED,
                "false_positive": FALSE_POSITIVE_SEED,
                "leakage": LEAKAGE_SEED,
            },
        },
        "h3": controls,
        "recorded_episodes": recorded,
    }
    ready = json_ready(report)
    if not isinstance(ready, dict):
        raise TypeError("report must be a JSON object")
    return ready


def _claim(recorded: Mapping[str, Any]) -> str:
    if recorded.get("evaluated") is not True:
        return "not_made"
    empirical = recorded.get("empirical")
    if not isinstance(empirical, Mapping):
        return "not_made"
    if empirical.get("h1") == OUTCOME_AFFIRMED and empirical.get("h2") == OUTCOME_AFFIRMED:
        return "preregistered_decrease_on_recorded_empirical_episodes"
    return "not_made"


def _controls() -> dict[str, Any]:
    benchmark = _benchmark_filer()
    leakage = _leakage_filer()
    powers, minimum_n, power_at_minimum, smaller = _power_search()
    power_at_benchmark = _lookup_power(powers, BENCHMARK_N)
    if power_at_benchmark is None:
        power_at_benchmark = _rejection_rate(
            BENCHMARK_N,
            learning=True,
            base_seed=POWER_SEED,
            replicates=POWER_REPLICATES,
        )
        powers.append({"n": BENCHMARK_N, "power": power_at_benchmark})
    fpr_at_benchmark = _rejection_rate(
        BENCHMARK_N,
        learning=False,
        base_seed=FALSE_POSITIVE_SEED,
        replicates=FPR_REPLICATES,
    )
    if minimum_n == BENCHMARK_N:
        fpr_at_minimum = fpr_at_benchmark
    elif minimum_n is None:
        fpr_at_minimum = None
    else:
        fpr_at_minimum = _rejection_rate(
            minimum_n,
            learning=False,
            base_seed=FALSE_POSITIVE_SEED,
            replicates=FPR_REPLICATES,
        )
    return {
        "benchmark_n": BENCHMARK_N,
        "minimum_n": minimum_n,
        "power_at_minimum_n": power_at_minimum,
        "power_at_benchmark_n": power_at_benchmark,
        "false_positive_rate_at_minimum_n": fpr_at_minimum,
        "false_positive_rate_at_benchmark_n": fpr_at_benchmark,
        "smaller_grid_point": smaller,
        "power_grid": powers,
        "positive_control": benchmark,
        "leakage_control": leakage,
        "sigma_model": {
            "learning": "SIGMA0 / sqrt(t)",
            "nonlearning": "SIGMA0",
            "sigma0": SIGMA0,
        },
    }


def _controls_hold(controls: Mapping[str, Any]) -> bool:
    positive = controls["positive_control"]
    leakage = controls["leakage_control"]
    minimum_n = controls["minimum_n"]
    smaller = controls["smaller_grid_point"]
    if not isinstance(positive, Mapping) or not isinstance(leakage, Mapping):
        return False
    if positive.get("extract_matches_generator") is not True:
        return False
    if positive.get("h1") != OUTCOME_AFFIRMED:
        return False
    if positive.get("predict_frozen_before_act") is not True:
        return False
    if positive.get("saw_raw_post") is not False:
        return False
    if positive.get("pooled") is not False:
        return False
    if leakage.get("leaky") is not True:
        return False
    if leakage.get("saw_raw_post") is not True:
        return False
    if leakage.get("matches_generator") is not True:
        return False
    if leakage.get("n") != _LEAKAGE_N:
        return False
    mae = leakage.get("mae")
    if not isinstance(mae, float) or mae > LEAKAGE_TOLERANCE:
        return False
    if leakage.get("predict_frozen_before_act") is not True:
        return False
    if not isinstance(minimum_n, int):
        return False
    power_min = controls["power_at_minimum_n"]
    power_bench = controls["power_at_benchmark_n"]
    if not isinstance(power_min, float) or power_min < POWER_TARGET:
        return False
    if not isinstance(power_bench, float) or power_bench < POWER_TARGET:
        return False
    if isinstance(smaller, Mapping):
        smaller_power = smaller.get("power")
        if not isinstance(smaller_power, float) or smaller_power >= POWER_TARGET:
            return False
    fpr_min = controls["false_positive_rate_at_minimum_n"]
    fpr_bench = controls["false_positive_rate_at_benchmark_n"]
    if not isinstance(fpr_min, float) or fpr_min > ALPHA:
        return False
    if not isinstance(fpr_bench, float) or fpr_bench > ALPHA:
        return False
    return True


def _lookup_power(powers: Sequence[Mapping[str, Any]], n: int) -> float | None:
    for row in powers:
        if row.get("n") == n and isinstance(row.get("power"), float):
            return float(row["power"])
    return None


def _power_search() -> tuple[list[dict[str, Any]], int | None, float | None, dict[str, Any] | None]:
    powers: list[dict[str, Any]] = []
    minimum_n: int | None = None
    power_at_minimum: float | None = None
    smaller: dict[str, Any] | None = None
    previous: dict[str, Any] | None = None
    for n in N_GRID:
        if minimum_n is not None and n != BENCHMARK_N:
            continue
        power = _rejection_rate(
            n,
            learning=True,
            base_seed=POWER_SEED,
            replicates=POWER_REPLICATES,
        )
        powers.append({"n": n, "power": power})
        if minimum_n is None:
            if power >= POWER_TARGET:
                minimum_n = n
                power_at_minimum = power
                smaller = previous
            else:
                previous = {"n": n, "power": power}
        if n == BENCHMARK_N and minimum_n is not None:
            break
    return powers, minimum_n, power_at_minimum, smaller


def _rejection_rate(n: int, *, learning: bool, base_seed: int, replicates: int) -> float:
    specs = [
        (n, learning, stream_seed(base_seed, n, replicate, learning=learning), replicate)
        for replicate in range(replicates)
    ]
    if _WORKERS == 1 or replicates == 1:
        hits = sum(_replicate_rejects(spec) for spec in specs)
    else:
        with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
            hits = sum(pool.map(_replicate_rejects, specs))
    return hits / replicates


def _replicate_rejects(spec: tuple[int, bool, int, int]) -> bool:
    n, learning, data_seed, replicate = spec
    episodes = synthetic_stream(n, learning=learning, seed=data_seed)
    times = [float(episode.t) for episode in episodes]
    return joint_h1_rejects(
        times,
        absolute_errors(episodes),
        n=n,
        replicate=replicate,
        perm_base=PERMUTATION_SEED,
    )


def _benchmark_filer() -> dict[str, Any]:
    episodes = synthetic_stream(BENCHMARK_N, learning=True, seed=LEARNING_STREAM_SEED)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        write_episodes(
            root,
            episodes,
            cycle_prefix="learn",
            saw_raw_post=False,
            model_only=_MODEL_ONLY_N,
        )
        observations = list(iter_observations(open_filer(root)))
    empirical = _scored(observations, "EMPIRICAL")
    model_only = [
        row for row in observations if row.lane == "MODEL_ONLY" and row.exclusion_reason is None
    ]
    matched = _matches_generator(empirical, episodes)
    freeze_ok = bool(empirical) and all(row.predict_frozen_before_act for row in empirical)
    saw_post = any(row.saw_raw_post for row in empirical)
    scored = evaluate_scored_rows(
        [_row_payload(row) for row in empirical],
        minimum_n=2,
    )
    return {
        "origin": "synthetic_learning_stream",
        "n_empirical": len(empirical),
        "n_model_only": len(model_only),
        "extract_matches_generator": matched,
        "predict_frozen_before_act": freeze_ok,
        "saw_raw_post": saw_post,
        "pooled": False,
        "exclusion_counts": exclusion_counts([row.exclusion_reason for row in observations]),
        "h1": scored["h1"],
        "h2": scored["h2"],
        "empirical": scored,
        "model_only_scored": sum(
            1 for row in model_only if row.frozen is not None and row.measured is not None
        ),
    }


def _leakage_filer() -> dict[str, Any]:
    episodes = copied_stream(_LEAKAGE_N)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        write_episodes(root, episodes, cycle_prefix="leak", saw_raw_post=True, model_only=0)
        observations = list(iter_observations(open_filer(root)))
    scored = _scored(observations, "EMPIRICAL")
    matched = _matches_generator(scored, episodes)
    observed_saw_post = bool(scored) and all(row.saw_raw_post for row in scored)
    extracted_errors = [
        abs(row.measured["C"] - row.frozen["C"])
        for row in scored
        if row.measured is not None and row.frozen is not None
    ]
    generated_errors = [abs(episode.measured_c - episode.frozen_c) for episode in episodes]
    check = leakage_check(extracted_errors, saw_raw_post=observed_saw_post)
    in_memory = leakage_check(generated_errors, saw_raw_post=True)
    return {
        "n": len(scored),
        "matches_generator": matched and _close_series(extracted_errors, generated_errors),
        "mae": check["mae"],
        "leaky": bool(
            matched
            and len(scored) == len(episodes)
            and observed_saw_post
            and check["leaky"] is True
            and in_memory["leaky"] is True
        ),
        "in_memory_mae": in_memory["mae"],
        "tolerance": LEAKAGE_TOLERANCE,
        "predict_frozen_before_act": bool(scored)
        and all(row.predict_frozen_before_act for row in scored),
        "saw_raw_post": observed_saw_post,
    }


def _recorded(filer: Any, *, minimum_n: int | None) -> dict[str, Any]:
    observations = list(iter_observations(filer))
    empirical_rows = _scored(observations, "EMPIRICAL")
    model_rows = _scored(observations, "MODEL_ONLY")
    if any(not row.predict_frozen_before_act for row in empirical_rows):
        return {
            "evaluated": False,
            "withheld": True,
            "reason": "predict_not_frozen_on_scored_row",
        }
    empirical = evaluate_scored_rows(
        [_row_payload(row) for row in empirical_rows],
        minimum_n=minimum_n,
    )
    model_only = evaluate_scored_rows(
        [_row_payload(row) for row in model_rows],
        minimum_n=minimum_n,
    )
    return {
        "evaluated": True,
        "withheld": False,
        "reason": None,
        "pooled": False,
        "exclusion_counts": exclusion_counts([row.exclusion_reason for row in observations]),
        "n_empirical_scored": len(empirical_rows),
        "n_model_only_scored": len(model_rows),
        "n_model_only_lane": sum(1 for row in observations if row.lane == "MODEL_ONLY"),
        "empirical": empirical,
        "model_only": model_only,
        "h1": empirical["h1"],
        "h2": empirical["h2"],
        "outcome_when_below_minimum_n": OUTCOME_INSUFFICIENT,
    }


def _scored(observations: Sequence[Observation], lane: str) -> list[Observation]:
    return [
        row
        for row in observations
        if row.lane == lane
        and row.exclusion_reason is None
        and row.frozen is not None
        and row.measured is not None
    ]


def _row_payload(row: Observation) -> dict[str, Any]:
    if row.frozen is None or row.measured is None:
        raise ValueError("a scored row needs frozen and measured values")
    return {"t": row.t, "frozen": dict(row.frozen), "measured": dict(row.measured)}


def _close_series(left: Sequence[float], right: Sequence[float]) -> bool:
    if len(left) != len(right):
        return False
    return all(
        math.isclose(first, second, rel_tol=1e-12, abs_tol=0.0)
        for first, second in zip(left, right, strict=True)
    )


def _matches_generator(rows: Sequence[Observation], episodes: Sequence[Any]) -> bool:
    if len(rows) != len(episodes):
        return False
    for row, episode in zip(rows, episodes, strict=True):
        if row.frozen is None or row.measured is None:
            return False
        pairs = (
            (row.measured["O"], episode.measured_o),
            (row.measured["A"], episode.measured_a),
            (row.measured["B"], episode.measured_b),
            (row.measured["C"], episode.measured_c),
            (row.frozen["O"], episode.frozen_o),
            (row.frozen["A"], episode.frozen_a),
            (row.frozen["B"], episode.frozen_b),
            (row.frozen["C"], episode.frozen_c),
        )
        for left, right in pairs:
            if not math.isclose(left, right, rel_tol=1e-12, abs_tol=0.0):
                return False
    return True


def _refuse_output_inside_filer(output: Path, filer_dir: Path | None) -> None:
    """Refuse a report path that resolves inside the episode directory."""

    if filer_dir is None:
        return
    filer_root = Path(filer_dir).resolve()
    candidate = Path(output)
    if candidate.exists() or candidate.is_symlink():
        resolved = candidate.resolve()
    else:
        parent = candidate.parent
        parent_resolved = parent.resolve() if parent.exists() or parent.is_symlink() else parent
        resolved = parent_resolved / candidate.name
    try:
        resolved.relative_to(filer_root)
    except ValueError:
        return
    raise SystemExit("refusing to write the report inside the episode directory")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the prediction-error curve.")
    parser.add_argument(
        "--filer-dir",
        type=Path,
        default=None,
        help="Existing episode directory. Omit to score a temporary synthetic filer only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for results.json. The summary is always printed.",
    )
    args = parser.parse_args(argv)
    if args.output is not None:
        _refuse_output_inside_filer(args.output, args.filer_dir)
    report = run(args.filer_dir)
    rendered = render_report(report)
    h3 = report["h3"]
    recorded = report["recorded_episodes"]
    print(f"Harness: {report['harness_status']}")
    print(f"H3 minimum N: {h3['minimum_n']}")
    print(f"Power at minimum N: {h3['power_at_minimum_n']}")
    print(f"Power at benchmark N: {h3['power_at_benchmark_n']}")
    print(f"False-positive rate at benchmark N: {h3['false_positive_rate_at_benchmark_n']}")
    print(f"Synthetic H1: {h3['positive_control']['h1']}")
    print(f"Synthetic H2: {h3['positive_control']['h2']}")
    print(f"Recorded H1: {recorded.get('h1')}")
    print(f"Recorded H2: {recorded.get('h2')}")
    print(f"Lattice Law: {report['epistemic_status']['lattice_law']}")
    print(f"Pooled: {report['pooled']}")
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
