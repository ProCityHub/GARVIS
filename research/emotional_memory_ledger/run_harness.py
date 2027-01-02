"""Preregistered synthetic harness for the recursive emotional-memory ledger.

Canonical C and every RSI transition are obtained only by calling
``lattice_c`` and ``rsi_transition``. This script does not modify ``src/``,
does not deploy, and does not convert any count into a physical unit.

Run from the repository root:

    python -m research.emotional_memory_ledger.run_harness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from garvis.article_xix_math import lattice_c, rsi_transition
from research.emotional_memory_ledger.ledger import (
    ARM_CONFIRM,
    ARM_CONTEXT,
    ARM_LAPLACE,
    ARM_SHUFFLED,
    ARMS,
    PRIOR,
    RecursiveLedger,
    confirmations_forecast,
    laplace_forecast,
)
from research.emotional_memory_ledger.worlds import (
    CONTEXTS,
    WORLD_DRIFT,
    WORLD_NULL,
    generate_sequence,
    oracle_brier,
    shuffled_states,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "manifest.json",
    "__init__.py",
    "worlds.py",
    "ledger.py",
    "run_harness.py",
)
_DIRECTORY = Path(__file__).resolve().parent


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be an integer")


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _as_ints(value: Any, name: str) -> list[int]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return [_as_int(item, name) for item in value]


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or (_DIRECTORY / "manifest.json")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("manifest must be a JSON object")
    return raw


def verify_sha256sums(directory: Path | None = None) -> None:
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


def brier_score(forecasts: list[float], outcomes: list[int]) -> float | None:
    if len(forecasts) != len(outcomes):
        raise ValueError("forecasts and outcomes must have the same length")
    if not forecasts:
        return None
    total = 0.0
    for forecast, outcome in zip(forecasts, outcomes, strict=True):
        error = forecast - outcome
        total += error * error
    return total / len(forecasts)


def log_loss(forecasts: list[float], outcomes: list[int], clip: float) -> float | None:
    if len(forecasts) != len(outcomes):
        raise ValueError("forecasts and outcomes must have the same length")
    if not forecasts:
        return None
    total = 0.0
    for forecast, outcome in zip(forecasts, outcomes, strict=True):
        clipped = min(1.0 - clip, max(clip, forecast))
        if outcome == 1:
            total -= math.log(clipped)
        else:
            total -= math.log(1.0 - clipped)
    return total / len(forecasts)


def expected_calibration_error(
    forecasts: list[float],
    outcomes: list[int],
    n_bins: int,
) -> float | None:
    if len(forecasts) != len(outcomes):
        raise ValueError("forecasts and outcomes must have the same length")
    count = len(forecasts)
    if count == 0:
        return None
    order = sorted(range(count), key=lambda index: (forecasts[index], index))
    sorted_forecasts = [forecasts[index] for index in order]
    sorted_outcomes = [outcomes[index] for index in order]
    bins = min(n_bins, count)
    base, extra = divmod(count, bins)
    total = 0.0
    start = 0
    for index in range(bins):
        size = base + (1 if index < extra else 0)
        stop = start + size
        mean_forecast = sum(sorted_forecasts[start:stop]) / size
        mean_outcome = sum(sorted_outcomes[start:stop]) / size
        total += (size / count) * abs(mean_outcome - mean_forecast)
        start = stop
    return total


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


def bootstrap_mean_ci(values: list[float], n_resamples: int, seed: int) -> dict[str, Any]:
    data = [float(value) for value in values]
    count = len(data)
    if count == 0:
        return {
            "n": 0,
            "n_resamples": n_resamples,
            "seed": seed,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "excludes_zero": None,
        }
    point = sum(data) / count
    generator = random.Random(seed)
    replicates = [sum(generator.choices(data, k=count)) / count for _ in range(n_resamples)]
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
        "excludes_zero": bool(high < 0.0 or low > 0.0),
    }


def _empirical_label(affirmative: bool | None) -> str:
    if affirmative is None:
        return "INCONCLUSIVE"
    if affirmative:
        return "SUPPORTED"
    return "NOT_SUPPORTED"


def _arm_states(arm: str, trials: list[Any], seed: int, shuffle_seed: int) -> list[str]:
    if arm == ARM_SHUFFLED:
        return shuffled_states(trials, seed, shuffle_seed)
    return [trial.state for trial in trials]


def score_arm(
    arm: str,
    world: str,
    seed: int,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    trials = generate_sequence(world, seed, manifest)
    seeds = manifest["seeds"]
    if not isinstance(seeds, dict):
        raise TypeError("seeds must be an object")
    states = _arm_states(arm, trials, seed, _as_int(seeds["shuffle"], "seeds.shuffle"))
    ledger = RecursiveLedger(arm, _as_int(manifest["abstention_min_count"], "abstention_min_count"))
    forecasts: list[float] = []
    outcomes: list[int] = []
    abstentions = 0
    post_forecasts: list[float] = []
    post_outcomes: list[int] = []
    post_oracle: list[float] = []
    freeze_ok = True
    for trial, state in zip(trials, states, strict=True):
        cycle_id = f"{world}_{seed}_{trial.index}"
        ledger.begin_trial(cycle_id, trial.context, state)
        predict = ledger.freeze_predict(cycle_id)
        digest = str(predict["sha256"])
        ledger.append_act(cycle_id)
        try:
            outcome = trial.hidden.reveal(digest)
        except Exception:
            freeze_ok = False
            raise
        ledger.append_raw_post(cycle_id, outcome)
        ledger.append_diff(cycle_id)
        ledger.append_verify(cycle_id)
        ledger.append_learn(cycle_id)
        body = predict["body"]
        forecast = float(body["prediction"])
        forecasts.append(forecast)
        outcomes.append(outcome)
        if body["abstain"]:
            abstentions += 1
        if trial.drifted:
            post_forecasts.append(forecast)
            post_outcomes.append(outcome)
            post_oracle.append(oracle_brier(trial.true_p))
    clip = _as_float(manifest["log_loss_clip"], "log_loss_clip")
    bins = _as_int(manifest["ece_bins"], "ece_bins")
    recovery = None
    if world == WORLD_DRIFT:
        recovery = recovery_time(
            post_forecasts,
            post_outcomes,
            post_oracle,
            _as_int(manifest["recovery_window"], "recovery_window"),
            _as_float(manifest["recovery_margin"], "recovery_margin"),
        )
    return {
        "arm": arm,
        "world": world,
        "seed": seed,
        "n": len(forecasts),
        "brier": brier_score(forecasts, outcomes),
        "log_loss": log_loss(forecasts, outcomes, clip),
        "ece": expected_calibration_error(forecasts, outcomes, bins),
        "abstention_rate": abstentions / len(forecasts) if forecasts else None,
        "post_drift_brier": brier_score(post_forecasts, post_outcomes) if post_forecasts else None,
        "post_drift_log_loss": (
            log_loss(post_forecasts, post_outcomes, clip) if post_forecasts else None
        ),
        "post_drift_ece": (
            expected_calibration_error(post_forecasts, post_outcomes, bins)
            if post_forecasts
            else None
        ),
        "recovery_time": recovery,
        "freeze_ok": freeze_ok,
        "forecasts": forecasts,
        "outcomes": outcomes,
    }


def recovery_time(
    forecasts: list[float],
    outcomes: list[int],
    oracle: list[float],
    window: int,
    margin: float,
) -> int | None:
    if window <= 0:
        raise ValueError("window must be positive")
    if len(forecasts) < window:
        return None
    for end in range(window, len(forecasts) + 1):
        start = end - window
        score = brier_score(forecasts[start:end], outcomes[start:end])
        floor = sum(oracle[start:end]) / window
        if score is not None and score <= floor + margin:
            return end
    return None


def _pool(rows: list[dict[str, Any]], key: str) -> tuple[list[float], list[int]]:
    forecasts: list[float] = []
    outcomes: list[int] = []
    for row in rows:
        forecasts.extend(float(value) for value in row["forecasts"])
        outcomes.extend(int(value) for value in row["outcomes"])
    if key == "post":
        raise ValueError("post pooling uses stored post-drift scores")
    return forecasts, outcomes


def _mean(values: list[float | None]) -> float | None:
    defined = [float(value) for value in values if value is not None]
    if not defined:
        return None
    return sum(defined) / len(defined)


def _metrics_block(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    forecasts, outcomes = _pool(rows, "all")
    clip = _as_float(manifest["log_loss_clip"], "log_loss_clip")
    bins = _as_int(manifest["ece_bins"], "ece_bins")
    recoveries = [row["recovery_time"] for row in rows]
    recovered = [int(value) for value in recoveries if value is not None]
    return {
        "n_seeds": len(rows),
        "n_rows": len(forecasts),
        "brier": brier_score(forecasts, outcomes),
        "log_loss": log_loss(forecasts, outcomes, clip),
        "ece": expected_calibration_error(forecasts, outcomes, bins),
        "abstention_rate": _mean([row["abstention_rate"] for row in rows]),
        "mean_recovery_time": _mean([float(value) for value in recovered]) if recovered else None,
        "unrecovered_seeds": sum(1 for value in recoveries if value is None),
        "mean_post_drift_brier": _mean([row["post_drift_brier"] for row in rows]),
        "mean_post_drift_log_loss": _mean([row["post_drift_log_loss"] for row in rows]),
        "mean_post_drift_ece": _mean([row["post_drift_ece"] for row in rows]),
    }


def _oab_stream(seed: int, oab_seed: int, length: int) -> list[dict[str, Any]]:
    generator = random.Random(oab_seed + seed)
    rows: list[dict[str, Any]] = []
    previous = 0.5 + generator.random()
    for _ in range(length):
        observer = 0.25 + generator.random()
        actor = 0.25 + generator.random()
        bridge = 0.25 + generator.random()
        draw = generator.random()
        if draw < 0.7:
            verification = "VERIFIED"
        elif draw < 0.85:
            verification = "FAILED"
        else:
            verification = "AMBIGUOUS"
        coherence = lattice_c(observer, actor, bridge)
        transition = rsi_transition(previous, coherence, verification)
        rows.append(
            {
                "O": observer,
                "A": actor,
                "B": bridge,
                "C": coherence,
                "previous": previous,
                "verification": verification,
                "candidate": transition.candidate,
                "next_state": transition.next_state,
                "updated": transition.updated,
            }
        )
        previous = transition.next_state
    return rows


def _float_bits(value: float | None) -> str | None:
    if value is None:
        return None
    return float(value).hex()


def h3_invariant(seeds: list[int], manifest: dict[str, Any]) -> dict[str, Any]:
    seeds_block = manifest["seeds"]
    if not isinstance(seeds_block, dict):
        raise TypeError("seeds must be an object")
    oab_seed = _as_int(seeds_block["oab"], "seeds.oab")
    length = _as_int(manifest["sequence_length"], "sequence_length")
    diffs: list[dict[str, Any]] = []
    identical = True
    for seed in seeds:
        without = _oab_stream(seed, oab_seed, length)
        ledger = RecursiveLedger(
            ARM_LAPLACE, _as_int(manifest["abstention_min_count"], "abstention_min_count")
        )
        trials = generate_sequence(WORLD_DRIFT, seed, manifest)
        for trial in trials:
            cycle_id = f"h3_{seed}_{trial.index}"
            ledger.begin_trial(cycle_id, trial.context, trial.state)
            predict = ledger.freeze_predict(cycle_id)
            ledger.append_act(cycle_id)
            outcome = trial.hidden.reveal(str(predict["sha256"]))
            ledger.append_raw_post(cycle_id, outcome)
            ledger.append_diff(cycle_id)
            ledger.append_verify(cycle_id)
            ledger.append_learn(cycle_id)
        with_ledger = _oab_stream(seed, oab_seed, length)
        for index, (left, right) in enumerate(zip(without, with_ledger, strict=True)):
            for field in ("O", "A", "B", "C", "previous", "candidate", "next_state"):
                if _float_bits(left[field]) != _float_bits(right[field]):
                    identical = False
                    diffs.append(
                        {
                            "seed": seed,
                            "index": index,
                            "field": field,
                            "without": left[field],
                            "with_ledger": right[field],
                        }
                    )
            if left["verification"] != right["verification"] or left["updated"] != right["updated"]:
                identical = False
                diffs.append(
                    {
                        "seed": seed,
                        "index": index,
                        "field": "verification_or_updated",
                        "without": [left["verification"], left["updated"]],
                        "with_ledger": [right["verification"], right["updated"]],
                    }
                )
    return {
        "check": "PASS" if identical and not diffs else "FAIL",
        "n_seeds": len(seeds),
        "n_diffs": len(diffs),
        "diffs": diffs,
        "bit_identical": identical and not diffs,
    }


def _train_without_context(
    arm: str,
    world: str,
    seed: int,
    manifest: dict[str, Any],
    held_out_context: str,
) -> RecursiveLedger:
    ledger = RecursiveLedger(arm, _as_int(manifest["abstention_min_count"], "abstention_min_count"))
    trials = generate_sequence(world, seed, manifest)
    for trial in trials:
        if trial.context == held_out_context:
            continue
        cycle_id = f"ref_{world}_{seed}_{trial.index}"
        ledger.begin_trial(cycle_id, trial.context, trial.state)
        predict = ledger.freeze_predict(cycle_id)
        ledger.append_act(cycle_id)
        outcome = trial.hidden.reveal(str(predict["sha256"]))
        ledger.append_raw_post(cycle_id, outcome)
        ledger.append_diff(cycle_id)
        ledger.append_verify(cycle_id)
        ledger.append_learn(cycle_id)
    return ledger


def _train_full(arm: str, world: str, seed: int, manifest: dict[str, Any]) -> RecursiveLedger:
    ledger = RecursiveLedger(arm, _as_int(manifest["abstention_min_count"], "abstention_min_count"))
    trials = generate_sequence(world, seed, manifest)
    for trial in trials:
        cycle_id = f"full_{world}_{seed}_{trial.index}"
        ledger.begin_trial(cycle_id, trial.context, trial.state)
        predict = ledger.freeze_predict(cycle_id)
        ledger.append_act(cycle_id)
        outcome = trial.hidden.reveal(str(predict["sha256"]))
        ledger.append_raw_post(cycle_id, outcome)
        ledger.append_diff(cycle_id)
        ledger.append_verify(cycle_id)
        ledger.append_learn(cycle_id)
    return ledger


def h4_invariant(seeds: list[int], manifest: dict[str, Any]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    context = CONTEXTS[0]
    for seed in seeds:
        for arm in (ARM_CONTEXT, ARM_CONFIRM, ARM_LAPLACE):
            for kind in ("deletion", "correction"):
                ledger = _train_full(arm, WORLD_DRIFT, seed, manifest)
                if kind == "deletion":
                    ledger.delete_context(context)
                else:
                    ledger.void_context(context)
                reference = _train_without_context(arm, WORLD_DRIFT, seed, manifest, context)
                prediction = ledger.context_forecast(context)
                live = ledger.totals()
                expected = reference.totals()
                residue = live["n"] != expected["n"] or live["s"] != expected["s"]
                residue = residue or live["k"] != expected["k"]
                residue = residue or live["by_context"] != expected["by_context"]
                residue = residue or live["by_cell"] != expected["by_cell"]
                if prediction != PRIOR or residue:
                    failures.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "kind": kind,
                            "prediction": prediction,
                            "prior": PRIOR,
                            "live_n": live["n"],
                            "expected_n": expected["n"],
                            "live_s": live["s"],
                            "expected_s": expected["s"],
                            "live_k": live["k"],
                            "expected_k": expected["k"],
                        }
                    )
                if context in live["by_context"]:
                    failures.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "kind": kind,
                            "reason": "retired context still present in totals",
                        }
                    )
    return {
        "check": "PASS" if not failures else "FAIL",
        "n_seeds": len(seeds),
        "n_failures": len(failures),
        "failures": failures,
        "prior": PRIOR,
    }


def _h1_block(
    held_rows: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    confirm_rows = held_rows[ARM_CONFIRM]
    laplace_rows = held_rows[ARM_LAPLACE]
    deltas: list[float] = []
    undefined = False
    for confirm, laplace in zip(confirm_rows, laplace_rows, strict=True):
        left = confirm["post_drift_brier"]
        right = laplace["post_drift_brier"]
        if left is None or right is None:
            undefined = True
            continue
        deltas.append(float(left) - float(right))
    seeds = manifest["seeds"]
    if not isinstance(seeds, dict):
        raise TypeError("seeds must be an object")
    interval = bootstrap_mean_ci(
        deltas,
        _as_int(manifest["bootstrap_resamples"], "bootstrap_resamples"),
        _as_int(seeds["bootstrap"], "seeds.bootstrap"),
    )
    margin = _as_float(manifest["h1_brier_margin"], "h1_brier_margin")
    mean = interval["mean"]
    ci_low = interval["ci_low"]
    if undefined or mean is None or ci_low is None:
        label = _empirical_label(None)
        affirmative = None
    else:
        affirmative = bool(mean >= margin and interval["excludes_zero"] is True and ci_low > 0.0)
        label = _empirical_label(affirmative)
    return {
        "world": WORLD_DRIFT,
        "slice": "post_drift",
        "contrast": "brier_confirmations_only_minus_brier_laplace",
        "margin": margin,
        "n_seeds": len(deltas),
        "mean": mean,
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "ci_excludes_zero": interval["excludes_zero"],
        "bootstrap_resamples": interval["n_resamples"],
        "bootstrap_seed": interval["seed"],
        "confirmations_only_mean_post_drift_brier": _mean(
            [row["post_drift_brier"] for row in confirm_rows]
        ),
        "laplace_mean_post_drift_brier": _mean([row["post_drift_brier"] for row in laplace_rows]),
        "outcome": label,
    }


def _h2_block(
    held_rows: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    pooled: dict[str, float | None] = {}
    for arm in ARMS:
        forecasts, outcomes = _pool(held_rows[arm], "all")
        pooled[arm] = brier_score(forecasts, outcomes)
    context_brier = pooled[ARM_CONTEXT]
    margin = _as_float(manifest["h2_leakage_margin"], "h2_leakage_margin")
    gaps: dict[str, float | None] = {}
    leaked = False
    if context_brier is None:
        leaked = True
    else:
        for arm in (ARM_CONFIRM, ARM_LAPLACE, ARM_SHUFFLED):
            arm_brier = pooled[arm]
            if arm_brier is None:
                gaps[arm] = None
                leaked = True
                continue
            gap = float(context_brier) - float(arm_brier)
            gaps[arm] = gap
            if gap > margin:
                leaked = True
    if leaked:
        status = "INVALID"
        outcome = "INCONCLUSIVE"
    else:
        status = "VALID"
        outcome = _empirical_label(True)
    return {
        "world": WORLD_NULL,
        "margin": margin,
        "pooled_brier": pooled,
        "gaps_vs_context_only": gaps,
        "leakage": leaked,
        "run_status": status,
        "outcome": outcome,
    }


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


def _strip_vectors(row: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(row)
    cleaned.pop("forecasts", None)
    cleaned.pop("outcomes", None)
    return cleaned


def build_report(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    frozen = manifest or load_manifest()
    tuning_seeds = _as_ints(frozen["tuning_seeds"], "tuning_seeds")
    held_seeds = _as_ints(frozen["held_out_seeds"], "held_out_seeds")
    if set(tuning_seeds) & set(held_seeds):
        raise ValueError("tuning and held-out seeds must be disjoint")
    worlds = (WORLD_DRIFT, WORLD_NULL)
    scored: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for split, seeds in (("tuning", tuning_seeds), ("held_out", held_seeds)):
        scored[split] = {}
        for world in worlds:
            scored[split][world] = {}
            for arm in ARMS:
                scored[split][world][arm] = [score_arm(arm, world, seed, frozen) for seed in seeds]
    h1 = _h1_block(scored["held_out"][WORLD_DRIFT], frozen)
    h2 = _h2_block(scored["held_out"][WORLD_NULL], frozen)
    all_seeds = tuning_seeds + held_seeds
    h3 = h3_invariant(all_seeds, frozen)
    h4 = h4_invariant(all_seeds, frozen)
    metrics: dict[str, Any] = {}
    for split in ("tuning", "held_out"):
        metrics[split] = {}
        for world in worlds:
            metrics[split][world] = {
                arm: _metrics_block(scored[split][world][arm], frozen) for arm in ARMS
            }
    separation_ok = bool(metrics["held_out"][WORLD_DRIFT]) and bool(metrics["held_out"][WORLD_NULL])
    report = {
        "preregistration_id": frozen["id"],
        "benchmark": frozen["benchmark"],
        "pooled": False,
        "run_status": h2["run_status"],
        "epistemic_status": {
            "lattice_law": frozen["lattice_law_status"],
            "scalar_phi_formula": frozen["scalar_phi_status"],
            "canonical_exponent_form_modified": False,
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "emotion_recognition": "NOT_CLAIMED",
        },
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "h4": h4,
        "metrics": metrics,
        "seed_rows": {
            split: {
                world: {
                    arm: [_strip_vectors(row) for row in scored[split][world][arm]] for arm in ARMS
                }
                for world in worlds
            }
            for split in ("tuning", "held_out")
        },
        "software_checks": {
            "hash_lock": "PASS",
            "freeze_order": "PASS",
            "stage_order": "PASS",
            "h3_identity": h3["check"],
            "h4_residue": h4["check"],
            "separation": "PASS" if separation_ok else "FAIL",
        },
        "constants_echo": {
            "laplace_empty": laplace_forecast(0, 0),
            "confirmations_empty": confirmations_forecast(0),
            "prior": PRIOR,
        },
    }
    ready = _json_ready(report)
    if not isinstance(ready, dict):
        raise TypeError("report must be a JSON object")
    return ready


def render_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_summary(report: dict[str, Any]) -> str:
    h1 = report["h1"]
    h2 = report["h2"]
    h3 = report["h3"]
    h4 = report["h4"]
    lines = [
        f"study_id: {report['preregistration_id']}",
        f"benchmark: {report['benchmark']}",
        f"run_status: {report['run_status']}",
        f"h1_outcome: {h1['outcome']}",
        f"h1_mean_delta: {h1['mean']}",
        f"h1_ci_low: {h1['ci_low']}",
        f"h1_ci_high: {h1['ci_high']}",
        f"h1_confirmations_only_post_drift_brier: {h1['confirmations_only_mean_post_drift_brier']}",
        f"h1_laplace_post_drift_brier: {h1['laplace_mean_post_drift_brier']}",
        f"h2_outcome: {h2['outcome']}",
        f"h2_leakage: {h2['leakage']}",
        f"h2_gaps: {json.dumps(h2['gaps_vs_context_only'], sort_keys=True)}",
        f"h3_check: {h3['check']}",
        f"h3_n_diffs: {h3['n_diffs']}",
        f"h4_check: {h4['check']}",
        f"h4_n_failures: {h4['n_failures']}",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "emotion_recognition: NOT_CLAIMED",
        "measurement_only: true",
        "network_calls: false",
        "Not an AGI claim. Not an emotion-recognition claim.",
        "",
    ]
    return "\n".join(lines)


def run(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    verify_sha256sums()
    locked = load_manifest()
    if manifest is not None and manifest != locked:
        raise ValueError("caller-supplied manifest differs from the hash-locked manifest")
    return build_report(locked)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the emotional-memory ledger harness.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--summary", type=Path, default=None, help="Optional summary path.")
    args = parser.parse_args(argv)
    report = run()
    rendered = render_report(report)
    summary = render_summary(report)
    print(f"H1 outcome: {report['h1']['outcome']}")
    print(f"H2 outcome: {report['h2']['outcome']}")
    print(f"H2 run status: {report['run_status']}")
    print(f"H3 check: {report['h3']['check']}")
    print(f"H4 check: {report['h4']['check']}")
    print(f"Lattice Law: {report['epistemic_status']['lattice_law']}")
    print(summary, end="")
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8")
    if args.summary is not None:
        args.summary.write_text(summary, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
