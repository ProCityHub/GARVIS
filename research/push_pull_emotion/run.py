"""Run the frozen P-EMO-060 study.

Sanity checks run first. Tuning seeds never enter hypothesis labels.
Held-out scoring writes results.json and failures.jsonl. The runner
does not import runtime lattice code, open a socket, or convert any
quantity into an energy unit.

Run from the repository root:

    python -m research.push_pull_emotion.run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research.push_pull_emotion.arms import (
    ALL_LEARNED_ARMS,
    ARM_CONTEXT,
    ARM_D,
    ARM_IMPUTE0,
    ARM_MISSING,
    ARM_ORACLE,
    ARM_PP,
    ARM_SHUFFLED,
    ARM_VA,
    FittedArm,
    Prediction,
    fit_arm,
    oracle_prediction,
    predict_row,
)
from research.push_pull_emotion.generator import (
    CHOICES,
    CONFIG,
    HELD_OUT_SEEDS,
    IDENTITY_D,
    IDENTITY_H,
    N_TEST,
    N_TRAIN,
    REGIMES,
    STUDY_ID,
    TUNING_SEEDS,
    WORLDS,
    generate_latents,
    generate_split,
    identities_hold,
    identity_example,
    oracle_choice,
    shuffle_push_pull,
    shuffle_seed_for,
)

_DIRECTORY = Path(__file__).resolve().parent
_REPO = _DIRECTORY.parents[1]
HASHED_FILES = (
    "PREREGISTRATION.md",
    "config.json",
    "__init__.py",
    "generator.py",
    "arms.py",
    "run.py",
)
ECE_BINS = int(CONFIG["ece_bins"])
BOOTSTRAP_RESAMPLES = int(CONFIG["bootstrap_resamples"])
BOOTSTRAP_SEED = int(CONFIG["bootstrap_seed"])
PROB_CLIP = float(CONFIG["prob_clip"])
H2_TOLERANCE = float(CONFIG["h2_overfit_tolerance"])
ORACLE_MIN_ACCURACY = float(CONFIG["oracle_min_accuracy"])
ORACLE_MAX_LOG_LOSS = float(CONFIG["oracle_max_log_loss"])
FLOAT_TOL = float(CONFIG["float_tol"])
FORBIDDEN_OUTPUT = re.compile(
    r"(emotion[_ ]score|agi[_ ]?percent|joule|newton)",
    re.IGNORECASE,
)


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


def write_sha256sums(directory: Path | None = None) -> None:
    root = directory or _DIRECTORY
    lines = []
    for name in HASHED_FILES:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def log_loss_one(probs: tuple[float, float, float], label: int) -> float:
    return -math.log(max(PROB_CLIP, probs[label]))


def brier_one(probs: tuple[float, float, float], label: int) -> float:
    total = 0.0
    for klass in range(3):
        target = 1.0 if klass == label else 0.0
        delta = probs[klass] - target
        total += delta * delta
    return total


def mean(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def ece_score(
    confidences: Sequence[float],
    correct: Sequence[int] | Sequence[float],
    n_bins: int = ECE_BINS,
) -> float:
    if not confidences:
        return float("nan")
    bins_conf = [0.0] * n_bins
    bins_acc = [0.0] * n_bins
    bins_n = [0] * n_bins
    for confidence, hit in zip(confidences, correct):
        index = min(n_bins - 1, int(confidence * n_bins))
        bins_conf[index] += confidence
        bins_acc[index] += hit
        bins_n[index] += 1
    total = len(confidences)
    ece = 0.0
    for index in range(n_bins):
        if bins_n[index] == 0:
            continue
        acc = bins_acc[index] / bins_n[index]
        conf = bins_conf[index] / bins_n[index]
        ece += (bins_n[index] / total) * abs(acc - conf)
    return ece


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return sorted_values[low]
    weight = pos - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def paired_bootstrap_ci(
    left: Sequence[float],
    right: Sequence[float],
    *,
    seed: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, float]:
    if len(left) != len(right):
        raise ValueError("paired bootstrap requires equal lengths")
    n_rows = len(left)
    diffs = [left[i] - right[i] for i in range(n_rows)]
    observed = mean(diffs)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _draw in range(n_rows):
            total += diffs[rng.randrange(n_rows)]
        samples.append(total / n_rows)
    samples.sort()
    return {
        "mean": observed,
        "ci_low": percentile(samples, 0.025),
        "ci_high": percentile(samples, 0.975),
        "n": float(n_rows),
        "n_resamples": float(n_resamples),
    }


def rows_for_arm(
    arm: str, rows: list[Any], world: str, regime: str, seed: int, split: str
) -> list[Any]:
    if arm == ARM_SHUFFLED:
        return shuffle_push_pull(rows, shuffle_seed_for(world, regime, seed, split))
    return rows


def fit_and_predict(
    arm: str,
    train_rows: list[Any],
    test_rows: list[Any],
    world: str,
    regime: str,
    seed: int,
) -> tuple[FittedArm | None, list[Prediction]]:
    if arm == ARM_ORACLE:
        latents = generate_latents(world, regime, seed, "test", len(test_rows))
        preds = [oracle_prediction(oracle_choice(world, latent)) for latent in latents]
        return None, preds
    train_used = rows_for_arm(arm, train_rows, world, regime, seed, "train")
    test_used = rows_for_arm(arm, test_rows, world, regime, seed, "test")
    model = fit_arm(arm, train_used)
    allow_abstain = arm == ARM_MISSING
    preds = [predict_row(model, row, allow_abstain=allow_abstain) for row in test_used]
    return model, preds


def score_predictions(rows: list[Any], preds: list[Prediction]) -> dict[str, Any]:
    log_losses: list[float] = []
    briers: list[float] = []
    confidences: list[float] = []
    hits: list[int] = []
    committed_log_losses: list[float] = []
    committed_briers: list[float] = []
    committed_conf: list[float] = []
    committed_hits: list[int] = []
    context_err = {str(index): {"n": 0, "errors": 0} for index in range(4)}
    n_abstain = 0
    n_correct_commit = 0
    n_commit = 0
    for row, pred in zip(rows, preds):
        loss = log_loss_one(pred.probs, row.choice)
        brier = brier_one(pred.probs, row.choice)
        hit = 1 if (not pred.abstained and pred.choice == row.choice) else 0
        log_losses.append(loss)
        briers.append(brier)
        confidences.append(pred.confidence)
        hits.append(1 if pred.choice == row.choice else 0)
        bucket = context_err[str(row.context)]
        bucket["n"] += 1
        if pred.abstained or pred.choice != row.choice:
            bucket["errors"] += 1
        if pred.abstained:
            n_abstain += 1
        else:
            n_commit += 1
            n_correct_commit += hit
            committed_log_losses.append(loss)
            committed_briers.append(brier)
            committed_conf.append(pred.confidence)
            committed_hits.append(1 if pred.choice == row.choice else 0)
    n_rows = len(rows)
    per_context = {
        key: {
            "n": value["n"],
            "error_rate": (value["errors"] / value["n"]) if value["n"] else float("nan"),
        }
        for key, value in context_err.items()
    }
    return {
        "n": n_rows,
        "log_loss": mean(log_losses),
        "accuracy": mean([float(hit) for hit in hits]),
        "brier": mean(briers),
        "ece": ece_score(confidences, hits),
        "abstention_rate": n_abstain / n_rows if n_rows else float("nan"),
        "selective_accuracy": (n_correct_commit / n_commit if n_commit else float("nan")),
        "coverage_adjusted_accuracy": (n_correct_commit / n_rows if n_rows else float("nan")),
        "ece_committed": ece_score(committed_conf, committed_hits),
        "log_loss_committed": mean(committed_log_losses),
        "brier_committed": mean(committed_briers),
        "per_context": per_context,
        "log_losses": log_losses,
        "committed_mask": [0 if pred.abstained else 1 for pred in preds],
        "confidences": confidences,
        "hits_forced": hits,
        "choices": [pred.choice for pred in preds],
        "abstained": [pred.abstained for pred in preds],
        "labels": [row.choice for row in rows],
        "contexts": [row.context for row in rows],
    }


def collect_failures(
    arm: str,
    world: str,
    regime: str,
    seed: int,
    rows: list[Any],
    preds: list[Prediction],
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds):
        if pred.abstained or pred.choice != row.choice:
            failures.append(
                {
                    "study_id": STUDY_ID,
                    "arm": arm,
                    "world": world,
                    "regime": regime,
                    "seed": seed,
                    "index": row.trial_index,
                    "context": row.context,
                    "label": CHOICES[row.choice],
                    "predicted": None if pred.abstained else CHOICES[pred.choice],
                    "abstained": pred.abstained,
                    "confidence": pred.confidence,
                    "miss_p": row.miss_p,
                    "miss_q": row.miss_q,
                    "kind": "abstention" if pred.abstained else "misclassification",
                }
            )
    return failures


def pool_metric(blocks: list[dict[str, Any]], key: str) -> list[float]:
    pooled: list[float] = []
    for block in blocks:
        pooled.extend(block[key])
    return pooled


def summarize_blocks(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    log_losses = pool_metric(blocks, "log_losses")
    hits = pool_metric(blocks, "hits_forced")
    brier_values: list[float] = []
    # Reconstruct Brier from stored fields is unnecessary; average block brier by n.
    n_total = sum(int(block["n"]) for block in blocks)
    weighted_brier = sum(float(block["brier"]) * int(block["n"]) for block in blocks)
    weighted_ece_num = 0.0
    # Recompute ECE on pooled confidences.
    confidences = pool_metric(blocks, "confidences")
    abstention = sum(sum(1 for flag in block["abstained"] if flag) for block in blocks)
    commits = n_total - abstention
    correct_commits = 0
    for block in blocks:
        for hit, abstained in zip(block["hits_forced"], block["abstained"]):
            if not abstained:
                correct_commits += hit
    context_totals = {str(index): {"n": 0, "errors": 0.0} for index in range(4)}
    for block in blocks:
        for key, value in block["per_context"].items():
            context_totals[key]["n"] += int(value["n"])
            context_totals[key]["errors"] += float(value["error_rate"]) * int(value["n"])
    per_context = {
        key: {
            "n": value["n"],
            "error_rate": (value["errors"] / value["n"]) if value["n"] else float("nan"),
        }
        for key, value in context_totals.items()
    }
    del brier_values
    del weighted_ece_num
    return {
        "n": n_total,
        "log_loss": mean(log_losses),
        "accuracy": mean([float(hit) for hit in hits]),
        "brier": weighted_brier / n_total if n_total else float("nan"),
        "ece": ece_score(confidences, hits),
        "abstention_rate": abstention / n_total if n_total else float("nan"),
        "selective_accuracy": (correct_commits / commits if commits else float("nan")),
        "coverage_adjusted_accuracy": (correct_commits / n_total if n_total else float("nan")),
        "per_context": per_context,
    }


def ci_excludes_zero_positive(ci: dict[str, float]) -> bool:
    return ci["ci_low"] > 0.0


def ci_includes_zero(ci: dict[str, float]) -> bool:
    return ci["ci_low"] <= 0.0 <= ci["ci_high"]


def outcome_h1(ci: dict[str, float]) -> str:
    if ci_excludes_zero_positive(ci):
        return "SUPPORTED"
    if ci["ci_high"] < 0.0:
        return "NOT_SUPPORTED"
    return "INCONCLUSIVE"


def outcome_h2(ci: dict[str, float]) -> str:
    # H2: push-pull does NOT beat D-only. Contrast is L_D - L_PP.
    # SUPPORTED when CI includes 0 or favours D-only (mean/CI not entirely > 0).
    if ci_excludes_zero_positive(ci):
        return "NOT_SUPPORTED"
    return "SUPPORTED"


def outcome_h3(cis: dict[str, dict[str, float]]) -> str:
    labels = []
    for ci in cis.values():
        # Contrast is L_emotion - L_context. Emotion beats context if CI high < 0.
        if ci["ci_high"] < 0.0:
            labels.append("NOT_SUPPORTED")
        elif ci_includes_zero(ci) or ci["ci_low"] > 0.0:
            labels.append("SUPPORTED")
        else:
            labels.append("INCONCLUSIVE")
    if any(label == "NOT_SUPPORTED" for label in labels):
        return "NOT_SUPPORTED"
    if all(label == "SUPPORTED" for label in labels):
        return "SUPPORTED"
    return "INCONCLUSIVE"


def outcome_h4(primary: dict[str, float], matched: dict[str, float]) -> str:
    primary_ok = ci_excludes_zero_positive(primary)
    matched_ok = ci_excludes_zero_positive(matched)
    primary_fail = primary["ci_high"] < 0.0
    matched_fail = matched["ci_high"] < 0.0
    if primary_ok and matched_ok:
        return "SUPPORTED"
    if primary_fail or matched_fail:
        if primary_ok or matched_ok:
            return "INCONCLUSIVE"
        return "NOT_SUPPORTED"
    if primary_ok != matched_ok:
        return "INCONCLUSIVE"
    return "INCONCLUSIVE"


def shuffled_invalid(shuffled_vs_pp: dict[str, float], shuffled_vs_d: dict[str, float]) -> bool:
    # INVALID if shuffled is not worse than intact push-pull, or if shuffled
    # beats D-only. Contrast shuffled_vs_pp is L_shuffled - L_PP (want > 0).
    # Contrast shuffled_vs_d is L_D - L_shuffled (shuffled beats D if > 0 CI).
    collapsed = shuffled_vs_pp["ci_low"] > 0.0
    beats_d = shuffled_vs_d["ci_low"] > 0.0
    return (not collapsed) or beats_d


def read_memory_lifecycle_arousal_default() -> float | None:
    path = _REPO / "src" / "garvis" / "memory_lifecycle.py"
    text = path.read_text(encoding="utf-8")
    match = re.search(r"arousal:\s*float\s*=\s*([0-9.]+)", text)
    if match is None:
        return None
    return float(match.group(1))


def run_sanity() -> dict[str, Any]:
    d_value, h_value = identity_example()
    identity_ok = identities_hold()
    # Development seed outside tuning and held-out ranges.
    probe_seed = 60050001
    world = "W_H"
    regime = "mcar"
    train_rows = generate_split(world, regime, probe_seed, "train", 80)
    test_rows = generate_split(world, regime, probe_seed, "test", 80)
    latents = generate_latents(world, regime, probe_seed, "test", 80)
    oracle_preds = [oracle_prediction(oracle_choice(world, latent)) for latent in latents]
    oracle_block = score_predictions(test_rows, oracle_preds)
    _, pp_preds = fit_and_predict(ARM_PP, train_rows, test_rows, world, regime, probe_seed)
    _, sh_preds = fit_and_predict(ARM_SHUFFLED, train_rows, test_rows, world, regime, probe_seed)
    _, d_preds = fit_and_predict(ARM_D, train_rows, test_rows, world, regime, probe_seed)
    pp_block = score_predictions(test_rows, pp_preds)
    sh_block = score_predictions(test_rows, sh_preds)
    d_block = score_predictions(test_rows, d_preds)
    oracle_pass = (
        oracle_block["accuracy"] >= ORACLE_MIN_ACCURACY
        and oracle_block["log_loss"] <= ORACLE_MAX_LOG_LOSS
    )
    shuffled_pass = sh_block["log_loss"] > pp_block["log_loss"]
    status = "PASS" if identity_ok and oracle_pass and shuffled_pass else "FAIL"
    return {
        "status": status,
        "identity_ok": identity_ok,
        "identity_d": d_value,
        "identity_h": h_value,
        "identity_d_expected": IDENTITY_D,
        "identity_h_expected": IDENTITY_H,
        "oracle_accuracy": oracle_block["accuracy"],
        "oracle_log_loss": oracle_block["log_loss"],
        "push_pull_log_loss": pp_block["log_loss"],
        "shuffled_log_loss": sh_block["log_loss"],
        "d_only_log_loss": d_block["log_loss"],
        "oracle_pass": oracle_pass,
        "shuffled_collapsed": shuffled_pass,
        "float_tol": FLOAT_TOL,
    }


def run_split(
    seeds: tuple[int, ...],
    *,
    collect: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    store: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    arms = list(ALL_LEARNED_ARMS) + [ARM_ORACLE]
    for world in WORLDS:
        store[world] = {}
        for regime in REGIMES:
            store[world][regime] = {arm: [] for arm in arms}
            for seed in seeds:
                train_rows = generate_split(world, regime, seed, "train", N_TRAIN)
                test_rows = generate_split(world, regime, seed, "test", N_TEST)
                for arm in arms:
                    _model, preds = fit_and_predict(arm, train_rows, test_rows, world, regime, seed)
                    block = score_predictions(test_rows, preds)
                    store[world][regime][arm].append(block)
                    if collect:
                        failures.extend(
                            collect_failures(arm, world, regime, seed, test_rows, preds)
                        )
    return store, failures


def contrast_log_loss(
    store: dict[str, Any],
    world: str,
    regime: str,
    left_arm: str,
    right_arm: str,
    seed: int,
) -> dict[str, float]:
    left = pool_metric(store[world][regime][left_arm], "log_losses")
    right = pool_metric(store[world][regime][right_arm], "log_losses")
    return paired_bootstrap_ci(left, right, seed=seed)


def matched_ece_delta(
    store: dict[str, Any], world_filter: str | None, regime: str, seed: int
) -> dict[str, float]:
    """ECE(impute0) - ECE(missing-as-missing) on the committed subset."""

    impute_conf: list[float] = []
    impute_hits: list[int] = []
    missing_conf: list[float] = []
    missing_hits: list[int] = []
    worlds = WORLDS if world_filter is None else (world_filter,)
    for world in worlds:
        for impute_block, missing_block in zip(
            store[world][regime][ARM_IMPUTE0],
            store[world][regime][ARM_MISSING],
        ):
            for index, committed in enumerate(missing_block["committed_mask"]):
                if not committed:
                    continue
                impute_conf.append(impute_block["confidences"][index])
                impute_hits.append(impute_block["hits_forced"][index])
                missing_conf.append(missing_block["confidences"][index])
                missing_hits.append(
                    1 if missing_block["choices"][index] == missing_block["labels"][index] else 0
                )
    # Bootstrap ECE difference by resampling matched rows.
    n_rows = len(impute_conf)
    observed = ece_score(impute_conf, impute_hits) - ece_score(missing_conf, missing_hits)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = [rng.randrange(n_rows) for _draw in range(n_rows)]
        left = ece_score([impute_conf[i] for i in idx], [impute_hits[i] for i in idx])
        right = ece_score([missing_conf[i] for i in idx], [missing_hits[i] for i in idx])
        samples.append(left - right)
    samples.sort()
    return {
        "mean": observed,
        "ci_low": percentile(samples, 0.025),
        "ci_high": percentile(samples, 0.975),
        "n": float(n_rows),
        "n_resamples": float(BOOTSTRAP_RESAMPLES),
    }


def primary_ece_delta(store: dict[str, Any], regime: str, seed: int) -> dict[str, float]:
    """Primary H4 ECE contrast on the preregistered evaluation sets.

    missing→0 ECE uses every held-out MNAR row. missing-as-missing ECE
    uses committed rows only. The matched-set contrast is separate.
    """

    impute_conf: list[float] = []
    impute_hits: list[int] = []
    missing_conf: list[float] = []
    missing_hits: list[int] = []
    for world in WORLDS:
        for impute_block, missing_block in zip(
            store[world][regime][ARM_IMPUTE0],
            store[world][regime][ARM_MISSING],
        ):
            impute_conf.extend(impute_block["confidences"])
            impute_hits.extend(impute_block["hits_forced"])
            for index, committed in enumerate(missing_block["committed_mask"]):
                if committed:
                    missing_conf.append(missing_block["confidences"][index])
                    missing_hits.append(
                        1
                        if missing_block["choices"][index] == missing_block["labels"][index]
                        else 0
                    )
    observed = ece_score(impute_conf, impute_hits) - ece_score(missing_conf, missing_hits)
    n_left = len(impute_conf)
    n_right = len(missing_conf)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        left_idx = [rng.randrange(n_left) for _draw in range(n_left)]
        right_idx = [rng.randrange(n_right) for _draw in range(n_right)]
        left = ece_score([impute_conf[i] for i in left_idx], [impute_hits[i] for i in left_idx])
        right = ece_score(
            [missing_conf[i] for i in right_idx],
            [missing_hits[i] for i in right_idx],
        )
        samples.append(left - right)
    samples.sort()
    return {
        "mean": observed,
        "ci_low": percentile(samples, 0.025),
        "ci_high": percentile(samples, 0.975),
        "n_impute0": float(n_left),
        "n_missing_as_missing_committed": float(n_right),
        "n_resamples": float(BOOTSTRAP_RESAMPLES),
    }


def public_arm_summary(store: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for world in WORLDS:
        out[world] = {}
        for regime in REGIMES:
            out[world][regime] = {}
            for arm, blocks in store[world][regime].items():
                out[world][regime][arm] = summarize_blocks(blocks)
    return out


def assert_clean_output(payload: Any) -> None:
    text = json.dumps(payload, sort_keys=True)
    if FORBIDDEN_OUTPUT.search(text):
        raise SystemExit("forbidden unit or claim language in output")


def build_report(
    sanity: dict[str, Any],
    held_store: dict[str, Any],
    tuning_store: dict[str, Any],
) -> dict[str, Any]:
    h1_ci = contrast_log_loss(held_store, "W_H", "mcar", ARM_D, ARM_PP, BOOTSTRAP_SEED + 1)
    h2_ci = contrast_log_loss(held_store, "W_D", "mcar", ARM_D, ARM_PP, BOOTSTRAP_SEED + 2)
    h3_cis = {
        arm: contrast_log_loss(
            held_store, "W_ctx", "mcar", arm, ARM_CONTEXT, BOOTSTRAP_SEED + 10 + index
        )
        for index, arm in enumerate((ARM_VA, ARM_D, ARM_PP, ARM_SHUFFLED))
    }
    shuffled_vs_pp = contrast_log_loss(
        held_store, "W_H", "mcar", ARM_SHUFFLED, ARM_PP, BOOTSTRAP_SEED + 3
    )
    shuffled_vs_d = contrast_log_loss(
        held_store, "W_H", "mcar", ARM_D, ARM_SHUFFLED, BOOTSTRAP_SEED + 4
    )
    invalid = shuffled_invalid(shuffled_vs_pp, shuffled_vs_d)
    h4_primary = primary_ece_delta(held_store, "mnar", BOOTSTRAP_SEED + 5)
    h4_matched = matched_ece_delta(held_store, None, "mnar", BOOTSTRAP_SEED + 6)
    h1 = "INCONCLUSIVE" if invalid else outcome_h1(h1_ci)
    h2 = "INCONCLUSIVE" if invalid else outcome_h2(h2_ci)
    h3 = "INCONCLUSIVE" if invalid else outcome_h3(h3_cis)
    h4 = "INCONCLUSIVE" if invalid else outcome_h4(h4_primary, h4_matched)
    protocol = "PASS"
    if sanity["status"] != "PASS" or invalid:
        protocol = "FAIL"
    if set(TUNING_SEEDS) & set(HELD_OUT_SEEDS):
        protocol = "FAIL"
    arousal_default = read_memory_lifecycle_arousal_default()
    impute_ece = summarize_blocks(
        [block for world in WORLDS for block in held_store[world]["mnar"][ARM_IMPUTE0]]
    )
    missing_summary = summarize_blocks(
        [block for world in WORLDS for block in held_store[world]["mnar"][ARM_MISSING]]
    )
    report = {
        "study_id": STUDY_ID,
        "lattice_law_status": "HYPOTHESIS_UNDER_TEST",
        "scalar_phi_form_status": "RETRACTED",
        "not_an_agi_claim": True,
        "not_an_emotion_recognition_claim": True,
        "synthetic_success_means": ("structure recoverable in the frozen synthetic worlds only"),
        "protocol_integrity": protocol,
        "sanity": sanity,
        "shuffled_null": {
            "definition": (
                "Within each world, regime, seed, and split, permute observed "
                "(P, Q) pairs together with miss_P and miss_Q. Context, v, a, "
                "d, and the choice stay on the original row."
            ),
            "shuffled_minus_push_pull_log_loss": shuffled_vs_pp,
            "d_only_minus_shuffled_log_loss": shuffled_vs_d,
            "invalid": invalid,
        },
        "h1": {
            "contrast": "log_loss(d_only) - log_loss(push_pull) on W_H MCAR",
            "ci": h1_ci,
            "outcome": h1,
        },
        "h2": {
            "contrast": "log_loss(d_only) - log_loss(push_pull) on W_D MCAR",
            "ci": h2_ci,
            "overfit_tolerance": H2_TOLERANCE,
            "mean_exceeds_tolerance": h2_ci["mean"] > H2_TOLERANCE,
            "outcome": h2,
        },
        "h3": {
            "contrast": "log_loss(emotion_arm) - log_loss(context_only) on W_ctx MCAR",
            "cis": h3_cis,
            "outcome": h3,
        },
        "h4": {
            "contrast_primary": (
                "ECE(push_pull_impute0) - ECE(push_pull_missing_as_missing) "
                "under MNAR; missing-as-missing ECE uses committed rows"
            ),
            "contrast_matched": (
                "same ECE contrast on the matched committed subset of missing-as-missing"
            ),
            "primary": h4_primary,
            "matched": h4_matched,
            "impute0_mnar": impute_ece,
            "missing_as_missing_mnar": missing_summary,
            "outcome": h4,
        },
        "held_out": public_arm_summary(held_store),
        "tuning": public_arm_summary(tuning_store),
        "memory_lifecycle_missing_arousal_default": arousal_default,
        "memory_lifecycle_note": (
            "src/garvis/memory_lifecycle.py defaults missing arousal to 0.0. "
            "This study measures the synthetic cost of missing-to-zero fill "
            "and does not change that default."
        ),
        "n_tuning_seeds": len(TUNING_SEEDS),
        "n_held_out_seeds": len(HELD_OUT_SEEDS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }
    assert_clean_output(report)
    return report


def write_failures(path: Path, failures: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in failures:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P-EMO-060")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--write-hashes", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.write_hashes:
        write_sha256sums()
        return 0
    verify_sha256sums()
    sanity = run_sanity()
    print(json.dumps({"sanity": sanity}, sort_keys=True))
    if sanity["status"] != "PASS":
        raise SystemExit("sanity FAIL")
    if args.sanity_only:
        return 0
    tuning_store, _tuning_failures = run_split(TUNING_SEEDS, collect=False)
    held_store, failures = run_split(HELD_OUT_SEEDS, collect=True)
    report = build_report(sanity, held_store, tuning_store)
    (_DIRECTORY / "results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_failures(_DIRECTORY / "failures.jsonl", failures)
    print(
        json.dumps(
            {
                "protocol_integrity": report["protocol_integrity"],
                "h1": report["h1"]["outcome"],
                "h2": report["h2"]["outcome"],
                "h3": report["h3"]["outcome"],
                "h4": report["h4"]["outcome"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
