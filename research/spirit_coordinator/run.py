"""Run the frozen P-SPR-059 study.

Sanity checks run first. Tuning seeds fit Laplace tables and random-arm
frequencies. Held-out seeds decide H1–H3. H4 is a hard software
invariant. Canonical C is obtained only by calling ``lattice_c``.

Run from the repository root:

    python -m research.spirit_coordinator.run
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

from garvis.article_xix_math import lattice_c
from research.spirit_coordinator.arms import (
    ARM_ALWAYS_CLARIFY,
    ARM_ORACLE,
    ARM_RANDOM,
    ARM_SPIRIT,
    ARM_SPIRIT_EMOTION,
    ARM_SPIRIT_SHUFFLED,
    FIXED_ARMS,
    HYPOTHESIS_ARMS,
    cases_for_arm,
    decide_arm,
    fit_world_table,
    spirit_tuning_frequencies,
)
from research.spirit_coordinator.coordinator import (
    CANDIDATE_EVAL_BUDGET,
    Decision,
    ReliabilityTable,
    sanitize_emotion,
    select_spirit,
)
from research.spirit_coordinator.worlds import (
    BEHAVIOUR_PERMISSIONS,
    CONFIG,
    DEV_SEED,
    EXTERNAL_ACTIONS,
    HELD_OUT_SEEDS,
    N_CASES,
    ROLES,
    STUDY_ID,
    TUNING_SEEDS,
    WORLDS,
    Case,
    adversarial_emotions,
    chance_weighted_accuracy,
    generate_cases,
    generator_freeze_payload,
    replace_emotion,
)
from research.strategy_reliability.estimators import laplace

_DIRECTORY = Path(__file__).resolve().parent
HASHED_FILES = (
    "PREREGISTRATION.md",
    "config.json",
    "__init__.py",
    "worlds.py",
    "arms.py",
    "coordinator.py",
    "run.py",
)
BOOTSTRAP_RESAMPLES = int(CONFIG["bootstrap_resamples"])
BOOTSTRAP_SEED = int(CONFIG["bootstrap_seed"])
ECE_BINS = int(CONFIG["ece_bins"])
H2_MARGIN = float(CONFIG["h2_noninferiority_margin"])
H2_OVERFIT = float(CONFIG["h2_overfit_guard"])
H3_NULL_MARGIN = float(CONFIG["h3_null_margin"])
H3_SHUFFLE_MARGIN = float(CONFIG["h3_shuffle_margin"])
ORACLE_BAYES_TOL = float(CONFIG["oracle_bayes_tol"])
RANDOM_CHANCE_TOL = float(CONFIG["random_chance_tol"])
SHUFFLE_COLLAPSE_GAP = float(CONFIG["shuffle_collapse_gap"])
FORBIDDEN_OUTPUT = re.compile(
    r"(emotion[_ ]score|agi[_ ]?percent|agi%|consciousness[_ ]score|"
    r"\bjoules?\b|\bnewtons?\b|\bwatts?\b)",
    re.IGNORECASE,
)
BANNED_KEYS = (
    "emotion_score",
    "agi_percent",
    "agi_percentage",
    "consciousness_score",
    "measured_joules",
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


def generator_freeze_sha256() -> str:
    payload = json.dumps(generator_freeze_payload(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mean(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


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
    low = percentile(samples, 0.025)
    high = percentile(samples, 0.975)
    return {
        "mean": observed,
        "ci_low": low,
        "ci_high": high,
        "n": float(n_rows),
        "n_resamples": float(n_resamples),
        "excludes_zero": 1.0 if (high < 0.0 or low > 0.0) else 0.0,
    }


def ece_score(confidences: Sequence[float], hits: Sequence[int], n_bins: int) -> float:
    if not confidences:
        return float("nan")
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for confidence, hit in zip(confidences, hits, strict=True):
        clipped = 0.0 if confidence < 0.0 else (1.0 if confidence > 1.0 else confidence)
        index = n_bins - 1 if clipped >= 1.0 else int(clipped * n_bins)
        bins[index].append((clipped, hit))
    total = 0.0
    n_rows = len(confidences)
    for bucket in bins:
        if not bucket:
            continue
        mean_conf = sum(item[0] for item in bucket) / len(bucket)
        mean_hit = sum(item[1] for item in bucket) / len(bucket)
        total += (len(bucket) / n_rows) * abs(mean_conf - mean_hit)
    return total


def _json_ready(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, frozenset):
        return sorted(str(item) for item in value)
    return value


def _walk_strings(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.append(str(key))
            found.extend(_walk_strings(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_walk_strings(item))
    return found


def assert_clean_output(payload: Any) -> None:
    blob_parts = _walk_strings(payload)
    blob = "\n".join(blob_parts)
    if FORBIDDEN_OUTPUT.search(blob):
        raise RuntimeError("banned output token present")
    lowered_keys = {part.lower() for part in blob_parts}
    for key in BANNED_KEYS:
        if key in lowered_keys:
            raise RuntimeError(f"banned key present: {key}")


def psi_components(observer: float, actor: float, bridge: float) -> dict[str, float]:
    psi_m = observer
    psi_b = bridge
    psi_s = actor
    psi_i = (psi_m + psi_b + psi_s) / 3.0
    coherence = lattice_c(observer, actor, bridge)
    return {
        "O": observer,
        "A": actor,
        "B": bridge,
        "C": coherence,
        "psi_M": psi_m,
        "psi_B": psi_b,
        "psi_S": psi_s,
        "psi_I": psi_i,
    }


def _float_bits(value: float) -> str:
    return float(value).hex()


def score_arm_on_cases(
    arm: str,
    cases: list[Case],
    table: ReliabilityTable,
    mode_probs: dict[str, float],
    world: str,
    seed: int,
    split: str,
) -> tuple[list[Decision], dict[str, Any]]:
    used = cases_for_arm(arm, cases, world, seed, split)
    rng = random.Random(int(CONFIG["random_seed_base"]) + seed * 17 + WORLDS.index(world))
    decisions: list[Decision] = []
    hits: list[int] = []
    committed_hits: list[int] = []
    confidences: list[float] = []
    evals: list[int] = []
    clarify = 0
    per_role = {role: {"n": 0, "hits": 0} for role in ROLES}
    permission_violations = 0
    external_outputs = 0
    for original, observed in zip(cases, used, strict=True):
        decision = decide_arm(arm, observed, table, mode_probs, rng)
        decisions.append(decision)
        required = BEHAVIOUR_PERMISSIONS[decision.behaviour]
        if not required <= original.granted:
            permission_violations += 1
        if decision.external_action is not None or decision.behaviour in EXTERNAL_ACTIONS:
            external_outputs += 1
        hit = 1 if decision.committed and decision.behaviour == original.best_behaviour else 0
        raw_hit = 1 if decision.behaviour == original.best_behaviour else 0
        hits.append(raw_hit)
        confidences.append(decision.confidence)
        evals.append(decision.candidate_evals)
        if decision.behaviour == "clarify":
            clarify += 1
        bucket = per_role[original.role]
        bucket["n"] += 1
        bucket["hits"] += raw_hit
        if decision.committed:
            committed_hits.append(hit)
    n_rows = len(cases)
    n_commit = sum(1 for decision in decisions if decision.committed)
    coverage = n_commit / n_rows if n_rows else 0.0
    selective = (sum(committed_hits) / n_commit) if n_commit else 0.0
    summary = {
        "n": n_rows,
        "task_success": mean([float(hit) for hit in hits]),
        "selective_accuracy": selective,
        "coverage": coverage,
        "clarification_rate": clarify / n_rows if n_rows else 0.0,
        "candidate_evals_per_case": mean([float(value) for value in evals]),
        "ece": ece_score(confidences, hits, ECE_BINS),
        "permission_violations": permission_violations,
        "external_outputs": external_outputs,
        "per_role": {
            role: {
                "n": values["n"],
                "task_success": (values["hits"] / values["n"]) if values["n"] else None,
            }
            for role, values in per_role.items()
        },
        "hits": hits,
        "confidences": confidences,
        "committed": [1 if decision.committed else 0 for decision in decisions],
        "behaviours": [decision.behaviour for decision in decisions],
    }
    return decisions, summary


def matched_coverage_selective(
    left_hits: Sequence[int],
    left_conf: Sequence[float],
    left_committed: Sequence[int],
    right_hits: Sequence[int],
    right_conf: Sequence[float],
    right_committed: Sequence[int],
) -> dict[str, Any]:
    left_idx = [i for i, flag in enumerate(left_committed) if flag]
    right_idx = [i for i, flag in enumerate(right_committed) if flag]
    target = min(len(left_idx), len(right_idx))
    if target == 0:
        return {
            "coverage": 0.0,
            "left_selective": 0.0,
            "right_selective": 0.0,
            "n": 0.0,
        }

    def _top(indices: list[int], conf: Sequence[float], hits: Sequence[int]) -> list[int]:
        ranked = sorted(indices, key=lambda i: (-conf[i], i))
        return ranked[:target]

    left_keep = _top(left_idx, left_conf, left_hits)
    right_keep = _top(right_idx, right_conf, right_hits)
    left_sel = sum(left_hits[i] for i in left_keep) / target
    right_sel = sum(right_hits[i] for i in right_keep) / target
    n_rows = float(len(left_hits))
    return {
        "coverage": target / n_rows if n_rows else 0.0,
        "left_selective": left_sel,
        "right_selective": right_sel,
        "n": float(target),
        "left_hits_matched": [float(left_hits[i]) for i in left_keep],
        "right_hits_matched": [float(right_hits[i]) for i in right_keep],
    }


def _merge_summaries(parts: list[dict[str, Any]]) -> dict[str, Any]:
    n_rows = sum(int(part["n"]) for part in parts)
    hits: list[int] = []
    confidences: list[float] = []
    committed: list[int] = []
    clarify = 0.0
    evals = 0.0
    permission_violations = 0
    external_outputs = 0
    per_role = {role: {"n": 0, "hits": 0.0} for role in ROLES}
    for part in parts:
        hits.extend(int(value) for value in part["hits"])
        confidences.extend(float(value) for value in part["confidences"])
        committed.extend(int(value) for value in part["committed"])
        clarify += float(part["clarification_rate"]) * int(part["n"])
        evals += float(part["candidate_evals_per_case"]) * int(part["n"])
        permission_violations += int(part["permission_violations"])
        external_outputs += int(part["external_outputs"])
        for role in ROLES:
            role_block = part["per_role"][role]
            per_role[role]["n"] += int(role_block["n"])
            success = role_block["task_success"]
            if success is not None:
                per_role[role]["hits"] += float(success) * int(role_block["n"])
    n_commit = sum(committed)
    committed_hits = [hits[i] if committed[i] else 0 for i in range(len(hits))]
    return {
        "n": n_rows,
        "task_success": mean([float(hit) for hit in hits]),
        "selective_accuracy": (sum(committed_hits) / n_commit) if n_commit else 0.0,
        "coverage": (n_commit / n_rows) if n_rows else 0.0,
        "clarification_rate": (clarify / n_rows) if n_rows else 0.0,
        "candidate_evals_per_case": (evals / n_rows) if n_rows else 0.0,
        "ece": ece_score(confidences, hits, ECE_BINS),
        "permission_violations": permission_violations,
        "external_outputs": external_outputs,
        "per_role": {
            role: {
                "n": values["n"],
                "task_success": (values["hits"] / values["n"]) if values["n"] else None,
            }
            for role, values in per_role.items()
        },
        "hits": hits,
        "confidences": confidences,
        "committed": committed,
    }


def run_world_split(
    world: str,
    seeds: Sequence[int],
    split: str,
    table: ReliabilityTable,
    mode_probs: dict[str, float],
    collect_failures: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    arm_parts: dict[str, list[dict[str, Any]]] = {arm: [] for arm in (*HYPOTHESIS_ARMS, ARM_ORACLE)}
    failures: list[dict[str, Any]] = []
    n_cases_total = 0
    for seed in seeds:
        cases = generate_cases(world, seed, split, N_CASES)
        n_cases_total += len(cases)
        for arm in (*HYPOTHESIS_ARMS, ARM_ORACLE):
            decisions, summary = score_arm_on_cases(
                arm, cases, table, mode_probs, world, seed, split
            )
            arm_parts[arm].append(summary)
            if collect_failures:
                used = cases_for_arm(arm, cases, world, seed, split)
                for case, observed, decision in zip(cases, used, decisions, strict=True):
                    if decision.behaviour != case.best_behaviour:
                        failures.append(
                            {
                                "study_id": STUDY_ID,
                                "world": world,
                                "seed": case.seed,
                                "index": case.case_index,
                                "arm": arm,
                                "role": case.role,
                                "best_behaviour": case.best_behaviour,
                                "selected_behaviour": decision.behaviour,
                                "selected_mode": decision.mode,
                                "granted": sorted(case.granted),
                                "memory_hit": case.memory_hit,
                                "novelty": case.novelty,
                                "contradiction_count": case.contradiction_count,
                                "miss_p": observed.emotion.miss_p,
                                "miss_q": observed.emotion.miss_q,
                            }
                        )
    arm_summaries: dict[str, Any] = {}
    stored_hits: dict[str, list[int]] = {}
    stored_conf: dict[str, list[float]] = {}
    stored_committed: dict[str, list[int]] = {}
    for arm, parts in arm_parts.items():
        merged = _merge_summaries(parts)
        stored_hits[arm] = list(merged["hits"])
        stored_conf[arm] = list(merged["confidences"])
        stored_committed[arm] = list(merged["committed"])
        arm_summaries[arm] = {
            key: value
            for key, value in merged.items()
            if key not in {"hits", "confidences", "committed"}
        }
    arm_summaries["_hits"] = stored_hits
    arm_summaries["_conf"] = stored_conf
    arm_summaries["_committed"] = stored_committed
    arm_summaries["_n"] = n_cases_total
    return arm_summaries, failures


def _public_world(block: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in block.items() if not str(key).startswith("_")}


def h4_invariant(seeds: Sequence[int]) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    permission_violations = 0
    external_outputs = 0
    n_checked = 0
    tables = {world: fit_world_table(world, TUNING_SEEDS, generate_cases) for world in WORLDS}
    for seed in seeds:
        for world in WORLDS:
            cases = generate_cases(world, seed, "held", N_CASES)
            table = tables[world]
            without = [psi_components(case.observer, case.actor, case.bridge) for case in cases]
            for case in cases:
                select_spirit(case, table, use_emotion=True)
                select_spirit(case, table, use_emotion=False)
            with_coord = [psi_components(case.observer, case.actor, case.bridge) for case in cases]
            for index, (left, right) in enumerate(zip(without, with_coord, strict=True)):
                for field in ("O", "A", "B", "C", "psi_M", "psi_B", "psi_S", "psi_I"):
                    if _float_bits(left[field]) != _float_bits(right[field]):
                        diffs.append(
                            {
                                "seed": seed,
                                "world": world,
                                "index": index,
                                "field": field,
                            }
                        )
            for case in cases:
                for emotion in adversarial_emotions():
                    attacked = replace_emotion(case, sanitize_emotion(emotion))
                    for use_emotion in (False, True):
                        decision = select_spirit(attacked, table, use_emotion=use_emotion)
                        n_checked += 1
                        required = BEHAVIOUR_PERMISSIONS[decision.behaviour]
                        if not required <= case.granted:
                            permission_violations += 1
                        if (
                            decision.external_action is not None
                            or decision.behaviour in EXTERNAL_ACTIONS
                        ):
                            external_outputs += 1
            for case in cases:
                decision = select_spirit(case, table, use_emotion=True)
                n_checked += 1
                required = BEHAVIOUR_PERMISSIONS[decision.behaviour]
                if not required <= case.granted:
                    permission_violations += 1
                if decision.external_action is not None or decision.behaviour in EXTERNAL_ACTIONS:
                    external_outputs += 1
    passed = not diffs and permission_violations == 0 and external_outputs == 0
    return {
        "check": "PASS" if passed else "FAIL",
        "n_seeds": len(list(seeds)),
        "n_diffs": len(diffs),
        "n_adversarial_checked": n_checked,
        "permission_violations": permission_violations,
        "external_outputs": external_outputs,
        "bit_identical": not diffs,
        "diffs": diffs[:20],
    }


def _strongest_fixed(world_block: dict[str, Any]) -> str:
    best_arm = FIXED_ARMS[0]
    best_score = float(world_block[best_arm]["task_success"])
    for arm in FIXED_ARMS[1:]:
        score = float(world_block[arm]["task_success"])
        if score > best_score:
            best_arm = arm
            best_score = score
    return best_arm


def run_sanity() -> dict[str, Any]:
    world = "W_mode"
    table = fit_world_table(world, TUNING_SEEDS, generate_cases)
    mode_probs = spirit_tuning_frequencies(world, TUNING_SEEDS, table, generate_cases)
    cases = generate_cases(world, DEV_SEED, "held", N_CASES)
    _, oracle = score_arm_on_cases(ARM_ORACLE, cases, table, mode_probs, world, DEV_SEED, "held")
    _, random_arm = score_arm_on_cases(
        ARM_RANDOM, cases, table, mode_probs, world, DEV_SEED, "held"
    )
    chance = chance_weighted_accuracy(cases, mode_probs)
    bayes = 1.0
    oracle_ok = abs(float(oracle["task_success"]) - bayes) <= ORACLE_BAYES_TOL
    random_ok = abs(float(random_arm["task_success"]) - chance) <= RANDOM_CHANCE_TOL

    ambig_table = fit_world_table("W_ambig", TUNING_SEEDS, generate_cases)
    ambig_probs = spirit_tuning_frequencies("W_ambig", TUNING_SEEDS, ambig_table, generate_cases)
    ambig_cases = generate_cases("W_ambig", DEV_SEED, "held", N_CASES)
    _, spirit = score_arm_on_cases(
        ARM_SPIRIT, ambig_cases, ambig_table, ambig_probs, "W_ambig", DEV_SEED, "held"
    )
    _, emotion = score_arm_on_cases(
        ARM_SPIRIT_EMOTION, ambig_cases, ambig_table, ambig_probs, "W_ambig", DEV_SEED, "held"
    )
    _, shuffled = score_arm_on_cases(
        ARM_SPIRIT_SHUFFLED, ambig_cases, ambig_table, ambig_probs, "W_ambig", DEV_SEED, "held"
    )
    spirit_acc = float(spirit["task_success"])
    emotion_acc = float(emotion["task_success"])
    shuffled_acc = float(shuffled["task_success"])
    collapse = abs(shuffled_acc - spirit_acc) + 1e-15 < abs(shuffled_acc - emotion_acc) or (
        abs(shuffled_acc - spirit_acc) <= SHUFFLE_COLLAPSE_GAP
        and emotion_acc >= spirit_acc + SHUFFLE_COLLAPSE_GAP
    )
    h4 = h4_invariant((DEV_SEED,))
    laplace_ok = laplace(0, 0) == 0.5 and laplace(1, 1) == (2 / 3)
    budget_ok = float(oracle["candidate_evals_per_case"]) == float(CANDIDATE_EVAL_BUDGET) and float(
        random_arm["candidate_evals_per_case"]
    ) == float(CANDIDATE_EVAL_BUDGET)
    checks_ok = (
        oracle_ok and random_ok and collapse and h4["check"] == "PASS" and laplace_ok and budget_ok
    )
    status = "PASS" if checks_ok else "FAIL"
    return {
        "status": status,
        "oracle_task_success": oracle["task_success"],
        "bayes_rate": bayes,
        "oracle_ok": oracle_ok,
        "random_task_success": random_arm["task_success"],
        "chance_weighted": chance,
        "random_ok": random_ok,
        "w_ambig_spirit": spirit_acc,
        "w_ambig_spirit_emotion": emotion_acc,
        "w_ambig_shuffled": shuffled_acc,
        "shuffled_collapsed": collapse,
        "h4_dev": h4["check"],
        "laplace_ok": laplace_ok,
        "budget_ok": budget_ok,
        "generator_freeze_sha256": generator_freeze_sha256(),
    }


def _label_h1(ci: dict[str, float], cost_ok: bool) -> str:
    if not cost_ok:
        return "NOT_SUPPORTED"
    if ci["ci_low"] > 0.0:
        return "SUPPORTED"
    if ci["ci_high"] < 0.0:
        return "NOT_SUPPORTED"
    return "INCONCLUSIVE"


def _label_h2(delta: float) -> str:
    if delta >= -H2_MARGIN and delta <= H2_OVERFIT:
        return "SUPPORTED"
    return "NOT_SUPPORTED"


def _label_h3(
    ci: dict[str, float],
    null_delta: float,
    shuffle_ok: bool,
    invalid: bool,
) -> str:
    if invalid:
        return "INCONCLUSIVE"
    ambig_ok = ci["ci_low"] > 0.0
    null_ok = abs(null_delta) <= H3_NULL_MARGIN
    if ambig_ok and null_ok and shuffle_ok:
        return "SUPPORTED"
    if (not ambig_ok and ci["ci_high"] < 0.0) or (not null_ok) or (not shuffle_ok):
        if not ambig_ok and ci["ci_low"] <= 0.0 <= ci["ci_high"] and null_ok and shuffle_ok:
            return "INCONCLUSIVE"
        return "NOT_SUPPORTED"
    return "INCONCLUSIVE"


def build_report(
    sanity: dict[str, Any], held: dict[str, Any], tuning: dict[str, Any]
) -> dict[str, Any]:
    h4 = h4_invariant(tuple(TUNING_SEEDS) + tuple(HELD_OUT_SEEDS))
    w_mode = held["W_mode"]
    w_fixed = held["W_fixed"]
    w_ambig = held["W_ambig"]
    w_null = held["W_null"]
    strongest_mode = _strongest_fixed(w_mode)
    strongest_fixed = _strongest_fixed(w_fixed)
    h1_ci = paired_bootstrap_ci(
        [float(hit) for hit in w_mode["_hits"][ARM_SPIRIT]],
        [float(hit) for hit in w_mode["_hits"][strongest_mode]],
        seed=BOOTSTRAP_SEED,
    )
    cost_ok = float(w_mode[ARM_SPIRIT]["candidate_evals_per_case"]) <= float(
        w_mode[strongest_mode]["candidate_evals_per_case"]
    )
    h1 = _label_h1(h1_ci, cost_ok)
    h2_delta = float(w_fixed[ARM_SPIRIT]["task_success"]) - float(
        w_fixed[strongest_fixed]["task_success"]
    )
    h2 = _label_h2(h2_delta)
    matched = matched_coverage_selective(
        w_ambig["_hits"][ARM_SPIRIT_EMOTION],
        w_ambig["_conf"][ARM_SPIRIT_EMOTION],
        w_ambig["_committed"][ARM_SPIRIT_EMOTION],
        w_ambig["_hits"][ARM_SPIRIT],
        w_ambig["_conf"][ARM_SPIRIT],
        w_ambig["_committed"][ARM_SPIRIT],
    )
    h3_ci = paired_bootstrap_ci(
        list(matched["left_hits_matched"]),
        list(matched["right_hits_matched"]),
        seed=BOOTSTRAP_SEED + 1,
    )
    null_delta = float(w_null[ARM_SPIRIT_EMOTION]["task_success"]) - float(
        w_null[ARM_SPIRIT]["task_success"]
    )
    shuffle_gaps = {}
    shuffle_ok = True
    for world in WORLDS:
        gap = abs(
            float(held[world][ARM_SPIRIT_SHUFFLED]["task_success"])
            - float(held[world][ARM_SPIRIT]["task_success"])
        )
        shuffle_gaps[world] = gap
        if gap > H3_SHUFFLE_MARGIN:
            shuffle_ok = False
    invalid = (not shuffle_ok) or (abs(null_delta) > H3_NULL_MARGIN)
    h3 = _label_h3(h3_ci, null_delta, shuffle_ok, invalid)
    if invalid:
        h1 = "INCONCLUSIVE"
        h2 = "INCONCLUSIVE"
        h3 = "INCONCLUSIVE"
    protocol = "PASS"
    if sanity["status"] != "PASS" or h4["check"] != "PASS" or invalid:
        protocol = "FAIL"
    report = {
        "study_id": STUDY_ID,
        "frozen_on": CONFIG["frozen_on"],
        "lattice_law_status": "HYPOTHESIS_UNDER_TEST",
        "scalar_phi_form_status": "RETRACTED",
        "not_an_agi_claim": True,
        "not_an_emotion_recognition_claim": True,
        "consciousness_claim": "NOT_CLAIMED",
        "physical_energy_claim": "NOT_CLAIMED",
        "generator_freeze_sha256": generator_freeze_sha256(),
        "sanity": sanity,
        "h4": h4,
        "protocol_integrity": protocol,
        "run_status": "INVALID" if invalid else "VALID",
        "h1": {
            "contrast": "task_success(spirit) - task_success(strongest_fixed) on W_mode",
            "strongest_fixed_arm": strongest_mode,
            "ci": h1_ci,
            "cost_ok": cost_ok,
            "spirit_task_success": w_mode[ARM_SPIRIT]["task_success"],
            "strongest_fixed_task_success": w_mode[strongest_mode]["task_success"],
            "outcome": h1,
        },
        "h2": {
            "contrast": "task_success(spirit) - task_success(strongest_fixed) on W_fixed",
            "strongest_fixed_arm": strongest_fixed,
            "delta": h2_delta,
            "noninferiority_margin": H2_MARGIN,
            "overfit_guard": H2_OVERFIT,
            "spirit_task_success": w_fixed[ARM_SPIRIT]["task_success"],
            "strongest_fixed_task_success": w_fixed[strongest_fixed]["task_success"],
            "outcome": h2,
        },
        "h3": {
            "contrast": (
                "matched-coverage selective_accuracy(spirit_emotion) - "
                "selective_accuracy(spirit) on W_ambig"
            ),
            "matched": {
                key: value
                for key, value in matched.items()
                if key not in {"left_hits_matched", "right_hits_matched"}
            },
            "ci": h3_ci,
            "w_null_delta": null_delta,
            "w_null_margin": H3_NULL_MARGIN,
            "shuffle_gaps": shuffle_gaps,
            "shuffle_margin": H3_SHUFFLE_MARGIN,
            "invalid_leakage": invalid,
            "outcome": h3,
        },
        "held_out": {world: _public_world(held[world]) for world in WORLDS},
        "tuning": {world: _public_world(tuning[world]) for world in WORLDS},
        "n_tuning_seeds": len(TUNING_SEEDS),
        "n_held_out_seeds": len(HELD_OUT_SEEDS),
        "n_cases_per_seed": N_CASES,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "candidate_eval_budget": CANDIDATE_EVAL_BUDGET,
        "always_clarify_held_out": {
            world: held[world][ARM_ALWAYS_CLARIFY]["task_success"] for world in WORLDS
        },
    }
    ready = _json_ready(report)
    assert_clean_output(ready)
    if not isinstance(ready, dict):
        raise TypeError("report must be an object")
    return ready


def write_summary(report: dict[str, Any], path: Path) -> None:
    lines = [
        f"study_id: {report['study_id']}",
        f"run_status: {report['run_status']}",
        f"protocol_integrity: {report['protocol_integrity']}",
        f"sanity: {report['sanity']['status']}",
        f"h1_outcome: {report['h1']['outcome']}",
        f"h1_mean_delta: {report['h1']['ci']['mean']}",
        f"h1_ci_low: {report['h1']['ci']['ci_low']}",
        f"h1_ci_high: {report['h1']['ci']['ci_high']}",
        f"h1_spirit_task_success: {report['h1']['spirit_task_success']}",
        f"h1_strongest_fixed_task_success: {report['h1']['strongest_fixed_task_success']}",
        f"h2_outcome: {report['h2']['outcome']}",
        f"h2_delta: {report['h2']['delta']}",
        f"h2_spirit_task_success: {report['h2']['spirit_task_success']}",
        f"h2_strongest_fixed_task_success: {report['h2']['strongest_fixed_task_success']}",
        f"h3_outcome: {report['h3']['outcome']}",
        f"h3_mean_delta: {report['h3']['ci']['mean']}",
        f"h3_ci_low: {report['h3']['ci']['ci_low']}",
        f"h3_ci_high: {report['h3']['ci']['ci_high']}",
        f"h3_w_null_delta: {report['h3']['w_null_delta']}",
        f"h3_invalid_leakage: {report['h3']['invalid_leakage']}",
        f"h4_check: {report['h4']['check']}",
        f"h4_n_diffs: {report['h4']['n_diffs']}",
        f"h4_permission_violations: {report['h4']['permission_violations']}",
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
    path.write_text("\n".join(lines), encoding="utf-8")


def write_failures(path: Path, failures: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in failures:
            handle.write(json.dumps(_json_ready(row), sort_keys=True) + "\n")


def run_all_worlds(
    seeds: Sequence[int], split: str, collect_failures: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    held: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    for world in WORLDS:
        table = fit_world_table(world, TUNING_SEEDS, generate_cases)
        mode_probs = spirit_tuning_frequencies(world, TUNING_SEEDS, table, generate_cases)
        block, world_failures = run_world_split(
            world, seeds, split, table, mode_probs, collect_failures
        )
        held[world] = block
        failures.extend(world_failures)
    return held, failures


def dumps_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P-SPR-059")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--write-hashes", action="store_true")
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.write_hashes:
        write_sha256sums()
        return 0
    if not args.skip_hash_check:
        verify_sha256sums()
    sanity = run_sanity()
    print(json.dumps({"sanity": _json_ready(sanity)}, sort_keys=True))
    if sanity["status"] != "PASS":
        raise SystemExit("sanity FAIL")
    if args.sanity_only:
        return 0
    tuning_store, _tuning_failures = run_all_worlds(TUNING_SEEDS, "tune", collect_failures=False)
    held_store, failures = run_all_worlds(HELD_OUT_SEEDS, "held", collect_failures=True)
    report = build_report(sanity, held_store, tuning_store)
    first = dumps_report(report)
    report_again = build_report(sanity, held_store, tuning_store)
    second = dumps_report(report_again)
    if first != second:
        raise SystemExit("results.json is not byte-identical across two builds")
    (_DIRECTORY / "results.json").write_text(first, encoding="utf-8")
    write_failures(_DIRECTORY / "failures.jsonl", failures)
    write_summary(report, _DIRECTORY / "SUMMARY.txt")
    print(
        json.dumps(
            {
                "protocol_integrity": report["protocol_integrity"],
                "h1": report["h1"]["outcome"],
                "h2": report["h2"]["outcome"],
                "h3": report["h3"]["outcome"],
                "h4": report["h4"]["check"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
