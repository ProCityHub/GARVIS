"""Run the frozen Chapter 34 cross-domain transfer experiment.

The reference stays sealed until each prediction digest exists. Source
ranks and the gate threshold are frozen before any held-out task is scored.
Hypotheses are omitted when the oracle or shuffled-target check fails.
Nothing in this module imports runtime lattice code, opens a socket, or
converts candidate counts into energy.

Run from the repository root:

    python -m research.cross_domain_transfer.run_transfer
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from research.cross_domain_transfer.analysis import (
    TaskScore,
    arm_summary,
    auroc,
    bootstrap_mean_ci,
    brier_score,
    candidate_total,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    paired_errors,
    paired_first_correct,
    paired_flags,
    youden_table,
)
from research.cross_domain_transfer.arms import (
    ArmResult,
    exhaustive_search,
    exhaustive_still_contains,
    gated_transfer,
    library_without,
    limited_search,
    memory_scan,
    oracle_search,
    permute_order,
    transfer_search,
)
from research.cross_domain_transfer.families import (
    LIBRARY_FAMILIES,
    LIMITED_FAMILIES,
    MEMORY_FAMILIES,
    mean_relative_error,
)
from research.cross_domain_transfer.tasks import (
    ACCEPT_TOL,
    AUROC_MIN,
    BRIER_SCALE,
    CANDIDATE_RATIO_MAX,
    FROZEN_ON,
    GATE_GRID,
    H1_BOOTSTRAP_SEED,
    H2_COST_R_SEED,
    H2_COST_S_SEED,
    H2_RECOVERY_R_SEED,
    H2_RECOVERY_S_SEED,
    H3_ERROR_T_SEED,
    H3_ERROR_TG_SEED,
    HELD_OUT_SEEDS,
    MIN_CLASS,
    N_BOOTSTRAP,
    N_PER_SEED,
    NONINFERIORITY_MARGIN,
    ORACLE_MIN,
    RANDOM_ORDER_SEED,
    RATE_MARGIN,
    RECOVERY_TOL,
    SHUFFLE_RANK_SEED,
    SHUFFLED_TARGET_MAX,
    SOURCE_DOMAINS,
    SOURCE_SEEDS,
    STUDY_ID,
    TARGET_DOMAINS,
    TASKS_PER_ARM,
    TUNING_SEEDS,
    RevealedReference,
    SealedTask,
    generate_split,
    prediction_digest,
    shuffle_responses,
    stream_seed,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "families.py",
    "tasks.py",
    "arms.py",
    "analysis.py",
    "run_transfer.py",
)
_DIRECTORY = Path(__file__).resolve().parent
_ARM_ORDER = ("T", "TG", "E", "S", "R", "L", "oracle", "shuffled_target")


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


def code_digests(directory: Path | None = None) -> dict[str, str]:
    """SHA-256 of the hash-locked files, in frozen order."""

    root = directory or _DIRECTORY
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in HASHED_FILES}


def _assert_design() -> None:
    source_names = {domain.name for domain in SOURCE_DOMAINS}
    target_names = {domain.name for domain in TARGET_DOMAINS}
    if source_names & target_names:
        raise RuntimeError("source and target domain names overlap")
    windows = sorted((domain.lo, domain.hi) for domain in SOURCE_DOMAINS + TARGET_DOMAINS)
    for (_lo, hi), (next_lo, _next_hi) in zip(windows, windows[1:], strict=False):
        if hi > next_lo:
            raise RuntimeError("domain windows overlap")
    flat = list(SOURCE_SEEDS) + list(TUNING_SEEDS) + list(HELD_OUT_SEEDS)
    if len(flat) != len(set(flat)):
        raise RuntimeError("calibration seeds are not disjoint")
    if len(HELD_OUT_SEEDS) < 10 or len(SOURCE_SEEDS) < 10 or len(TUNING_SEEDS) < 10:
        raise RuntimeError("each split needs at least ten seeds")
    if N_PER_SEED * len(HELD_OUT_SEEDS) < TASKS_PER_ARM:
        raise RuntimeError("held-out design is below the preregistered size")
    if "inverse_sqrt" in LIMITED_FAMILIES:
        raise RuntimeError("limited search must exclude inverse-sqrt")


def _recovered(result: ArmResult, revealed: RevealedReference) -> bool:
    if result.abstained or result.family is None or not result.y_hat:
        return False
    if result.family != revealed.family:
        return False
    if result.family == "power":
        if len(result.params) < 2 or len(revealed.params) < 1:
            return False
        if abs(result.params[0] - revealed.params[0]) > 1e-12:
            return False
    error = mean_relative_error(result.y_hat, revealed.noiseless_test)
    return error <= RECOVERY_TOL


def _score(
    arm: str,
    seed: int,
    index: int,
    task: SealedTask,
    result: ArmResult,
    fingerprint: Any,
) -> TaskScore:
    """Hash the commitment, then open the seal."""

    canonical = f"{arm}|{seed}|{index}|{result.abstained}|{result.family}|{result.params}"
    fingerprint.update(canonical.encode("utf-8"))
    digest = prediction_digest(arm, seed, index, result.abstained, result.family, result.params)
    seal = task.seal()
    if seal.revealed:
        raise RuntimeError("reference was visible before the prediction hash")
    revealed = seal.reveal(digest)
    recovered = _recovered(result, revealed)
    if result.abstained or not result.y_hat:
        held_out: float | None = None
    else:
        held_out = mean_relative_error(result.y_hat, revealed.y_test)
    first_correct = result.candidates if result.accepted and recovered else None
    leaked = result.stage == "transfer" and result.family not in MEMORY_FAMILIES
    if leaked and result.family is not None:
        raise RuntimeError("transfer stage emitted a family that is not in memory")
    return TaskScore(
        arm=arm,
        seed=seed,
        task_index=index,
        family=revealed.family,
        in_memory=revealed.in_memory,
        recovered=recovered,
        candidates=result.candidates,
        candidates_to_first_correct=first_correct,
        held_out_error=held_out,
        abstained=result.abstained,
        gate_score=result.gate_score,
        stage=result.stage,
        prediction_hash=digest,
    )


def _source_order(
    rows: list[tuple[int, int, SealedTask]],
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Rank memory families by verified recoveries. Target rows are not read."""

    counts = {name: 0 for name in MEMORY_FAMILIES}
    for seed, index, task in rows:
        family = task.oracle_family()
        if family not in MEMORY_FAMILIES:
            continue
        result = oracle_search(task.visible(), family)
        digest = prediction_digest(
            "source",
            seed,
            index,
            result.abstained,
            result.family,
            result.params,
        )
        revealed = task.seal().reveal(digest)
        if _recovered(result, revealed):
            counts[family] += 1
    tie = {name: position for position, name in enumerate(MEMORY_FAMILIES)}
    order = tuple(sorted(MEMORY_FAMILIES, key=lambda name: (-counts[name], tie[name])))
    return order, counts


def _tuning_threshold(
    order: tuple[str, ...],
    rows: list[tuple[int, int, SealedTask]],
) -> tuple[float, list[dict[str, object]]]:
    """Choose the gate on tuning rows only. Held-out rows are not read."""

    scores: list[float] = []
    labels: list[int] = []
    for _seed, _index, task in rows:
        best = memory_scan(task.visible(), order)
        family = task.oracle_family()
        label = 0 if family in MEMORY_FAMILIES else 1
        score = best.gate_score if best.gate_score is not None else 1.0
        scores.append(score)
        labels.append(label)
    return youden_table(scores, labels, GATE_GRID)


def _evaluate_split(
    rows: list[tuple[int, int, SealedTask]],
    order: tuple[str, ...],
    shuffled_order: tuple[str, ...],
    threshold: float,
    fingerprint: Any,
) -> dict[str, list[TaskScore]]:
    scored: dict[str, list[TaskScore]] = {name: [] for name in _ARM_ORDER}
    for seed, index, task in rows:
        visible = task.visible()
        random_seed = RANDOM_ORDER_SEED * 1_000_003 + stream_seed(seed, index)
        random_order = permute_order(order, random_seed)
        produced: dict[str, ArmResult] = {
            "T": transfer_search(visible, order),
            "TG": gated_transfer(visible, order, threshold),
            "E": exhaustive_search(visible),
            "S": transfer_search(visible, shuffled_order),
            "R": transfer_search(visible, random_order),
            "L": limited_search(visible),
            "oracle": oracle_search(visible, task.oracle_family()),
            "shuffled_target": transfer_search(shuffle_responses(visible, seed, index), order),
        }
        for name in _ARM_ORDER:
            scored[name].append(_score(name, seed, index, task, produced[name], fingerprint))
    return scored


def _leave_one_out(
    rows: list[tuple[int, int, SealedTask]],
    order: tuple[str, ...],
    threshold: float,
) -> dict[str, Any]:
    """Recovery of a removed family counts only when the fallback stage produced it."""

    by_family: dict[str, dict[str, int]] = {}
    transfer_total = 0
    fallback_total = 0
    for family in MEMORY_FAMILIES:
        if not exhaustive_still_contains(family):
            raise RuntimeError("exhaustive library lost a memory family")
        reduced = library_without(family, order)
        subset = [row for row in rows if row[2].oracle_family() == family]
        transfer_hits = 0
        fallback_hits = 0
        for seed, index, task in subset:
            result = gated_transfer(task.visible(), reduced, threshold)
            if result.stage == "transfer" and result.family == family:
                raise RuntimeError("transfer stage named a family that had been removed")
            digest = prediction_digest(
                f"loo-{family}",
                seed,
                index,
                result.abstained,
                result.family,
                result.params,
            )
            revealed = task.seal().reveal(digest)
            if not _recovered(result, revealed):
                continue
            if result.stage == "transfer":
                transfer_hits += 1
            elif result.stage == "fallback":
                fallback_hits += 1
        by_family[family] = {
            "n": len(subset),
            "transfer_recoveries": transfer_hits,
            "fallback_recoveries": fallback_hits,
        }
        transfer_total += transfer_hits
        fallback_total += fallback_hits
    counts = {family: payload["n"] for family, payload in by_family.items()}
    return {
        "name": "leave_one_family_out",
        "transfer_attributable_recoveries": transfer_total,
        "fallback_recoveries": fallback_total,
        "by_family": by_family,
        "statement": (
            "Recovery attributable to transfer is the count above. "
            "A removed family is not a transfer discovery."
        ),
        "outcome": outcome_h4(transfer_total, counts),
    }


def _probability(score: float) -> float:
    scaled = score / BRIER_SCALE
    if scaled < 0.0:
        return 0.0
    if scaled > 1.0:
        return 1.0
    return scaled


def _gate_block(records: list[TaskScore]) -> dict[str, Any]:
    scores = [record.gate_score for record in records if record.gate_score is not None]
    labels = [0 if record.in_memory else 1 for record in records if record.gate_score is not None]
    if len(scores) != len(labels):
        raise RuntimeError("gate scores and labels diverged")
    probabilities = [_probability(score) for score in scores]
    positives = sum(labels)
    negatives = len(labels) - positives
    return {
        "auroc": auroc(scores, labels),
        "brier": brier_score(probabilities, labels),
        "n": len(labels),
        "n_memory_wrong": positives,
        "n_memory_right": negatives,
        "auroc_minimum": AUROC_MIN,
        "minimum_class_count": MIN_CLASS,
        "probability_map": "clip(validation_residual / 0.5, 0, 1)",
    }


def _null_hypotheses() -> dict[str, None]:
    return {"h1": None, "h2": None, "h3": None, "h4": None}


def _hypotheses(
    scored: dict[str, list[TaskScore]],
    gate: dict[str, Any],
    leave_one_out: dict[str, Any],
) -> dict[str, Any]:
    transfer = scored["T"]
    gated = scored["TG"]
    exhaustive = scored["E"]
    shuffled = scored["S"]
    random_arm = scored["R"]
    oom_t = [record for record in transfer if not record.in_memory]
    oom_e = [record for record in exhaustive if not record.in_memory]
    oom_tg = [record for record in gated if not record.in_memory]
    h1_interval = bootstrap_mean_ci(
        paired_flags(transfer, exhaustive),
        seed=H1_BOOTSTRAP_SEED,
    )
    candidates_t = candidate_total(transfer)
    candidates_e = candidate_total(exhaustive)
    ratio = None if candidates_e == 0 else candidates_t / candidates_e
    recovery_s = bootstrap_mean_ci(
        paired_flags(transfer, shuffled),
        seed=H2_RECOVERY_S_SEED,
    )
    recovery_r = bootstrap_mean_ci(
        paired_flags(transfer, random_arm),
        seed=H2_RECOVERY_R_SEED,
    )
    cost_s = bootstrap_mean_ci(
        paired_first_correct(shuffled, transfer, random_arm),
        seed=H2_COST_S_SEED,
    )
    cost_r = bootstrap_mean_ci(
        paired_first_correct(random_arm, transfer, shuffled),
        seed=H2_COST_R_SEED,
    )
    error_t = bootstrap_mean_ci(
        paired_errors(oom_t, oom_e),
        seed=H3_ERROR_T_SEED,
    )
    error_tg = bootstrap_mean_ci(
        paired_errors(oom_tg, oom_e),
        seed=H3_ERROR_TG_SEED,
    )
    h1 = {
        "name": "efficiency",
        "contrast": "recovery T minus E",
        "interval": h1_interval,
        "candidate_ratio_max": CANDIDATE_RATIO_MAX,
        "candidates_t": candidates_t,
        "candidates_e": candidates_e,
        "candidate_ratio": ratio,
        "rate_margin": RATE_MARGIN,
        "outcome": outcome_h1(h1_interval, candidates_t, candidates_e),
    }
    h2 = {
        "name": "memory_content",
        "recovery_margin": RATE_MARGIN,
        "recovery_t_minus_s": recovery_s,
        "recovery_t_minus_r": recovery_r,
        "cost_contrast": "candidates-to-first-correct, control minus T, jointly recovered",
        "cost_s_minus_t": cost_s,
        "cost_r_minus_t": cost_r,
        "outcome": outcome_h2(recovery_s, recovery_r, cost_s, cost_r),
    }
    h3 = {
        "name": "negative_control",
        "population": "out_of_memory_tasks",
        "error_t_minus_e": error_t,
        "error_tg_minus_e": error_tg,
        "noninferiority_margin": NONINFERIORITY_MARGIN,
        "gate": gate,
        "outcome": outcome_h3(
            error_t,
            error_tg,
            gate["auroc"] if isinstance(gate["auroc"], float) else None,
            int(gate["n_memory_wrong"]),
            int(gate["n_memory_right"]),
        ),
    }
    h4 = leave_one_out
    return {"h1": h1, "h2": h2, "h3": h3, "h4": h4}


def build_report() -> dict[str, Any]:
    """Score the locked study. Wall-clock is not read and is not stored."""

    _assert_design()
    fingerprint = hashlib.sha256()
    source_rows = generate_split(SOURCE_SEEDS, SOURCE_DOMAINS)
    order, success_counts = _source_order(source_rows)
    tuning_rows = generate_split(TUNING_SEEDS, TARGET_DOMAINS)
    threshold, tuning_table = _tuning_threshold(order, tuning_rows)
    shuffled_order = permute_order(order, SHUFFLE_RANK_SEED)
    held_out = generate_split(HELD_OUT_SEEDS, TARGET_DOMAINS)
    scored = _evaluate_split(held_out, order, shuffled_order, threshold, fingerprint)
    gate = _gate_block(scored["TG"])
    for record, gated in zip(scored["T"], scored["TG"], strict=True):
        if record.in_memory != gated.in_memory or record.family != gated.family:
            raise RuntimeError("aligned arms disagree on the sealed task")
    leave = _leave_one_out(held_out, order, threshold)
    oracle_rate = arm_summary(scored["oracle"])["recovery_rate"]
    shuffled_rate = arm_summary(scored["shuffled_target"])["recovery_rate"]
    oracle_pass = isinstance(oracle_rate, float) and oracle_rate >= ORACLE_MIN
    shuffled_pass = isinstance(shuffled_rate, float) and shuffled_rate < SHUFFLED_TARGET_MAX
    size_pass = all(len(scored[name]) == TASKS_PER_ARM for name in _ARM_ORDER)
    sanity_valid = oracle_pass and shuffled_pass and size_pass
    hypotheses: dict[str, Any]
    if sanity_valid:
        hypotheses = _hypotheses(scored, gate, leave)
    else:
        hypotheses = _null_hypotheses()
        leave = {**leave, "outcome": None}
        hypotheses["h4"] = None
    arms = []
    for name in _ARM_ORDER:
        payload = arm_summary(scored[name])
        payload["arm"] = name
        payload["contrast_role"] = "reported_only" if name == "L" else "estimator"
        if name == "L":
            payload["excludes"] = "inverse_sqrt"
            payload["superiority_claim"] = False
        arms.append(payload)
    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "record_type": "RR",
        "status": "HYPOTHESIS_UNDER_TEST",
        "benchmark": "chapter_34_cross_domain_transfer",
        "data": "synthetic",
        "canonical_modified": False,
        "runtime_import": False,
        "network_calls": False,
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "fibonacci_superiority": "NOT_CLAIMED",
            "measurement_only": True,
        },
        "design": {
            "n_per_seed": N_PER_SEED,
            "tasks_per_arm": TASKS_PER_ARM,
            "source_seeds": list(SOURCE_SEEDS),
            "tuning_seeds": list(TUNING_SEEDS),
            "held_out_seeds": list(HELD_OUT_SEEDS),
            "source_domains": [domain.name for domain in SOURCE_DOMAINS],
            "target_domains": [domain.name for domain in TARGET_DOMAINS],
            "library": list(LIBRARY_FAMILIES),
            "memory_families": list(MEMORY_FAMILIES),
            "limited_families": list(LIMITED_FAMILIES),
            "bootstrap_resamples": N_BOOTSTRAP,
            "acceptance_tolerance": ACCEPT_TOL,
            "recovery_tolerance": RECOVERY_TOL,
        },
        "source_ranking": {
            "order": list(order),
            "verified_success_counts": success_counts,
            "selected_on": "source_domains_only",
        },
        "shuffled_memory_order": list(shuffled_order),
        "threshold": {
            "value": threshold,
            "rule": "max_youden_then_larger_threshold",
            "selected_on": "tuning_seeds_only",
            "grid": list(GATE_GRID),
        },
        "tuning_table": tuning_table,
        "sanity": {
            "oracle_recovery": oracle_rate,
            "oracle_minimum": ORACLE_MIN,
            "oracle_check": "PASS" if oracle_pass else "FAIL",
            "shuffled_target_recovery": shuffled_rate,
            "shuffled_target_maximum": SHUFFLED_TARGET_MAX,
            "shuffled_target_check": "PASS" if shuffled_pass else "FAIL",
            "tasks_per_arm": TASKS_PER_ARM,
            "size_check": "PASS" if size_pass else "FAIL",
            "valid": sanity_valid,
            "check": "PASS" if sanity_valid else "FAIL",
        },
        "hypotheses_reported": sanity_valid,
        "h1": hypotheses["h1"],
        "h2": hypotheses["h2"],
        "h3": hypotheses["h3"],
        "h4": hypotheses["h4"] if sanity_valid else None,
        "leave_one_out_counts": leave["by_family"] if sanity_valid else leave.get("by_family"),
        "arms": arms,
        "limited_search": {
            "arm": "L",
            "used_in_contrasts": False,
            "excludes": "inverse_sqrt",
            "reason": "reported because the book excluded inverse-sqrt; not a superiority baseline",
        },
        "costs_are_not_energy": True,
        "energy_conversion": "NOT_PERFORMED",
        "wall_clock": {
            "included_in_this_json": False,
            "unit": "seconds",
            "separate_from_recovery": True,
        },
        "prediction_fingerprint_sha256": fingerprint.hexdigest(),
        "code_sha256": code_digests(),
    }


def render_report(report: dict[str, Any]) -> str:
    """Deterministic JSON with a trailing newline and sorted keys."""

    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_summary(report: dict[str, Any], wall_clock_seconds: float) -> str:
    """Plain summary. Latency is its own line and is not an energy figure."""

    sanity = report["sanity"]
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_34_cross_domain_transfer",
        f"sanity_check: {sanity['check']}",
        f"oracle_check: {sanity['oracle_check']}",
        f"shuffled_target_check: {sanity['shuffled_target_check']}",
        f"hypotheses_reported: {str(report['hypotheses_reported']).lower()}",
        f"wall_clock_seconds: {wall_clock_seconds:.6f}",
        "energy_conversion: not_performed",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "fibonacci_superiority: NOT_CLAIMED",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
        "limited_search_used_in_contrasts: false",
    ]
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        if isinstance(block, dict):
            lines.append(f"{key}_outcome: {block['outcome']}")
            if key == "h1":
                lines.append(f"h1_mean: {block['interval']['mean']}")
                lines.append(f"h1_ci_low: {block['interval']['ci_low']}")
                lines.append(f"h1_ci_high: {block['interval']['ci_high']}")
                lines.append(f"h1_candidate_ratio: {block['candidate_ratio']}")
            elif key == "h2":
                lines.append(f"h2_cost_s_mean: {block['cost_s_minus_t']['mean']}")
                lines.append(f"h2_cost_s_ci_low: {block['cost_s_minus_t']['ci_low']}")
                lines.append(f"h2_cost_s_ci_high: {block['cost_s_minus_t']['ci_high']}")
                lines.append(f"h2_cost_r_mean: {block['cost_r_minus_t']['mean']}")
                lines.append(f"h2_cost_r_ci_low: {block['cost_r_minus_t']['ci_low']}")
                lines.append(f"h2_cost_r_ci_high: {block['cost_r_minus_t']['ci_high']}")
            elif key == "h3":
                lines.append(f"h3_error_t_mean: {block['error_t_minus_e']['mean']}")
                lines.append(f"h3_error_t_ci_low: {block['error_t_minus_e']['ci_low']}")
                lines.append(f"h3_error_t_ci_high: {block['error_t_minus_e']['ci_high']}")
                lines.append(f"h3_error_tg_mean: {block['error_tg_minus_e']['mean']}")
                lines.append(f"h3_error_tg_ci_low: {block['error_tg_minus_e']['ci_low']}")
                lines.append(f"h3_error_tg_ci_high: {block['error_tg_minus_e']['ci_high']}")
                lines.append(f"h3_auroc: {block['gate']['auroc']}")
                lines.append(f"h3_brier: {block['gate']['brier']}")
            elif key == "h4":
                lines.append(
                    "h4_transfer_attributable_recoveries: "
                    f"{block['transfer_attributable_recoveries']}"
                )
                lines.append(f"h4_fallback_recoveries: {block['fallback_recoveries']}")
        else:
            lines.append(f"{key}_outcome: not_reported")
    for payload in report["arms"]:
        arm = payload["arm"]
        lines.append(f"recovery_{arm}: {payload['recovery_rate']}")
        lines.append(f"candidates_{arm}: {payload['costs']['candidates_evaluated']}")
        lines.append(
            f"mean_held_out_relative_error_{arm}: {payload['mean_held_out_relative_error']}"
        )
        lines.append(
            f"median_held_out_relative_error_{arm}: {payload['median_held_out_relative_error']}"
        )
        lines.append(f"abstention_rate_{arm}: {payload['abstention_rate']}")
    lines.append(
        "This file is a measurement of a synthetic transfer task. "
        "It does not establish general intelligence or consciousness."
    )
    return "\n".join(lines) + "\n"


def run() -> tuple[dict[str, Any], float]:
    """Verify the hash lock, then score the locked study once."""

    verify_sha256sums()
    started = time.perf_counter()
    report = build_report()
    elapsed = time.perf_counter() - started
    return report, elapsed


def _print_summary(report: dict[str, Any], wall_clock_seconds: float) -> None:
    sanity = report["sanity"]
    print(f"study: {report['study_id']} sanity: {sanity['check']}")
    print(f"wall_clock_seconds: {wall_clock_seconds:.6f}")
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        outcome = block["outcome"] if isinstance(block, dict) else "not_reported"
        print(f"{key}: {outcome}")
    print(f"lattice_law: {report['epistemic_status']['lattice_law']}")
    print(f"scalar_phi_formula: {report['epistemic_status']['scalar_phi_formula']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Chapter 34 transfer experiment.")
    parser.add_argument("--out", type=Path, default=None, help="Write deterministic results JSON.")
    parser.add_argument("--summary", type=Path, default=None, help="Write the plain-text summary.")
    args = parser.parse_args(argv)
    report, elapsed = run()
    rendered = render_report(report)
    if json.loads(rendered) != report:
        raise SystemExit("rendered report does not reload to the same object")
    _print_summary(report, elapsed)
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    if args.summary is not None:
        args.summary.write_text(render_summary(report, elapsed), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
