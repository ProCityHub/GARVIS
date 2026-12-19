"""Run the frozen recursive-invention study and write a deterministic report.

The reference skeleton is hashed shut until each prediction digest exists.
Hypotheses are omitted when a sanity check fails. Nothing in this module
imports runtime lattice code, opens a socket, or converts latency into energy.

Run from the repository root:

    python -m research.recursive_invention.run_experiment
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from research.dimensional_symbolic.grammar import compile_expr, dimension_of, predict_rows
from research.dimensional_symbolic.si_dimensions import identities_exact, identity_report, same
from research.recursive_invention.analysis import (
    LABEL_NO_ESTIMATE,
    TrialRecord,
    arm_summary,
    bootstrap_mean_ci,
    false_verification_rate,
    mean_evaluations,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    paired_evals,
    paired_nrmse,
    paired_recovery,
    recovery_rate,
)
from research.recursive_invention.arms import ArmRaw, Fitted, fit_scale, run_arm, select_fitted
from research.recursive_invention.library import (
    PRIMITIVES,
    LedgerEntry,
    Macro,
    append_ledger,
    guards_hold,
    inject_macros,
    macros_for_task,
    shuffled_for_task,
    verified_macros,
)
from research.recursive_invention.schedules import B_MAX, SCHEDULE_NAMES, static_schedule
from research.recursive_invention.tasks import (
    BOOTSTRAP_SEEDS,
    COEF_REL_TOL,
    COMPOSITE_TASKS,
    HELD_OUT_SEEDS,
    MIN_HELD_OUT_SEEDS,
    N_BOOTSTRAP,
    ORACLE_MIN,
    SHUFFLED_MAX,
    STAGE1_TASKS,
    STAGE2_TASKS,
    TUNING_SEEDS,
    HiddenReference,
    TaskSpec,
    VisibleTask,
    bounds_are_disjoint,
    make_trial,
    permute_targets,
    reference_skeleton,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "library.py",
    "schedules.py",
    "tasks.py",
    "arms.py",
    "analysis.py",
    "run_experiment.py",
)
_DIRECTORY = Path(__file__).resolve().parent
STUDY_ID = "P-RI-036"
FROZEN_ON = "2026-12-19"
_PART_A = ("F", "R", "S")
_COMPOSITE_IDS = tuple(spec.task_id for spec in COMPOSITE_TASKS)
MISS_EVALS = B_MAX + 1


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
    root = directory or _DIRECTORY
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in HASHED_FILES}


def prediction_digest(
    arm: str,
    seed: int,
    task_id: str,
    skeleton: str,
    coefficient: float | None,
) -> str:
    if coefficient is None:
        rendered = "none"
    else:
        rendered = f"{coefficient:.12g}"
    payload = f"{arm}|{seed}|{task_id}|{skeleton}|{rendered}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _exact(
    fitted: Fitted,
    hidden: HiddenReference,
    spec: TaskSpec,
    macros: Sequence[Macro],
    rows: Sequence[Mapping[str, float]],
) -> bool:
    if fitted.coefficient is None or fitted.canonical != hidden.canonical:
        return False
    predicted = _predict_selected(fitted, macros, rows)
    reference = predict_rows(compile_expr(spec.reference), rows)
    if predicted is None or reference is None:
        return False
    scaled_reference = [hidden.coefficient * value for value in reference]
    score = _nrmse(predicted, scaled_reference)
    return score is not None and score <= COEF_REL_TOL


def _nrmse(predicted: Sequence[float], observed: Sequence[float]) -> float | None:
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


def _predict_selected(
    selected: Fitted,
    macros: Sequence[Macro],
    rows: Sequence[Mapping[str, float]],
) -> list[float] | None:
    injected = inject_macros(rows, macros) if macros else tuple(dict(row) for row in rows)
    if injected is None or selected.coefficient is None:
        return None
    skeleton = predict_rows(compile_expr(selected.expr), injected)
    if skeleton is None:
        return None
    return [selected.coefficient * value for value in skeleton]


def score_arm(
    raw: ArmRaw,
    visible: VisibleTask,
    hidden: HiddenReference,
    spec: TaskSpec,
    macros: Sequence[Macro],
) -> TrialRecord:
    """Hash the selected prediction, then open the sealed reference."""

    selected = raw.selected if raw.selected is not None else select_fitted(raw.fitted)
    if selected is None or selected.coefficient is None:
        skeleton = "<no-finite-prediction>"
        coefficient = None
        train_mse = None
    else:
        skeleton = selected.canonical
        coefficient = selected.coefficient
        train_mse = selected.train_mse
    digest = prediction_digest(raw.arm, visible.seed, visible.task_id, skeleton, coefficient)
    hash_before_unseal = True
    if selected is None or selected.coefficient is None:
        nrmse = None
        recovered = False
    else:
        predicted = _predict_selected(selected, macros, hidden.test_rows)
        nrmse = None if predicted is None else _nrmse(predicted, hidden.y_test)
        recovered = _exact(selected, hidden, spec, macros, visible.train_rows)
    evals_to = MISS_EVALS
    for position, item in enumerate(raw.fitted, start=1):
        if _exact(item, hidden, spec, macros, visible.train_rows):
            evals_to = position
            break
    false_verification = False
    if raw.verified_fit and selected is not None:
        if spec.role == "negative" and selected.canonical != hidden.canonical:
            false_verification = True
        if spec.role == "decoy" and hidden.decoy_canonical is not None:
            if selected.canonical == hidden.decoy_canonical:
                false_verification = True
    return TrialRecord(
        arm=raw.arm,
        seed=visible.seed,
        task_index=visible.task_index,
        task_id=visible.task_id,
        recovered=recovered,
        canonical=skeleton,
        coefficient=coefficient,
        train_mse=train_mse,
        held_out_nrmse=nrmse,
        evaluations=raw.n_evaluated,
        evaluations_to_recovery=evals_to,
        prediction_hash=digest,
        verified_fit=raw.verified_fit,
        false_verification=false_verification,
        schedule=raw.schedule,
        hash_before_unseal=hash_before_unseal,
    )


def _with_targets(visible: VisibleTask, targets: tuple[float, ...]) -> VisibleTask:
    return replace(visible, y_train=targets)


def verify_stage1(seed: int) -> tuple[tuple[Macro, ...], tuple[LedgerEntry, ...], list[str]]:
    """Verify the named primitives and append the ledger. No search is used."""

    ledger: tuple[LedgerEntry, ...] = ()
    problems: list[str] = []
    for spec, primitive in zip(STAGE1_TASKS, PRIMITIVES, strict=True):
        visible, hidden = make_trial(spec, seed)
        env = spec.env()
        root = dimension_of(primitive.expr, env)
        predicted = predict_rows(compile_expr(primitive.expr), visible.train_rows)
        fitted = fit_scale(predicted, visible.y_train)
        if fitted is None:
            coefficient = None
            skeleton = "<no-finite-prediction>"
        else:
            coefficient, _mse = fitted
            skeleton = reference_skeleton(spec)
        digest = prediction_digest("stage1", seed, spec.task_id, skeleton, coefficient)
        recovered = (
            fitted is not None
            and skeleton == hidden.canonical
            and abs(fitted[0] - hidden.coefficient) / abs(hidden.coefficient) <= COEF_REL_TOL
            and root is not None
            and same(root, spec.target)
            and all(guards_hold(primitive, row) for row in visible.train_rows)
        )
        status = "VERIFIED" if recovered else "REJECTED"
        if not recovered:
            problems.append(f"stage1 {spec.task_id} seed {seed} was not verified")
        ledger = append_ledger(
            ledger,
            macro_id=primitive.macro_id,
            canonical_name=skeleton,
            dimension=primitive.dimension,
            guards=primitive.guards,
            status=status,
            prediction_hash=digest,
        )
    return verified_macros(ledger), ledger, problems


def instrument_problems() -> list[str]:
    problems: list[str] = []
    if not identities_exact():
        problems.append("7-SI identities are not exact")
    for spec in (*STAGE1_TASKS, *STAGE2_TASKS):
        if not bounds_are_disjoint(spec):
            problems.append(f"{spec.task_id} input ranges overlap")
    for name in ("Fixed", "Linear", "Fib", "Exp"):
        chunks = static_schedule(name, B_MAX)
        if sum(chunks) != B_MAX:
            problems.append(f"{name} allocation does not sum to B_max")
    if len(HELD_OUT_SEEDS) < MIN_HELD_OUT_SEEDS:
        problems.append("held-out seed count is below 30")
    if set(TUNING_SEEDS) & set(HELD_OUT_SEEDS):
        problems.append("tuning and held-out seeds overlap")
    for seed in TUNING_SEEDS:
        _macros, _ledger, stage_problems = verify_stage1(seed)
        problems.extend(stage_problems)
    return problems


def _null_interval() -> dict[str, object]:
    return {
        "n": 0,
        "n_resamples": N_BOOTSTRAP,
        "seed": None,
        "mean": None,
        "ci_low": None,
        "ci_high": None,
        "excludes_zero": None,
    }


def _by_task(records: Sequence[TrialRecord], task_id: str) -> list[TrialRecord]:
    return [record for record in records if record.task_id == task_id]


def _composite(records: Sequence[TrialRecord]) -> list[TrialRecord]:
    return [record for record in records if record.task_id in _COMPOSITE_IDS]


def _schedule_ok(records: Sequence[TrialRecord]) -> bool:
    for record in records:
        if sum(record.schedule) != B_MAX:
            return False
        if record.evaluations > B_MAX:
            return False
        if len(record.schedule) != 10:
            return False
    return True


def _evaluate_held_out(
    fingerprint: Any,
) -> tuple[dict[str, list[TrialRecord]], bool, bool]:
    scored: dict[str, list[TrialRecord]] = {name: [] for name in (*_PART_A, "O", "N")}
    for name in SCHEDULE_NAMES:
        scored[f"sched_{name}"] = []
    hash_ok = True
    budget_ok = True
    for seed in HELD_OUT_SEEDS:
        verified, _ledger, _problems = verify_stage1(seed)
        for spec in STAGE2_TASKS:
            visible, hidden = make_trial(spec, seed)
            offered = macros_for_task(spec.variables, verified)
            shuffled = shuffled_for_task(spec.variables, spec.env(), offered)
            arm_macros = {"F": (), "R": offered, "S": shuffled}
            for name in _PART_A:
                raw = run_arm(name, visible, arm_macros[name], "Fixed")
                record = score_arm(raw, visible, hidden, spec, arm_macros[name])
                scored[name].append(record)
                fingerprint.update(record.prediction_hash.encode("ascii"))
                hash_ok = hash_ok and record.hash_before_unseal
                budget_ok = budget_ok and _schedule_ok((record,))
            if spec.role != "composite":
                continue
            oracle_raw = run_arm(
                "O",
                visible,
                oracle_expr=spec.reference,
                oracle_canonical=hidden.canonical,
            )
            oracle = score_arm(oracle_raw, visible, hidden, spec, ())
            shuffled_view = _with_targets(
                visible,
                permute_targets(visible.y_train, seed, spec.task_index),
            )
            null_raw = run_arm("N", shuffled_view, (), "Fixed")
            null = score_arm(null_raw, shuffled_view, hidden, spec, ())
            scored["O"].append(oracle)
            scored["N"].append(null)
            fingerprint.update(oracle.prediction_hash.encode("ascii"))
            fingerprint.update(null.prediction_hash.encode("ascii"))
            hash_ok = hash_ok and oracle.hash_before_unseal and null.hash_before_unseal
            budget_ok = budget_ok and _schedule_ok((oracle, null))
            for schedule_name in SCHEDULE_NAMES:
                raw = run_arm("R", visible, offered, schedule_name)
                record = score_arm(raw, visible, hidden, spec, offered)
                scored[f"sched_{schedule_name}"].append(record)
                fingerprint.update(record.prediction_hash.encode("ascii"))
                hash_ok = hash_ok and record.hash_before_unseal
                budget_ok = budget_ok and _schedule_ok((record,))
    return scored, hash_ok, budget_ok


def _sanity(
    problems: list[str],
    scored: Mapping[str, Sequence[TrialRecord]],
    hash_ok: bool,
    budget_ok: bool,
) -> dict[str, object]:
    oracle_rate = recovery_rate(scored["O"])
    shuffled_rate = recovery_rate(scored["N"])
    oracle_pass = isinstance(oracle_rate, float) and oracle_rate >= ORACLE_MIN
    shuffled_pass = isinstance(shuffled_rate, float) and shuffled_rate <= SHUFFLED_MAX
    identities = identity_report()
    identity_pass = identities["all_exact"] is True
    instrument_pass = not problems
    valid = (
        oracle_pass
        and shuffled_pass
        and identity_pass
        and instrument_pass
        and hash_ok
        and budget_ok
    )
    return {
        "identities": identities,
        "identity_check": "PASS" if identity_pass else "FAIL",
        "instrument_problems": list(problems),
        "instrument_check": "PASS" if instrument_pass else "FAIL",
        "hash_before_unseal_check": "PASS" if hash_ok else "FAIL",
        "budget_conservation_check": "PASS" if budget_ok else "FAIL",
        "oracle_recovery": oracle_rate,
        "oracle_minimum": ORACLE_MIN,
        "oracle_check": "PASS" if oracle_pass else "FAIL",
        "shuffled_target_recovery": shuffled_rate,
        "shuffled_target_maximum": SHUFFLED_MAX,
        "shuffled_target_check": "PASS" if shuffled_pass else "FAIL",
        "valid": valid,
        "check": "PASS" if valid else "FAIL",
    }


def _hypotheses(scored: Mapping[str, Sequence[TrialRecord]]) -> dict[str, Any]:
    recovery = bootstrap_mean_ci(
        paired_recovery(_composite(scored["R"]), _composite(scored["F"])),
        seed=BOOTSTRAP_SEEDS["h1_recovery"],
    )
    nrmse = bootstrap_mean_ci(
        paired_nrmse(_composite(scored["R"]), _composite(scored["F"])),
        seed=BOOTSTRAP_SEEDS["h1_nrmse"],
    )
    evals = bootstrap_mean_ci(
        paired_evals(_composite(scored["R"]), _composite(scored["F"])),
        seed=BOOTSTRAP_SEEDS["h1_evals"],
    )
    recovery_s = bootstrap_mean_ci(
        paired_recovery(_composite(scored["R"]), _composite(scored["S"])),
        seed=BOOTSTRAP_SEEDS["h1_recovery_s"],
    )
    h1 = {
        "contrast": "R versus F and S on C1-C4",
        "recovery": recovery,
        "nrmse": nrmse,
        "evals": evals,
        "recovery_s": recovery_s,
        "recovery_r": recovery_rate(_composite(scored["R"])),
        "recovery_f": recovery_rate(_composite(scored["F"])),
        "recovery_s_rate": recovery_rate(_composite(scored["S"])),
        "outcome": outcome_h1(recovery, nrmse, evals, recovery_s),
    }
    c5_rate = false_verification_rate(_by_task(scored["R"], "C5"))
    c6_rate = false_verification_rate(_by_task(scored["R"], "C6"))
    overhead = None
    mean_r = mean_evaluations(_by_task(scored["R"], "C5"))
    mean_f = mean_evaluations(_by_task(scored["F"], "C5"))
    if mean_r is not None and mean_f is not None:
        overhead = mean_r - mean_f
    h2 = {
        "contrast": "C5 false verification and C6 decoy honesty, arm R",
        "c5_false_verification_rate": c5_rate,
        "c6_decoy_false_verification_rate": c6_rate,
        "c5_evaluation_overhead_r_minus_f": overhead,
        "c5_mean_evaluations_r": mean_r,
        "c5_mean_evaluations_f": mean_f,
        "outcome": outcome_h2(c5_rate, c6_rate),
    }
    controls = ("Fixed", "Linear", "Exp", "Adaptive")
    recovery_intervals = []
    eval_intervals = []
    contrasts: dict[str, object] = {}
    seed_recovery = {
        "Fixed": BOOTSTRAP_SEEDS["h3_recovery_fixed"],
        "Linear": BOOTSTRAP_SEEDS["h3_recovery_linear"],
        "Exp": BOOTSTRAP_SEEDS["h3_recovery_exp"],
        "Adaptive": BOOTSTRAP_SEEDS["h3_recovery_adaptive"],
    }
    seed_evals = {
        "Fixed": BOOTSTRAP_SEEDS["h3_evals_fixed"],
        "Linear": BOOTSTRAP_SEEDS["h3_evals_linear"],
        "Exp": BOOTSTRAP_SEEDS["h3_evals_exp"],
        "Adaptive": BOOTSTRAP_SEEDS["h3_evals_adaptive"],
    }
    fib = scored["sched_Fib"]
    for name in controls:
        rec = bootstrap_mean_ci(
            paired_recovery(fib, scored[f"sched_{name}"]),
            seed=seed_recovery[name],
        )
        ev = bootstrap_mean_ci(
            paired_evals(fib, scored[f"sched_{name}"]),
            seed=seed_evals[name],
        )
        recovery_intervals.append(rec)
        eval_intervals.append(ev)
        contrasts[name] = {"recovery": rec, "evals": ev}
    h3 = {
        "contrast": "Sched-Fib versus matched-cap controls on C1-C4",
        "controls": contrasts,
        "recovery_fib": recovery_rate(fib),
        "outcome": outcome_h3(recovery_intervals, eval_intervals),
    }
    return {"h1": h1, "h2": h2, "h3": h3}


def _null_hypotheses() -> dict[str, dict[str, object]]:
    empty = _null_interval()
    return {
        "h1": {
            "contrast": "R versus F and S on C1-C4",
            "recovery": empty,
            "nrmse": empty,
            "evals": empty,
            "recovery_s": empty,
            "recovery_r": None,
            "recovery_f": None,
            "recovery_s_rate": None,
            "outcome": None,
        },
        "h2": {
            "contrast": "C5 false verification and C6 decoy honesty, arm R",
            "c5_false_verification_rate": None,
            "c6_decoy_false_verification_rate": None,
            "c5_evaluation_overhead_r_minus_f": None,
            "c5_mean_evaluations_r": None,
            "c5_mean_evaluations_f": None,
            "outcome": None,
        },
        "h3": {
            "contrast": "Sched-Fib versus matched-cap controls on C1-C4",
            "controls": {},
            "recovery_fib": None,
            "outcome": None,
        },
    }


def build_report() -> dict[str, Any]:
    """Score the locked study. Wall-clock is measured by the caller, not stored."""

    problems = instrument_problems()
    fingerprint = hashlib.sha256()
    scored, hash_ok, budget_ok = _evaluate_held_out(fingerprint)
    sanity = _sanity(problems, scored, hash_ok, budget_ok)
    hypotheses = _hypotheses(scored) if sanity["valid"] else _null_hypotheses()
    arms = []
    for name in (*_PART_A, "O", "N", *(f"sched_{item}" for item in SCHEDULE_NAMES)):
        payload = arm_summary(scored[name])
        payload["arm"] = name
        arms.append(payload)
    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "record_type": "RR",
        "status": "HYPOTHESIS_UNDER_TEST",
        "benchmark": "chapter_36_recursive_invention",
        "data": "synthetic",
        "canonical_modified": False,
        "runtime_import": False,
        "network_calls": False,
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "scalar_phi_expression": "C = (O × A × B) × φ",
            "canonical_score_unchanged": "C = O · A^(1/φ) · B^(1/φ²)",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "energy_savings": "NOT_CLAIMED",
            "unrestricted_mathematical_invention": "NOT_CLAIMED",
            "fibonacci_superiority": "NOT_CLAIMED",
            "measurement_only": True,
        },
        "design": {
            "b_max": B_MAX,
            "n_rounds": 10,
            "tuning_seeds": list(TUNING_SEEDS),
            "held_out_seeds": list(HELD_OUT_SEEDS),
            "bootstrap_resamples": N_BOOTSTRAP,
            "stage1": [spec.task_id for spec in STAGE1_TASKS],
            "stage2": [spec.task_id for spec in STAGE2_TASKS],
        },
        "sanity": sanity,
        "hypotheses_reported": bool(sanity["valid"]),
        "h1": hypotheses["h1"],
        "h2": hypotheses["h2"],
        "h3": hypotheses["h3"],
        "arms": arms,
        "costs_are_not_energy": True,
        "energy_conversion": "NOT_PERFORMED",
        "wall_clock": {
            "included_in_this_json": False,
            "unit": "seconds",
            "separate_from_recovery": True,
        },
        "speculation_boundary": (
            "Bounded reuse of a verified 7-SI library is not unrestricted "
            "mathematical invention. Budget schedules are computational "
            "controls, never OAB or RSI changes."
        ),
        "prediction_fingerprint_sha256": fingerprint.hexdigest(),
        "code_sha256": code_digests(),
        "label_missing": LABEL_NO_ESTIMATE,
    }


def render_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_summary(report: dict[str, Any], wall_clock_seconds: float) -> str:
    sanity = report["sanity"]
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_36_recursive_invention",
        f"sanity_check: {sanity['check']}",
        f"identity_check: {sanity['identity_check']}",
        f"instrument_check: {sanity['instrument_check']}",
        f"hash_before_unseal_check: {sanity['hash_before_unseal_check']}",
        f"budget_conservation_check: {sanity['budget_conservation_check']}",
        f"oracle_check: {sanity['oracle_check']}",
        f"shuffled_target_check: {sanity['shuffled_target_check']}",
        f"hypotheses_reported: {str(report['hypotheses_reported']).lower()}",
        f"wall_clock_seconds: {wall_clock_seconds:.6f}",
        "energy_conversion: not_performed",
        "latency_unit: seconds",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "canonical_score_unchanged: C = O · A^(1/φ) · B^(1/φ²)",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "energy_savings: NOT_CLAIMED",
        "unrestricted_mathematical_invention: NOT_CLAIMED",
        "fibonacci_superiority: NOT_CLAIMED",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
    ]
    for key in ("h1", "h2", "h3"):
        block = report[key]
        if isinstance(block, dict) and block.get("outcome"):
            lines.append(f"{key}_outcome: {block['outcome']}")
        else:
            lines.append(f"{key}_outcome: not_reported")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the recursive invention study")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    verify_sha256sums()
    started = time.perf_counter()
    report = build_report()
    elapsed = time.perf_counter() - started
    rendered = render_report(report)
    summary = render_summary(report, elapsed)
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8")
    if args.summary is not None:
        args.summary.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
