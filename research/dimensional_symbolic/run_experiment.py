"""Run the frozen dimensional study and write a deterministic report.

The reference skeleton is hashed shut until each prediction digest exists.
Hypotheses are omitted when a sanity check fails. Nothing in this module
imports runtime lattice code, opens a socket, or converts latency into energy.

Run from the repository root:

    python -m research.dimensional_symbolic.run_experiment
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

from research.dimensional_symbolic.analysis import (
    LABEL_NO_ESTIMATE,
    TrialRecord,
    arm_summary,
    bootstrap_mean_ci,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    outcome_h4,
    paired_evals_when_both_recovered,
    paired_nrmse,
    paired_recovery,
    recovery_rate,
    retention_rate,
)
from research.dimensional_symbolic.arms import ArmRaw, Fitted, run_arm
from research.dimensional_symbolic.grammar import codes_for, grammar_contains_tanh, predict_rows
from research.dimensional_symbolic.si_dimensions import identities_exact, identity_report
from research.dimensional_symbolic.tasks import (
    BOOTSTRAP_SEEDS,
    COEF_REL_TOL,
    HELD_OUT_SEEDS,
    N_BOOTSTRAP,
    N_TEST,
    N_TRAIN,
    NRMSE_GAP,
    ORACLE_MIN,
    PHYSICAL_TASKS,
    SHUFFLED_MAX,
    TASKS,
    TIE_MSE,
    TUNING_SEEDS,
    HiddenReference,
    VisibleTask,
    bounds_are_disjoint,
    cap_for,
    make_trial,
    permute_targets,
    reference_index,
    reference_skeleton,
)

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "si_dimensions.py",
    "grammar.py",
    "tasks.py",
    "arms.py",
    "analysis.py",
    "run_experiment.py",
)
_DIRECTORY = Path(__file__).resolve().parent
STUDY_ID = "P-DS-037"
FROZEN_ON = "2026-12-18"
_SEARCH_ARMS = ("D", "U", "R", "S")
_PHYSICAL_IDS = tuple(spec.task_id for spec in PHYSICAL_TASKS)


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


def prediction_digest(
    arm: str,
    seed: int,
    task_id: str,
    skeleton: str,
    coefficient: float | None,
) -> str:
    """Hash the prediction. The reference is not an input."""

    if coefficient is None:
        rendered = "none"
    else:
        rendered = f"{coefficient:.12g}"
    payload = f"{arm}|{seed}|{task_id}|{skeleton}|{rendered}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _exact(fitted: Fitted, hidden: HiddenReference) -> bool:
    if fitted.coefficient is None or fitted.canonical != hidden.canonical:
        return False
    scale = abs(hidden.coefficient)
    if scale < 1e-15:
        return abs(fitted.coefficient) <= 1e-8
    return abs(fitted.coefficient - hidden.coefficient) / scale <= COEF_REL_TOL


def _select(fitted: Sequence[Fitted]) -> Fitted | None:
    best: Fitted | None = None
    for item in fitted:
        if item.train_mse is None:
            continue
        if best is None or best.train_mse is None or item.train_mse < best.train_mse:
            best = item
    return best


def _nrmse(predicted: Sequence[float], observed: Sequence[float]) -> float | None:
    if not predicted or len(predicted) != len(observed):
        return None
    sse = 0.0
    energy = 0.0
    for pred, target in zip(predicted, observed, strict=True):
        if not _finite(pred) or not _finite(target):
            return None
        gap = pred - target
        sse += gap * gap
        energy += target * target
    rms = energy / len(observed)
    if rms <= 1e-18:
        return None
    return math.sqrt(sse / len(observed)) / math.sqrt(rms)


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def _predict_scaled(
    variables: tuple[str, ...],
    index: int,
    coefficient: float,
    rows: Sequence[Mapping[str, float]],
) -> list[float] | None:
    skeleton = predict_rows(codes_for(variables)[index], rows)
    if skeleton is None:
        return None
    return [coefficient * value for value in skeleton]


def _tie_stats(
    raw: ArmRaw,
    visible: VisibleTask,
    hidden: HiddenReference,
) -> tuple[int, float | None]:
    finite = [item for item in raw.fitted if item.train_mse is not None]
    if not finite:
        return 0, None
    best = min(item.train_mse for item in finite if item.train_mse is not None)
    tied: dict[str, Fitted] = {}
    for item in finite:
        if item.train_mse is None or abs(item.train_mse - best) >= TIE_MSE:
            continue
        current = tied.get(item.canonical)
        if current is None or (
            item.train_mse is not None
            and current.train_mse is not None
            and item.train_mse < current.train_mse
        ):
            tied[item.canonical] = item
    if len(tied) < 2:
        return len(tied), None
    scores: list[float] = []
    for item in tied.values():
        if item.coefficient is None:
            continue
        predicted = _predict_scaled(
            visible.variables, item.expr_index, item.coefficient, hidden.test_rows
        )
        if predicted is None:
            continue
        score = _nrmse(predicted, hidden.y_test)
        if score is not None:
            scores.append(score)
    if len(scores) < 2:
        return len(tied), None
    return len(tied), max(scores) - min(scores)


def score_arm(raw: ArmRaw, visible: VisibleTask, hidden: HiddenReference) -> TrialRecord:
    """Hash the selected prediction, then open the sealed reference."""

    selected = _select(raw.fitted)
    if selected is None or selected.coefficient is None:
        skeleton = "<no-finite-prediction>"
        coefficient = None
        train_mse = None
    else:
        skeleton = selected.canonical
        coefficient = selected.coefficient
        train_mse = selected.train_mse
    digest = prediction_digest(raw.arm, visible.seed, visible.task_id, skeleton, coefficient)
    if selected is None or selected.coefficient is None:
        nrmse = None
    else:
        predicted = _predict_scaled(
            visible.variables,
            selected.expr_index,
            selected.coefficient,
            hidden.test_rows,
        )
        nrmse = None if predicted is None else _nrmse(predicted, hidden.y_test)
    recovered = bool(selected is not None and _exact(selected, hidden))
    evals_to_first: int | None = None
    for position, item in enumerate(raw.fitted, start=1):
        if _exact(item, hidden):
            evals_to_first = position
            break
    tie_count, tie_gap = _tie_stats(raw, visible, hidden)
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
        evaluations_to_first_correct=evals_to_first,
        generated=raw.n_generated,
        pruned=raw.n_pruned,
        prediction_hash=digest,
        retained=True,
        tie_count=tie_count,
        tie_nrmse_gap=tie_gap,
    )


def _with_targets(visible: VisibleTask, targets: tuple[float, ...]) -> VisibleTask:
    return replace(visible, y_train=targets)


def instrument_problems() -> list[str]:
    """Software checks that do not read held-out recovery rates."""

    problems: list[str] = []
    if not identities_exact():
        problems.append("7-SI identities are not exact")
    for spec in TASKS:
        if not bounds_are_disjoint(spec):
            problems.append(f"{spec.task_id} input ranges overlap")
        if grammar_contains_tanh(spec.variables):
            problems.append(f"{spec.task_id} grammar emits tanh")
        if spec.role == "negative_a":
            if reference_index(spec) is not None:
                problems.append("tanh skeleton is inside the grammar")
            continue
        if spec.role != "physical":
            continue
        cap = cap_for(spec.task_index)
        index = reference_index(spec)
        if cap <= 0:
            problems.append(f"{spec.task_id} has an empty admissible set")
        if index is None:
            problems.append(f"{spec.task_id} reference skeleton is outside the grammar")
        elif index < cap:
            problems.append(f"{spec.task_id} reference sits inside the unconstrained prefix")
    problems.extend(_tuning_problems())
    return problems


def _prediction_key(
    visible: VisibleTask,
    item: Fitted,
) -> tuple[float, ...] | None:
    if item.coefficient is None:
        return None
    predicted = _predict_scaled(
        visible.variables,
        item.expr_index,
        item.coefficient,
        visible.train_rows,
    )
    if predicted is None:
        return None
    return tuple(round(value, 8) for value in predicted)


def _tuning_problems() -> list[str]:
    """The reference must be the selected skeleton and the unique best function."""

    problems: list[str] = []
    for spec in PHYSICAL_TASKS:
        for seed in TUNING_SEEDS:
            visible, hidden = make_trial(spec, seed)
            raw = run_arm("D", visible)
            selected = _select(raw.fitted)
            if selected is None or not _exact(selected, hidden) or selected.train_mse is None:
                problems.append(f"tuning {spec.task_id} seed {seed} did not select the reference")
                continue
            winner_key = _prediction_key(visible, selected)
            if winner_key is None:
                problems.append(f"tuning {spec.task_id} seed {seed} has no finite prediction")
                continue
            rival: float | None = None
            for item in raw.fitted:
                if item.train_mse is None:
                    continue
                key = _prediction_key(visible, item)
                if key is None or key == winner_key:
                    continue
                if rival is None or item.train_mse < rival:
                    rival = item.train_mse
            if rival is not None and rival - selected.train_mse <= TIE_MSE:
                problems.append(f"tuning {spec.task_id} seed {seed} has no unique MSE winner")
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


def _hypotheses(
    scored: dict[str, list[TrialRecord]],
) -> dict[str, Any]:
    physical = {
        name: [record for record in rows if record.task_id in _PHYSICAL_IDS]
        for name, rows in scored.items()
    }
    recovery = bootstrap_mean_ci(
        paired_recovery(physical["D"], physical["U"]),
        seed=BOOTSTRAP_SEEDS["h1_recovery"],
    )
    nrmse = bootstrap_mean_ci(
        paired_nrmse(physical["D"], physical["U"]),
        seed=BOOTSTRAP_SEEDS["h1_nrmse"],
    )
    resonance_d = recovery_rate(_by_task(scored["D"], "resonance"))
    resonance_u = recovery_rate(_by_task(scored["U"], "resonance"))
    rc_d = recovery_rate(_by_task(scored["D"], "rc_decay"))
    rc_u = recovery_rate(_by_task(scored["U"], "rc_decay"))
    h1 = {
        "contrast": "D - U on tasks 1-4",
        "recovery": recovery,
        "nrmse": nrmse,
        "resonance_recovery_d": resonance_d,
        "resonance_recovery_u": resonance_u,
        "rc_recovery_d": rc_d,
        "rc_recovery_u": rc_u,
        "outcome": outcome_h1(recovery, nrmse, resonance_d, resonance_u, rc_d, rc_u),
    }
    recovery_r = bootstrap_mean_ci(
        paired_recovery(physical["D"], physical["R"]),
        seed=BOOTSTRAP_SEEDS["h2_recovery_r"],
    )
    recovery_s = bootstrap_mean_ci(
        paired_recovery(physical["D"], physical["S"]),
        seed=BOOTSTRAP_SEEDS["h2_recovery_s"],
    )
    evals_r = bootstrap_mean_ci(
        paired_evals_when_both_recovered(physical["D"], physical["R"]),
        seed=BOOTSTRAP_SEEDS["h2_evals_r"],
    )
    evals_s = bootstrap_mean_ci(
        paired_evals_when_both_recovered(physical["D"], physical["S"]),
        seed=BOOTSTRAP_SEEDS["h2_evals_s"],
    )
    h2 = {
        "contrast": "D - R and D - S on tasks 1-4",
        "recovery_r": recovery_r,
        "recovery_s": recovery_s,
        "evals_r": evals_r,
        "evals_s": evals_s,
        "outcome": outcome_h2(recovery_r, recovery_s, evals_r, evals_s),
    }
    negative = {name: _by_task(scored[name], "negative_tanh") for name in ("D", "U")}
    h3 = {
        "contrast": "negative control A, arms D and U",
        "recovery_d": recovery_rate(negative["D"]),
        "recovery_u": recovery_rate(negative["U"]),
        "retention_d": retention_rate(negative["D"]),
        "retention_u": retention_rate(negative["U"]),
        "n_d": len(negative["D"]),
        "n_u": len(negative["U"]),
        "outcome": outcome_h3(
            recovery_rate(negative["D"]),
            recovery_rate(negative["U"]),
            retention_rate(negative["D"]),
            retention_rate(negative["U"]),
        ),
    }
    under = _by_task(scored["D"], "underdetermined")
    n_pass = sum(
        1
        for record in under
        if record.tie_count >= 2
        and record.tie_nrmse_gap is not None
        and record.tie_nrmse_gap > NRMSE_GAP
    )
    h4 = {
        "contrast": "negative control B, arm D",
        "n_seeds": len(under),
        "n_pass": n_pass,
        "min_tie_count": min((record.tie_count for record in under), default=None),
        "min_nrmse_gap": min(
            (record.tie_nrmse_gap for record in under if record.tie_nrmse_gap is not None),
            default=None,
        ),
        "train_mse_tolerance": TIE_MSE,
        "nrmse_gap_minimum": NRMSE_GAP,
        "outcome": outcome_h4(len(under), n_pass),
    }
    return {"h1": h1, "h2": h2, "h3": h3, "h4": h4}


def _null_hypotheses() -> dict[str, dict[str, object]]:
    empty = _null_interval()
    return {
        "h1": {
            "contrast": "D - U on tasks 1-4",
            "recovery": empty,
            "nrmse": empty,
            "resonance_recovery_d": None,
            "resonance_recovery_u": None,
            "rc_recovery_d": None,
            "rc_recovery_u": None,
            "outcome": None,
        },
        "h2": {
            "contrast": "D - R and D - S on tasks 1-4",
            "recovery_r": empty,
            "recovery_s": empty,
            "evals_r": empty,
            "evals_s": empty,
            "outcome": None,
        },
        "h3": {
            "contrast": "negative control A, arms D and U",
            "recovery_d": None,
            "recovery_u": None,
            "retention_d": None,
            "retention_u": None,
            "n_d": 0,
            "n_u": 0,
            "outcome": None,
        },
        "h4": {
            "contrast": "negative control B, arm D",
            "n_seeds": 0,
            "n_pass": None,
            "min_tie_count": None,
            "min_nrmse_gap": None,
            "train_mse_tolerance": TIE_MSE,
            "nrmse_gap_minimum": NRMSE_GAP,
            "outcome": None,
        },
    }


def _evaluate_held_out(fingerprint: Any) -> dict[str, list[TrialRecord]]:
    scored: dict[str, list[TrialRecord]] = {
        name: [] for name in (*_SEARCH_ARMS, "oracle", "shuffled")
    }
    for seed in HELD_OUT_SEEDS:
        for spec in TASKS:
            visible, hidden = make_trial(spec, seed)
            for name in _SEARCH_ARMS:
                record = score_arm(run_arm(name, visible), visible, hidden)
                scored[name].append(record)
                fingerprint.update(record.prediction_hash.encode("ascii"))
            if spec.role != "physical":
                continue
            oracle = score_arm(run_arm("oracle", visible, hidden.canonical), visible, hidden)
            shuffled_view = _with_targets(
                visible,
                permute_targets(visible.y_train, seed, spec.task_index),
            )
            shuffled = score_arm(run_arm("shuffled", shuffled_view), shuffled_view, hidden)
            scored["oracle"].append(oracle)
            scored["shuffled"].append(shuffled)
            fingerprint.update(oracle.prediction_hash.encode("ascii"))
            fingerprint.update(shuffled.prediction_hash.encode("ascii"))
    return scored


def _sanity(
    problems: list[str],
    scored: Mapping[str, Sequence[TrialRecord]],
) -> dict[str, object]:
    oracle_rate = recovery_rate(scored["oracle"])
    shuffled_rate = recovery_rate(scored["shuffled"])
    oracle_pass = isinstance(oracle_rate, float) and oracle_rate >= ORACLE_MIN
    shuffled_pass = isinstance(shuffled_rate, float) and shuffled_rate <= SHUFFLED_MAX
    shuffled_skeleton_hits = 0
    for record in scored["shuffled"]:
        spec = TASKS[record.task_index]
        if record.canonical == reference_skeleton(spec):
            shuffled_skeleton_hits += 1
    shuffled_skeleton_rate = (
        shuffled_skeleton_hits / len(scored["shuffled"]) if scored["shuffled"] else None
    )
    control_rows = len(HELD_OUT_SEEDS) * len(PHYSICAL_TASKS)
    search_rows = len(HELD_OUT_SEEDS) * len(TASKS)
    size_pass = (
        len(scored["oracle"]) == control_rows
        and len(scored["shuffled"]) == control_rows
        and len(scored["D"]) == search_rows
    )
    identities = identity_report()
    identity_pass = identities["all_exact"] is True
    instrument_pass = not problems
    valid = oracle_pass and shuffled_pass and size_pass and identity_pass and instrument_pass
    return {
        "identities": identities,
        "identity_check": "PASS" if identity_pass else "FAIL",
        "instrument_problems": list(problems),
        "instrument_check": "PASS" if instrument_pass else "FAIL",
        "oracle_recovery": oracle_rate,
        "oracle_minimum": ORACLE_MIN,
        "oracle_check": "PASS" if oracle_pass else "FAIL",
        "shuffled_target_recovery": shuffled_rate,
        "shuffled_target_maximum": SHUFFLED_MAX,
        "shuffled_target_check": "PASS" if shuffled_pass else "FAIL",
        "shuffled_skeleton_rate": shuffled_skeleton_rate,
        "size_check": "PASS" if size_pass else "FAIL",
        "valid": valid,
        "check": "PASS" if valid else "FAIL",
    }


def build_report() -> dict[str, Any]:
    """Score the locked study. Wall-clock is measured by the caller, not stored."""

    # The design block records grammar sizes. It does not read held-out targets.
    design = _design_block()
    problems = instrument_problems()
    fingerprint = hashlib.sha256()
    scored = _evaluate_held_out(fingerprint)
    sanity = _sanity(problems, scored)
    hypotheses = _hypotheses(scored) if sanity["valid"] else _null_hypotheses()
    arms = []
    for name in (*_SEARCH_ARMS, "oracle", "shuffled"):
        payload = arm_summary(scored[name])
        payload["arm"] = name
        arms.append(payload)
    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "record_type": "RR",
        "status": "HYPOTHESIS_UNDER_TEST",
        "benchmark": "chapter_37_35_dimensional_symbolic",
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
        "design": design,
        "sanity": sanity,
        "hypotheses_reported": bool(sanity["valid"]),
        "h1": hypotheses["h1"],
        "h2": hypotheses["h2"],
        "h3": hypotheses["h3"],
        "h4": hypotheses["h4"],
        "arms": arms,
        "costs_are_not_energy": True,
        "energy_conversion": "NOT_PERFORMED",
        "wall_clock": {
            "included_in_this_json": False,
            "unit": "seconds",
            "separate_from_recovery": True,
        },
        "speculation_boundary": (
            "Bounded symbolic regression over a designer-chosen grammar is not "
            "unrestricted mathematical invention or a proof of physical law. "
            "Dimensional admissibility is necessary for these targets and is "
            "not sufficient."
        ),
        "prediction_fingerprint_sha256": fingerprint.hexdigest(),
        "code_sha256": code_digests(),
        "label_missing": LABEL_NO_ESTIMATE,
    }


def _design_block() -> dict[str, object]:
    from research.dimensional_symbolic.grammar import expressions_for

    tasks = []
    for spec in TASKS:
        cap = cap_for(spec.task_index)
        index = reference_index(spec)
        n_generated = len(expressions_for(spec.variables))
        prune = (n_generated - cap) / n_generated if n_generated else None
        tasks.append(
            {
                "task_id": spec.task_id,
                "role": spec.role,
                "variables": list(spec.variables),
                "target": [str(component) for component in spec.target],
                "cap": cap,
                "n_generated": n_generated,
                "n_admissible": cap,
                "prune_fraction": prune,
                "reference_in_grammar": index is not None,
                "reference_index": index,
                "noise_scale": spec.noise_scale,
            }
        )
    return {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "noise_scale_physical": TASKS[0].noise_scale,
        "coefficient_relative_tolerance": COEF_REL_TOL,
        "tie_mse": TIE_MSE,
        "nrmse_gap": NRMSE_GAP,
        "bootstrap_resamples": N_BOOTSTRAP,
        "tuning_seeds": list(TUNING_SEEDS),
        "held_out_seeds": list(HELD_OUT_SEEDS),
        "tasks": tasks,
    }


def render_report(report: dict[str, Any]) -> str:
    """Deterministic JSON with a trailing newline and sorted keys."""

    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_summary(report: dict[str, Any], wall_clock_seconds: float) -> str:
    """Plain summary. Latency is its own line and is not an energy figure."""

    sanity = report["sanity"]
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_37_35_dimensional_symbolic",
        f"sanity_check: {sanity['check']}",
        f"identity_check: {sanity['identity_check']}",
        f"instrument_check: {sanity['instrument_check']}",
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
    for key in ("h1", "h2", "h3", "h4"):
        block = report[key]
        if isinstance(block, dict) and block.get("outcome"):
            lines.append(f"{key}_outcome: {block['outcome']}")
        else:
            lines.append(f"{key}_outcome: not_reported")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dimensional symbolic study")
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
