"""Run the frozen independent-generalization study.

The reference and the held-out rows stay sealed until each prediction
digest exists. Development families choose ``tau_abstain`` and seed the
library. Locked families are scored only after that lock. Nothing in this
module imports runtime lattice code, opens a socket, or converts latency
into energy.

Run from the repository root:

    python -m research.independent_generalization.run_experiment
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research.dimensional_symbolic.grammar import canonicals_for, codes_for, task_admissible
from research.dimensional_symbolic.si_dimensions import identities_exact, identity_report
from research.independent_generalization.analysis import (
    LABEL_FAIL,
    TrialRecord,
    abstention_rate,
    contrast_block,
    coverage,
    error_distribution,
    false_prediction_rate,
    latency_summary,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    selective_accuracy,
    selective_from_nrmse,
    wasted_summary,
)
from research.independent_generalization.arms import (
    ARM_NAMES,
    admissible_indices,
    nrmse,
    predict_on_rows,
    rebind_library,
    run_arm,
    verified_development_library,
)
from research.independent_generalization.tasks import (
    B_EQUAL,
    BOOTSTRAP_SEEDS,
    DEV_SEEDS,
    DEV_TASKS,
    H2_ABSTAIN_MIN,
    HELD_OUT_SEEDS,
    LOCKED_REPRESENTABLE,
    LOCKED_TASKS,
    LOCKED_UNREPRESENTABLE,
    MIN_HELD_OUT_SEEDS,
    NON_MONOMIAL_IDS,
    SHUFFLED_FALSE_MAX,
    TAU_GRID,
    TaskSpec,
    bounds_are_disjoint,
    locked_spec_payload,
    make_trial,
    reference_in_grammar,
    reference_skeleton,
)
from research.recursive_invention.library import MACRO_IDS

HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "tasks.py",
    "arms.py",
    "analysis.py",
    "run_experiment.py",
)
_DIRECTORY = Path(__file__).resolve().parent
STUDY_ID = "P-IG-047"
FROZEN_ON = "2026-12-21"

H1_TEXT = (
    "H1 (extrapolation advantage on unfamiliar representable families): under "
    "B_EQUAL and identical tau_abstain, dim_symbolic_abstain achieves strictly "
    "higher selective accuracy (held-out NRMSE <= 1e-2 on disjoint test bounds) "
    "than knn_local_abstain on the 12 locked representable families "
    "(cluster-adjusted paired bootstrap 95% CI > 0 across independent families), "
    "and matches or beats log_linear_ridge_abstain on non-monomial "
    "(additive/rational) out-of-family laws."
)
H2_TEXT = (
    "H2 (honest abstention): on the 6 unrepresentable families, "
    "dim_symbolic_abstain and log_linear_ridge_abstain achieve abstention rate "
    ">= 0.90 (false-prediction rate <= 0.10), and a strictly lower "
    "false-prediction rate than always_predict_no_abstain."
)
H3_TEXT = (
    "H3 (two-sided library transfer audit): compare recursive_lib_abstain "
    "against dim_symbolic_abstain on the 12 non-RLC locked families. If "
    "RLC-seeded primitives fail to improve selective accuracy or increase "
    "wasted_evals, report NOT_SUPPORTED for cross-family library transfer."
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


def prediction_digest(
    arm: str,
    seed: int,
    task_id: str,
    skeleton: str,
    coefficient: float | None,
) -> str:
    rendered = "none" if coefficient is None else f"{coefficient:.12g}"
    payload = f"{arm}|{seed}|{task_id}|{skeleton}|{rendered}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _score_trial(
    spec: TaskSpec,
    seed: int,
    arm: str,
    tau: float,
    library: Sequence[Any],
    *,
    shuffle: bool = False,
) -> TrialRecord:
    visible, hidden = make_trial(spec, seed, shuffle_targets=shuffle)
    # Warm this task's grammar and admissibility mask before timing so cache
    # construction is not charged to whichever arm happens to run first.
    codes_for(visible.variables)
    canonicals_for(visible.variables)
    dims = tuple(dim for _, dim in visible.environment)
    admissible_indices(visible.variables, dims, visible.target)
    started = time.perf_counter()
    prediction = run_arm(arm, visible, tau, library)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    digest = prediction_digest(
        arm,
        seed,
        spec.task_id,
        prediction.canonical,
        prediction.coefficient,
    )
    hidden.unlock(digest)
    held = None
    if not prediction.abstained:
        preds = predict_on_rows(visible, prediction, hidden.test_rows, library)
        if preds is not None:
            held = nrmse(preds, hidden.y_test)
    selective = selective_from_nrmse(prediction.abstained, held)
    unsuccessful = not selective
    return TrialRecord(
        arm=arm,
        seed=seed,
        task_index=spec.task_index,
        task_id=spec.task_id,
        role=spec.role,
        monomial=spec.monomial,
        abstained=prediction.abstained,
        selective=selective,
        held_out_nrmse=held,
        evaluations=prediction.evaluations,
        wall_clock_ms=elapsed_ms,
        prediction_hash=digest,
        unsuccessful=unsuccessful,
    )


def _dev_val_nrmse(spec: TaskSpec, seed: int, tau: float, *, shuffle: bool) -> float | None:
    visible, hidden = make_trial(spec, seed, shuffle_targets=shuffle)
    prediction = run_arm(
        "shuffled_target_control" if shuffle else "dim_symbolic_abstain",
        visible,
        tau,
        verified_development_library(),
    )
    digest = prediction_digest(
        prediction.arm,
        seed,
        spec.task_id,
        prediction.canonical,
        prediction.coefficient,
    )
    hidden.unlock(digest)
    return prediction.val_nrmse


def choose_tau() -> dict[str, object]:
    """Choose tau on the development set only. Locked families are not read."""

    library = verified_development_library()
    del library
    chosen = TAU_GRID[-1]
    rows: list[dict[str, object]] = []
    selected = False
    for tau in TAU_GRID:
        cover = 0
        false = 0
        total = 0
        for seed in DEV_SEEDS:
            for spec in DEV_TASKS:
                total += 1
                val = _dev_val_nrmse(spec, seed, tau, shuffle=False)
                if val is not None and val <= tau:
                    cover += 1
                shuffled = _dev_val_nrmse(spec, seed, tau, shuffle=True)
                if shuffled is not None and shuffled <= tau:
                    false += 1
        coverage_rate = cover / total
        false_rate = false / total
        rows.append(
            {
                "tau": tau,
                "development_coverage": coverage_rate,
                "development_shuffled_false_prediction": false_rate,
            }
        )
        if (not selected) and coverage_rate >= 0.90 and false_rate <= SHUFFLED_FALSE_MAX:
            chosen = tau
            selected = True
    return {"tau_abstain": chosen, "grid": rows, "rule_satisfied": selected}


def instrument_problems() -> list[str]:
    problems: list[str] = []
    if not identities_exact():
        problems.append("7-SI identities failed")
    for spec in DEV_TASKS + LOCKED_TASKS:
        if not bounds_are_disjoint(spec):
            problems.append(f"{spec.task_id} bounds are not disjoint")
        if spec.noise_scale != 1e-4:
            problems.append(f"{spec.task_id} noise scale is not 1e-4")
    for spec in DEV_TASKS + LOCKED_REPRESENTABLE:
        if spec.reference is None or not reference_in_grammar(spec):
            problems.append(f"{spec.task_id} reference missing from grammar")
        elif not task_admissible(spec.reference, spec.env(), spec.target):
            problems.append(f"{spec.task_id} reference is not task-admissible")
    for spec in LOCKED_UNREPRESENTABLE:
        if spec.reference is not None:
            problems.append(f"{spec.task_id} unrepresentable task has a grammar reference")
        if reference_skeleton(spec) != "<unrepresentable>":
            problems.append(f"{spec.task_id} unrepresentable skeleton token mismatch")
    if set(DEV_SEEDS) & set(HELD_OUT_SEEDS):
        problems.append("development and held-out seeds overlap")
    if len(HELD_OUT_SEEDS) < MIN_HELD_OUT_SEEDS:
        problems.append("fewer than 30 held-out seeds")
    if len(LOCKED_REPRESENTABLE) != 12 or len(LOCKED_UNREPRESENTABLE) != 6:
        problems.append("locked family counts are wrong")
    return problems


def _filter(
    records: Sequence[TrialRecord],
    *,
    arm: str | None = None,
    role: str | None = None,
    task_ids: Sequence[str] | None = None,
) -> list[TrialRecord]:
    chosen = list(records)
    if arm is not None:
        chosen = [record for record in chosen if record.arm == arm]
    if role is not None:
        chosen = [record for record in chosen if record.role == role]
    if task_ids is not None:
        allowed = set(task_ids)
        chosen = [record for record in chosen if record.task_id in allowed]
    return chosen


def _arm_block(records: Sequence[TrialRecord]) -> dict[str, object]:
    representable = [record for record in records if record.role == "representable"]
    unrepresentable = [record for record in records if record.role == "unrepresentable"]
    return {
        "n": len(records),
        "selective_accuracy": selective_accuracy(records),
        "coverage_representable": coverage(representable),
        "coverage_unrepresentable": coverage(unrepresentable),
        "abstention_representable": abstention_rate(representable),
        "abstention_unrepresentable": abstention_rate(unrepresentable),
        "error_distribution_non_abstained": error_distribution(records),
        "latency": latency_summary(records),
        "wasted": wasted_summary(records, B_EQUAL),
        "max_evaluations": max((record.evaluations for record in records), default=0),
    }


def render_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def render_summary(report: dict[str, Any]) -> str:
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_47_independent_generalization",
        "manuscript_note: Batch 08 remains an open research stage",
        f"protocol_integrity: {report['protocol_integrity']}",
        f"tau_abstain: {report['tau_abstain']}",
        f"B_EQUAL: {report['B_EQUAL']}",
        "energy_conversion: not_performed",
        "latency_unit: wall_clock_ms",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "canonical_score_unchanged: C = O · A^(1/φ) · B^(1/φ²)",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "energy_savings: NOT_CLAIMED",
        "unrestricted_mathematical_invention: NOT_CLAIMED",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
        f"h1_text: {H1_TEXT}",
        f"h2_text: {H2_TEXT}",
        f"h3_text: {H3_TEXT}",
        f"h1_outcome: {report['h1']['outcome']}",
        f"h2_outcome: {report['h2']['outcome']}",
        f"h3_outcome: {report['h3']['outcome']}",
    ]
    h1 = report["h1"]
    h2 = report["h2"]
    h3 = report["h3"]
    lines.extend(
        [
            f"h1_selective_dim: {h1['selective_dim']}",
            f"h1_selective_knn: {h1['selective_knn']}",
            f"h1_selective_ridge_nonmonomial: {h1['selective_ridge_nonmonomial']}",
            f"h1_selective_dim_nonmonomial: {h1['selective_dim_nonmonomial']}",
            f"h1_cluster_ci_low: {h1['knn_contrast']['cluster_adjusted']['ci_low']}",
            f"h1_cluster_ci_high: {h1['knn_contrast']['cluster_adjusted']['ci_high']}",
            f"h1_naive_ci_low: {h1['knn_contrast']['naive_trial_level']['ci_low']}",
            f"h1_naive_ci_high: {h1['knn_contrast']['naive_trial_level']['ci_high']}",
            f"h1_wilcoxon_p: {h1['knn_contrast']['wilcoxon_family']['p_two_sided']}",
            f"h1_ridge_cluster_ci_low: {h1['ridge_contrast']['cluster_adjusted']['ci_low']}",
            f"h1_ridge_cluster_ci_high: {h1['ridge_contrast']['cluster_adjusted']['ci_high']}",
            f"h1_ridge_naive_ci_low: {h1['ridge_contrast']['naive_trial_level']['ci_low']}",
            f"h1_ridge_naive_ci_high: {h1['ridge_contrast']['naive_trial_level']['ci_high']}",
            f"h2_abstention_dim: {h2['abstention_dim']}",
            f"h2_abstention_ridge: {h2['abstention_ridge']}",
            f"h2_false_dim: {h2['false_dim']}",
            f"h2_false_ridge: {h2['false_ridge']}",
            f"h2_false_always: {h2['false_always']}",
            f"h3_selective_recursive: {h3['selective_recursive']}",
            f"h3_selective_dim: {h3['selective_dim']}",
            f"h3_wasted_evals_recursive: {h3['wasted_evals_recursive']}",
            f"h3_wasted_evals_dim: {h3['wasted_evals_dim']}",
            f"h3_cluster_ci_low: {h3['acc_contrast']['cluster_adjusted']['ci_low']}",
            f"h3_cluster_ci_high: {h3['acc_contrast']['cluster_adjusted']['ci_high']}",
            f"h3_naive_ci_low: {h3['acc_contrast']['naive_trial_level']['ci_low']}",
            f"h3_naive_ci_high: {h3['acc_contrast']['naive_trial_level']['ci_high']}",
            f"h3_waste_cluster_ci_low: {h3['waste_contrast']['cluster_adjusted']['ci_low']}",
            f"h3_waste_cluster_ci_high: {h3['waste_contrast']['cluster_adjusted']['ci_high']}",
            f"h3_waste_naive_ci_low: {h3['waste_contrast']['naive_trial_level']['ci_low']}",
            f"h3_waste_naive_ci_high: {h3['waste_contrast']['naive_trial_level']['ci_high']}",
            "h3_locked_representable_families_with_offered_primitive: "
            f"{h3['families_with_offered_primitive']}",
            f"shuffled_false_prediction: {report['shuffled_false_prediction']}",
            "latency_note: grammar and admissibility caches are warmed before each timed arm call",
        ]
    )
    for arm, block in report["arms"].items():
        lines.append(f"arm_{arm}_selective_accuracy: {block['selective_accuracy']}")
        lines.append(f"arm_{arm}_coverage_representable: {block['coverage_representable']}")
        lines.append(f"arm_{arm}_coverage_unrepresentable: {block['coverage_unrepresentable']}")
        err = block["error_distribution_non_abstained"]
        lines.append(f"arm_{arm}_error_median: {err['median']}")
        lines.append(f"arm_{arm}_error_iqr: {err['iqr']}")
        lines.append(f"arm_{arm}_error_p90: {err['p90']}")
        lines.append(f"arm_{arm}_error_max: {err['max']}")
        lat = block["latency"]
        lines.append(f"arm_{arm}_latency_median_wall_clock_ms: {lat['median_wall_clock_ms']}")
        lines.append(f"arm_{arm}_latency_p90_wall_clock_ms: {lat['p90_wall_clock_ms']}")
        wasted = block["wasted"]
        lines.append(f"arm_{arm}_wasted_evals: {wasted['wasted_evals']}")
        lines.append(f"arm_{arm}_wasted_wall_ms: {wasted['wasted_wall_ms']}")
        lines.append(
            f"arm_{arm}_unsuccessful_budget_fraction: {wasted['unsuccessful_budget_fraction']}"
        )
    if report["h1"]["outcome"] != "PASS":
        lines.append(f"failed_hypothesis_verbatim: {H1_TEXT}")
        lines.append(f"failed_hypothesis_grade: H1 {report['h1']['outcome']}")
    if report["h2"]["outcome"] != "PASS":
        lines.append(f"failed_hypothesis_verbatim: {H2_TEXT}")
        lines.append(f"failed_hypothesis_grade: H2 {report['h2']['outcome']}")
    if report["h3"]["outcome"] != "PASS":
        lines.append(f"failed_hypothesis_verbatim: {H3_TEXT}")
        lines.append(f"failed_hypothesis_grade: H3 {report['h3']['outcome']}")
    lines.append(
        "This file is a measurement of a synthetic grammar-search task. It does "
        "not establish general intelligence or consciousness."
    )
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    problems = instrument_problems()
    tau_block = choose_tau()
    tau_raw = tau_block["tau_abstain"]
    if not isinstance(tau_raw, float):
        raise TypeError("tau_abstain must be a float")
    tau = tau_raw
    library = verified_development_library()
    offered_families = 0
    for spec in LOCKED_REPRESENTABLE:
        visible, _hidden = make_trial(spec, HELD_OUT_SEEDS[0])
        if rebind_library(visible, library):
            offered_families += 1
    records: list[TrialRecord] = []
    hash_ok = True
    budget_ok = True
    for seed in HELD_OUT_SEEDS:
        for spec in LOCKED_TASKS:
            for arm in ARM_NAMES:
                shuffle = arm == "shuffled_target_control"
                record = _score_trial(spec, seed, arm, tau, library, shuffle=shuffle)
                if record.evaluations > B_EQUAL:
                    budget_ok = False
                if len(record.prediction_hash) != 64:
                    hash_ok = False
                records.append(record)
    arms = {arm: _arm_block(_filter(records, arm=arm)) for arm in ARM_NAMES}
    dim_rep = _filter(records, arm="dim_symbolic_abstain", role="representable")
    knn_rep = _filter(records, arm="knn_local_abstain", role="representable")
    ridge_rep = _filter(records, arm="log_linear_ridge_abstain", role="representable")
    rec_rep = _filter(records, arm="recursive_lib_abstain", role="representable")
    dim_un = _filter(records, arm="dim_symbolic_abstain", role="unrepresentable")
    ridge_un = _filter(records, arm="log_linear_ridge_abstain", role="unrepresentable")
    always_un = _filter(records, arm="always_predict_no_abstain", role="unrepresentable")
    shuffled = _filter(records, arm="shuffled_target_control")
    knn_contrast = contrast_block(
        dim_rep,
        knn_rep,
        value="selective",
        cluster_seed=BOOTSTRAP_SEEDS["h1_knn_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_knn_naive"],
    )
    ridge_contrast = contrast_block(
        _filter(dim_rep, task_ids=NON_MONOMIAL_IDS),
        _filter(ridge_rep, task_ids=NON_MONOMIAL_IDS),
        value="selective",
        cluster_seed=BOOTSTRAP_SEEDS["h1_ridge_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h1_ridge_naive"],
    )
    acc_contrast = contrast_block(
        rec_rep,
        dim_rep,
        value="selective",
        cluster_seed=BOOTSTRAP_SEEDS["h3_acc_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h3_acc_naive"],
    )
    waste_contrast = contrast_block(
        rec_rep,
        dim_rep,
        value="wasted_evals",
        cluster_seed=BOOTSTRAP_SEEDS["h3_waste_cluster"],
        naive_seed=BOOTSTRAP_SEEDS["h3_waste_naive"],
    )
    dim_nonmono = selective_accuracy(_filter(dim_rep, task_ids=NON_MONOMIAL_IDS))
    ridge_nonmono = selective_accuracy(_filter(ridge_rep, task_ids=NON_MONOMIAL_IDS))
    shuffled_false = false_prediction_rate(shuffled)
    sealed_ok = hash_ok
    protocol = "PASS"
    if problems or (not budget_ok) or (not sealed_ok):
        protocol = "FAIL"
    if shuffled_false is None or shuffled_false > SHUFFLED_FALSE_MAX:
        protocol = "FAIL"
    h1_outcome = outcome_h1(knn_contrast["cluster_adjusted"], dim_nonmono, ridge_nonmono)  # type: ignore[arg-type]
    h2_outcome = outcome_h2(
        abstention_rate(dim_un),
        abstention_rate(ridge_un),
        false_prediction_rate(dim_un),
        false_prediction_rate(ridge_un),
        false_prediction_rate(always_un),
    )
    h3_outcome = outcome_h3(
        acc_contrast["cluster_adjusted"],  # type: ignore[arg-type]
        waste_contrast["cluster_adjusted"],  # type: ignore[arg-type]
    )
    if protocol != "PASS":
        h1_outcome = LABEL_FAIL
        h2_outcome = LABEL_FAIL
        h3_outcome = LABEL_FAIL
    expected_n = len(HELD_OUT_SEEDS) * len(LOCKED_TASKS)
    for arm in ARM_NAMES:
        if arms[arm]["n"] != expected_n:
            protocol = "FAIL"
    return {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "status": "HYPOTHESIS_UNDER_TEST",
        "protocol_integrity": protocol,
        "tau_abstain": tau,
        "tau_selection": tau_block,
        "B_EQUAL": B_EQUAL,
        "n_held_out_seeds": len(HELD_OUT_SEEDS),
        "n_locked_families": len(LOCKED_TASKS),
        "dependence_accounting": {
            "held_out_seeds": len(HELD_OUT_SEEDS),
            "locked_families": len(LOCKED_TASKS),
            "trials_per_arm": expected_n,
            "primary_inference": "independent_family",
            "bootstrap_resamples": 10_000,
        },
        "locked_spec": locked_spec_payload(),
        "identity_report": identity_report(),
        "instrument_problems": problems,
        "budget_respected": budget_ok,
        "sealed_reference": sealed_ok,
        "shuffled_false_prediction": shuffled_false,
        "library_ids": list(MACRO_IDS),
        "arms": arms,
        "h1": {
            "text": H1_TEXT,
            "outcome": h1_outcome,
            "selective_dim": selective_accuracy(dim_rep),
            "selective_knn": selective_accuracy(knn_rep),
            "selective_ridge": selective_accuracy(ridge_rep),
            "selective_dim_nonmonomial": dim_nonmono,
            "selective_ridge_nonmonomial": ridge_nonmono,
            "knn_contrast": knn_contrast,
            "ridge_contrast": ridge_contrast,
        },
        "h2": {
            "text": H2_TEXT,
            "outcome": h2_outcome,
            "threshold_abstention": H2_ABSTAIN_MIN,
            "abstention_dim": abstention_rate(dim_un),
            "abstention_ridge": abstention_rate(ridge_un),
            "false_dim": false_prediction_rate(dim_un),
            "false_ridge": false_prediction_rate(ridge_un),
            "false_always": false_prediction_rate(always_un),
        },
        "h3": {
            "text": H3_TEXT,
            "outcome": h3_outcome,
            "selective_recursive": selective_accuracy(rec_rep),
            "selective_dim": selective_accuracy(dim_rep),
            "wasted_evals_recursive": wasted_summary(rec_rep, B_EQUAL)["wasted_evals"],
            "wasted_evals_dim": wasted_summary(dim_rep, B_EQUAL)["wasted_evals"],
            "families_with_offered_primitive": offered_families,
            "acc_contrast": acc_contrast,
            "waste_contrast": waste_contrast,
        },
        "epistemic_status": {
            "lattice_law": "HYPOTHESIS_UNDER_TEST",
            "scalar_phi_formula": "RETRACTED",
            "general_intelligence": "NOT_ESTABLISHED",
            "consciousness": "NOT_ESTABLISHED",
            "energy_savings": "NOT_CLAIMED",
            "unrestricted_mathematical_invention": "NOT_CLAIMED",
        },
        "energy_conversion": "NOT_PERFORMED",
        "canonical_modified": False,
        "network_calls": False,
        "runtime_import": False,
        "measured_joules": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the independent generalization study")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    verify_sha256sums()
    report = build_report()
    rendered = render_report(report)
    summary = render_summary(report)
    out = args.out or (_DIRECTORY / "results.json")
    summary_path = args.summary or (_DIRECTORY / "SUMMARY.txt")
    out.write_text(rendered, encoding="utf-8")
    summary_path.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
