"""Run the frozen Chapter 33 cost-aware routing experiment.

The HiddenReference seal stays shut until each prediction digest exists.
Nothing in this module imports runtime lattice code, opens a socket, or
converts operation counts or latency into joules.

Run from the repository root:

    python -m research.cost_aware_routing.run_experiment \\
        --out research/cost_aware_routing/results.json \\
        --summary research/cost_aware_routing/SUMMARY.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import tracemalloc
from pathlib import Path
from typing import Any

from research.cost_aware_routing.analysis import (
    LABEL_FAIL,
    LABEL_PASS,
    TrialRecord,
    ambiguous_abstention_rate,
    candidate_evals_total,
    determinate_accuracy,
    enforce_measured_joules,
    fft_passes_total,
    iqr,
    median,
    outcome_h1,
    outcome_h2,
    outcome_h3,
    reduction_ratio,
    wilcoxon_signed_rank,
    with_null_joules,
    within_tolerance,
)
from research.cost_aware_routing.arms import (
    ARM_ADAPTIVE_REPLAY,
    ARM_COST_AWARE,
    ARM_FIXED_INMEM,
    ARM_FIXED_PERSISTED,
    ARM_NAIVE,
    ARM_NAMES,
    PERSISTENCE_MODE,
    run_arm,
)
from research.cost_aware_routing.persistence import open_store
from research.escalation_ablation.signals import (
    GRID_HZ,
    KIND_CLEAR,
    N_PER_SEED,
    N_SAMPLES,
    TOLERANCE_HZ,
    SealedSignal,
    generate_batch,
    generate_signal,
    kind_for,
    prediction_digest,
)

STUDY_ID = "P-CAR-033"
FROZEN_ON = "2026-12-20"
HASHED_FILES = (
    "PREREGISTRATION.md",
    "__init__.py",
    "persistence.py",
    "arms.py",
    "analysis.py",
    "run_experiment.py",
)
_DIRECTORY = Path(__file__).resolve().parent
_REPO = _DIRECTORY.parents[1]

TUNING_SEEDS: tuple[int, ...] = tuple(range(33_032_001, 33_032_011))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(33_033_001, 33_033_011))
ALL_HARD_SEEDS: tuple[int, ...] = tuple(range(33_033_101, 33_033_106))
WARMUP_SEED = 33_033_901
ORDER_SEED = 33_033_902
PRIMARY_SIGNALS_PER_ARM = N_PER_SEED * len(HELD_OUT_SEEDS)
ALL_HARD_SIGNALS_PER_ARM = N_PER_SEED * len(ALL_HARD_SEEDS)
WORKLOAD_PRIMARY = "primary_mixture"
WORKLOAD_ALL_HARD = "all_hard"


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


def generate_all_hard_batch(seed: int, count: int) -> list[tuple[int, SealedSignal]]:
    """Keep generator signals whose frozen kind is not clear, until ``count``."""

    kept: list[tuple[int, SealedSignal]] = []
    index = 0
    while len(kept) < count:
        if kind_for(index) != KIND_CLEAR:
            kept.append((index, generate_signal(seed, index)))
        index += 1
        if index > count * 20:
            raise RuntimeError("all-hard generator failed to collect enough signals")
    return kept


def _score_prediction(
    arm: str,
    workload: str,
    seed: int,
    index: int,
    signal: SealedSignal,
    abstained: bool,
    frequency_hz: float | None,
    tentative_hz: float | None,
    candidate_evals: int,
    fft_passes: int,
    escalated: bool,
    cheap_path: bool,
) -> TrialRecord:
    if not isinstance(signal.samples, tuple):
        raise TypeError("the arm must receive an immutable sample tuple")
    if abstained and frequency_hz is not None:
        raise RuntimeError("an abstention carried a forced frequency")
    if not abstained and frequency_hz is None:
        raise RuntimeError("a commit did not name a frequency")
    seal = signal.seal()
    if seal.revealed:
        raise RuntimeError("reference was visible before the prediction hash")
    digest = prediction_digest(arm, seed, index, abstained, frequency_hz)
    revealed = seal.reveal(digest)
    if not seal.revealed:
        raise RuntimeError("reference was scored without opening the seal")
    if revealed.determinate == revealed.ambiguous:
        raise RuntimeError("signal class is neither determinate nor ambiguous")
    correct: bool | None
    if revealed.ambiguous:
        correct = None
    elif revealed.reference_hz is None:
        raise RuntimeError("determinate signal is missing its reference")
    elif abstained or frequency_hz is None:
        correct = False
    else:
        correct = within_tolerance(frequency_hz, revealed.reference_hz)
    return TrialRecord(
        arm=arm,
        workload=workload,
        seed=seed,
        signal_index=index,
        kind=revealed.kind,
        determinate=revealed.determinate,
        ambiguous=revealed.ambiguous,
        reference_hz=revealed.reference_hz,
        prediction_hash=digest,
        abstained=abstained,
        frequency_hz=frequency_hz,
        tentative_hz=tentative_hz,
        correct=correct,
        candidate_evals=candidate_evals,
        fft_passes=fft_passes,
        escalated=escalated,
        cheap_path=cheap_path,
        measured_joules=None,
    )


def _ns_to_ms(value: int) -> float:
    return value / 1_000_000.0


def run_arm_on_batch(
    arm: str,
    workload: str,
    seed: int,
    indexed_signals: list[tuple[int, SealedSignal]],
    *,
    record_predictions: bool,
) -> dict[str, Any]:
    """Time one arm on one seed. Persistence mode is fixed by the arm name."""

    records: list[TrialRecord] = []
    compute_ns = 0
    routing_ns = 0
    persistence_ns = 0
    store: Any = None
    tracemalloc.start()
    started = time.perf_counter_ns()
    try:
        persist_started = time.perf_counter_ns()
        store = open_store(PERSISTENCE_MODE[arm])
        persistence_ns += time.perf_counter_ns() - persist_started
        for index, signal in indexed_signals:
            persist_started = time.perf_counter_ns()
            store.replay_before_step()
            persistence_ns += time.perf_counter_ns() - persist_started
            routing_started = time.perf_counter_ns()
            prediction = run_arm(arm, signal.samples, routing_started)
            routing_ns += prediction.routing_ns
            compute_ns += prediction.compute_ns
            persist_started = time.perf_counter_ns()
            store.append_step(
                {
                    "arm": arm,
                    "seed": seed,
                    "index": index,
                    "abstained": prediction.abstained,
                    "frequency_hz": prediction.frequency_hz,
                    "candidate_evals": prediction.candidate_evals,
                }
            )
            persistence_ns += time.perf_counter_ns() - persist_started
            if record_predictions:
                records.append(
                    _score_prediction(
                        arm,
                        workload,
                        seed,
                        index,
                        signal,
                        prediction.abstained,
                        prediction.frequency_hz,
                        prediction.tentative_hz,
                        prediction.candidate_evals,
                        prediction.fft_passes,
                        prediction.escalated,
                        prediction.cheap_path,
                    )
                )
        persist_started = time.perf_counter_ns()
        store.flush()
        persistence_ns += time.perf_counter_ns() - persist_started
        total_ns = time.perf_counter_ns() - started
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if store is not None:
            store.close()
    total_ms = _ns_to_ms(total_ns)
    persist_ms = _ns_to_ms(persistence_ns)
    routing_ms = _ns_to_ms(routing_ns)
    compute_ms = _ns_to_ms(compute_ns)
    overhead = None if total_ms <= 0.0 else (routing_ms + persist_ms) / total_ms
    persist_ratio = None if total_ms <= 0.0 else persist_ms / total_ms
    return with_null_joules(
        {
            "arm": arm,
            "workload": workload,
            "seed": seed,
            "n_signals": len(indexed_signals),
            "wall_clock_ms": total_ms,
            "compute_ms": compute_ms,
            "routing_ms": routing_ms,
            "persistence_ms": persist_ms,
            "persistence_ratio": persist_ratio,
            "net_overhead_ratio": overhead,
            "peak_memory_kib": peak / 1024.0,
            "candidate_evals": sum(record.candidate_evals for record in records)
            if record_predictions
            else None,
            "fft_passes": sum(record.fft_passes for record in records)
            if record_predictions
            else None,
            "records": records,
        }
    )


def _primary_batch(seed: int) -> list[tuple[int, SealedSignal]]:
    batch = generate_batch(seed, N_PER_SEED)
    return list(enumerate(batch))


def _arm_order(seed: int) -> list[str]:
    names = list(ARM_NAMES)
    random.Random(ORDER_SEED + seed).shuffle(names)
    return names


def _warmup() -> None:
    batch = _primary_batch(WARMUP_SEED)
    for arm in ARM_NAMES:
        run_arm_on_batch(arm, "warmup", WARMUP_SEED, batch, record_predictions=False)


def _run_workload(
    workload: str,
    seeds: tuple[int, ...],
    batch_for_seed: Any,
) -> tuple[dict[str, list[TrialRecord]], dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[TrialRecord]] = {name: [] for name in ARM_NAMES}
    timings: dict[str, list[dict[str, Any]]] = {name: [] for name in ARM_NAMES}
    for seed in seeds:
        if seed in TUNING_SEEDS:
            raise RuntimeError("held-out seed collides with a tuning seed")
        batch = batch_for_seed(seed)
        for arm in _arm_order(seed):
            timed = run_arm_on_batch(
                arm,
                workload,
                seed,
                batch,
                record_predictions=True,
            )
            records = timed.pop("records")
            grouped[arm].extend(records)
            timings[arm].append(timed)
    for name in ARM_NAMES:
        grouped[name] = sorted(
            grouped[name],
            key=lambda record: (record.seed, record.signal_index),
        )
        timings[name] = sorted(timings[name], key=lambda row: int(row["seed"]))
    return grouped, timings


def _seed_metric(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row[key]
        if not isinstance(value, float):
            raise TypeError(f"{key} must be a float")
        values.append(value)
    return values


def _arm_summary(
    records: list[TrialRecord],
    timings: list[dict[str, Any]],
) -> dict[str, Any]:
    walls = _seed_metric(timings, "wall_clock_ms")
    compute = _seed_metric(timings, "compute_ms")
    routing = _seed_metric(timings, "routing_ms")
    persist = _seed_metric(timings, "persistence_ms")
    memory = _seed_metric(timings, "peak_memory_kib")
    persist_ratios = _seed_metric(timings, "persistence_ratio")
    overheads = _seed_metric(timings, "net_overhead_ratio")
    determinate_n = sum(1 for record in records if record.determinate)
    ambiguous_n = sum(1 for record in records if record.ambiguous)
    return with_null_joules(
        {
            "arm": records[0].arm if records else None,
            "workload": records[0].workload if records else None,
            "n_signals": len(records),
            "determinate_n": determinate_n,
            "ambiguous_n": ambiguous_n,
            "determinate_accuracy": determinate_accuracy(records),
            "ambiguous_abstention_rate": ambiguous_abstention_rate(records),
            "candidate_evals": candidate_evals_total(records),
            "fft_passes": fft_passes_total(records),
            "wall_clock_ms": {
                "median": median(walls),
                "iqr": iqr(walls),
                "per_seed": walls,
                "measured_joules": None,
            },
            "compute_ms": {"median": median(compute), "iqr": iqr(compute), "measured_joules": None},
            "routing_ms": {"median": median(routing), "iqr": iqr(routing), "measured_joules": None},
            "persistence_ms": {
                "median": median(persist),
                "iqr": iqr(persist),
                "measured_joules": None,
            },
            "peak_memory_kib": {
                "median": median(memory),
                "iqr": iqr(memory),
                "measured_joules": None,
            },
            "persistence_ratio": {
                "median": median(persist_ratios),
                "measured_joules": None,
            },
            "net_overhead_ratio": {
                "median": median(overheads),
                "measured_joules": None,
            },
            "per_seed": [
                with_null_joules({k: v for k, v in row.items() if k != "records"})
                for row in timings
            ],
        }
    )


def _src_imports_harness() -> bool:
    src = _REPO / "src"
    if not src.is_dir():
        return False
    for path in src.rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "cost_aware_routing" in text:
            return True
    return False


def _retention_ok(
    grouped: dict[str, list[TrialRecord]], expected: int, *, require_ambiguous: bool
) -> bool:
    for records in grouped.values():
        if len(records) != expected:
            return False
        ambiguous = sum(1 for record in records if record.ambiguous)
        determinate = sum(1 for record in records if record.determinate)
        if ambiguous + determinate != len(records):
            return False
        if determinate == 0:
            return False
        if require_ambiguous and ambiguous == 0:
            return False
        if any(record.ambiguous and record.correct is True for record in records):
            return False
        if any(record.measured_joules is not None for record in records):
            return False
    return True


def _trial_payload(record: TrialRecord) -> dict[str, Any]:
    return with_null_joules(
        {
            "arm": record.arm,
            "workload": record.workload,
            "seed": record.seed,
            "signal_index": record.signal_index,
            "kind": record.kind,
            "determinate": record.determinate,
            "ambiguous": record.ambiguous,
            "reference_hz": record.reference_hz,
            "prediction_hash": record.prediction_hash,
            "abstained": record.abstained,
            "frequency_hz": record.frequency_hz,
            "tentative_hz": record.tentative_hz,
            "correct": record.correct,
            "candidate_evals": record.candidate_evals,
            "fft_passes": record.fft_passes,
            "escalated": record.escalated,
            "cheap_path": record.cheap_path,
        }
    )


def build_report() -> dict[str, Any]:
    """Execute the frozen study and apply the preregistered PASS/FAIL rules."""

    if set(TUNING_SEEDS) & set(HELD_OUT_SEEDS):
        raise RuntimeError("tuning seeds and held-out seeds overlap")
    if set(HELD_OUT_SEEDS) & set(ALL_HARD_SEEDS):
        raise RuntimeError("primary and all-hard seeds overlap")
    _warmup()
    primary, primary_timings = _run_workload(WORKLOAD_PRIMARY, HELD_OUT_SEEDS, _primary_batch)
    all_hard, all_hard_timings = _run_workload(
        WORKLOAD_ALL_HARD,
        ALL_HARD_SEEDS,
        lambda seed: generate_all_hard_batch(seed, N_PER_SEED),
    )

    primary_ok = _retention_ok(primary, PRIMARY_SIGNALS_PER_ARM, require_ambiguous=True)
    all_hard_ok = _retention_ok(all_hard, ALL_HARD_SIGNALS_PER_ARM, require_ambiguous=True)
    hashes_ok = True
    try:
        verify_sha256sums()
    except SystemExit:
        hashes_ok = False
    runtime_import = _src_imports_harness()
    joules_ok = True

    primary_arms = {name: _arm_summary(primary[name], primary_timings[name]) for name in ARM_NAMES}
    hard_arms = {name: _arm_summary(all_hard[name], all_hard_timings[name]) for name in ARM_NAMES}

    inmem_evals = int(primary_arms[ARM_FIXED_INMEM]["candidate_evals"])
    adaptive_evals = int(primary_arms[ARM_ADAPTIVE_REPLAY]["candidate_evals"])
    persisted_evals = int(primary_arms[ARM_FIXED_PERSISTED]["candidate_evals"])
    cost_evals = int(primary_arms[ARM_COST_AWARE]["candidate_evals"])
    h1_reduction = reduction_ratio(adaptive_evals, inmem_evals)
    h2_reduction = reduction_ratio(cost_evals, persisted_evals)

    adaptive_walls = _seed_metric(primary_timings[ARM_ADAPTIVE_REPLAY], "wall_clock_ms")
    inmem_walls = _seed_metric(primary_timings[ARM_FIXED_INMEM], "wall_clock_ms")
    cost_walls = _seed_metric(primary_timings[ARM_COST_AWARE], "wall_clock_ms")
    persisted_walls = _seed_metric(primary_timings[ARM_FIXED_PERSISTED], "wall_clock_ms")
    h1_diffs = [left - right for left, right in zip(adaptive_walls, inmem_walls, strict=True)]
    h2_diffs = [left - right for left, right in zip(cost_walls, adaptive_walls, strict=True)]
    h1_wilcoxon = wilcoxon_signed_rank(h1_diffs, alternative="greater")
    h2_wilcoxon = wilcoxon_signed_rank(h2_diffs, alternative="less")

    h1_metrics = with_null_joules(
        {
            "candidate_eval_reduction": h1_reduction,
            "candidate_evals_adaptive": adaptive_evals,
            "candidate_evals_inmem": inmem_evals,
            "median_wall_clock_ms_adaptive": median(adaptive_walls),
            "median_wall_clock_ms_inmem": median(inmem_walls),
            "median_persistence_ratio_adaptive": median(
                _seed_metric(primary_timings[ARM_ADAPTIVE_REPLAY], "persistence_ratio")
            ),
            "wilcoxon_wall_adaptive_gt_inmem": h1_wilcoxon,
        }
    )
    h2_metrics = with_null_joules(
        {
            "candidate_eval_reduction": h2_reduction,
            "candidate_evals_cost_aware": cost_evals,
            "candidate_evals_persisted": persisted_evals,
            "median_wall_clock_ms_cost_aware": median(cost_walls),
            "median_wall_clock_ms_persisted": median(persisted_walls),
            "median_wall_clock_ms_adaptive": median(adaptive_walls),
            "determinate_accuracy_cost_aware": primary_arms[ARM_COST_AWARE]["determinate_accuracy"],
            "determinate_accuracy_persisted": primary_arms[ARM_FIXED_PERSISTED][
                "determinate_accuracy"
            ],
            "ambiguous_abstention_cost_aware": primary_arms[ARM_COST_AWARE][
                "ambiguous_abstention_rate"
            ],
            "wilcoxon_wall_cost_lt_replay": h2_wilcoxon,
        }
    )
    hard_cost_walls = _seed_metric(all_hard_timings[ARM_COST_AWARE], "wall_clock_ms")
    hard_persisted_walls = _seed_metric(all_hard_timings[ARM_FIXED_PERSISTED], "wall_clock_ms")
    hard_naive_walls = _seed_metric(all_hard_timings[ARM_NAIVE], "wall_clock_ms")
    h3_metrics = with_null_joules(
        {
            "median_wall_clock_ms_cost_aware": median(hard_cost_walls),
            "median_wall_clock_ms_persisted": median(hard_persisted_walls),
            "median_wall_clock_ms_naive": median(hard_naive_walls),
            "candidate_evals_cost_aware": int(hard_arms[ARM_COST_AWARE]["candidate_evals"]),
            "candidate_evals_persisted": int(hard_arms[ARM_FIXED_PERSISTED]["candidate_evals"]),
            "candidate_evals_naive": int(hard_arms[ARM_NAIVE]["candidate_evals"]),
            "measured_joules_all_null": True,
        }
    )

    protocol = with_null_joules(
        {
            "hidden_reference_hash_before_score": True,
            "sha256sums_match": hashes_ok,
            "measured_joules_null": joules_ok,
            "src_runtime_import": runtime_import,
            "network_calls": False,
            "primary_retention": primary_ok,
            "all_hard_retention": all_hard_ok,
        }
    )
    protocol_pass = hashes_ok and joules_ok and (not runtime_import) and primary_ok and all_hard_ok
    protocol["check"] = LABEL_PASS if protocol_pass else LABEL_FAIL

    report = with_null_joules(
        {
            "study_id": STUDY_ID,
            "frozen_on": FROZEN_ON,
            "record_type": "RR",
            "status": "HYPOTHESIS_UNDER_TEST",
            "benchmark": "chapter_33_cost_aware_routing_persistence_inversion",
            "data": "synthetic",
            "canonical_modified": False,
            "runtime_import": runtime_import,
            "network_calls": False,
            "epistemic_status": with_null_joules(
                {
                    "lattice_law": "HYPOTHESIS_UNDER_TEST",
                    "scalar_phi_formula": "RETRACTED",
                    "scalar_phi_expression": "C = (O × A × B) × φ",
                    "general_intelligence": "NOT_ESTABLISHED",
                    "consciousness": "NOT_ESTABLISHED",
                    "physical_energy_savings": "NOT_CLAIMED",
                    "fibonacci_superiority": "NOT_CLAIMED",
                    "measurement_only": True,
                }
            ),
            "design": with_null_joules(
                {
                    "n_samples": N_SAMPLES,
                    "grid_hz": list(GRID_HZ),
                    "tolerance_hz": TOLERANCE_HZ,
                    "n_per_seed": N_PER_SEED,
                    "tuning_seeds": list(TUNING_SEEDS),
                    "held_out_seeds": list(HELD_OUT_SEEDS),
                    "all_hard_seeds": list(ALL_HARD_SEEDS),
                    "warmup_seed": WARMUP_SEED,
                    "order_seed": ORDER_SEED,
                    "primary_signals_per_arm": PRIMARY_SIGNALS_PER_ARM,
                    "all_hard_signals_per_arm": ALL_HARD_SIGNALS_PER_ARM,
                    "arms": list(ARM_NAMES),
                }
            ),
            "protocol": protocol,
            "h1": with_null_joules(
                {
                    "name": "overhead_inversion",
                    "metrics": h1_metrics,
                    "outcome": outcome_h1(h1_metrics),
                }
            ),
            "h2": with_null_joules(
                {
                    "name": "bounded_overhead_cost_aware_routing",
                    "metrics": h2_metrics,
                    "outcome": outcome_h2(h2_metrics),
                }
            ),
            "h3": with_null_joules(
                {
                    "name": "all_hard_negative_control_and_no_joules",
                    "metrics": h3_metrics,
                    "outcome": outcome_h3(h3_metrics),
                }
            ),
            "primary_arms": [primary_arms[name] for name in ARM_NAMES],
            "all_hard_arms": [hard_arms[name] for name in ARM_NAMES],
            "primary_trials": with_null_joules(
                {name: [_trial_payload(record) for record in primary[name]] for name in ARM_NAMES}
            ),
            "all_hard_trials": with_null_joules(
                {name: [_trial_payload(record) for record in all_hard[name]] for name in ARM_NAMES}
            ),
            "costs_are_not_energy": True,
            "energy_conversion": "NOT_PERFORMED",
            "code_sha256": with_null_joules(code_digests()),
        }
    )
    try:
        enforce_measured_joules(report)
    except RuntimeError:
        report["protocol"]["measured_joules_null"] = False
        report["protocol"]["check"] = LABEL_FAIL
        report["h3"]["metrics"]["measured_joules_all_null"] = False
        report["h3"]["outcome"] = LABEL_FAIL
        joules_ok = False
    if not joules_ok:
        report["h3"]["outcome"] = LABEL_FAIL
    return report


def render_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_summary(report: dict[str, Any]) -> str:
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_33_cost_aware_routing_persistence_inversion",
        f"protocol_check: {report['protocol']['check']}",
        f"h1_outcome: {report['h1']['outcome']}",
        f"h2_outcome: {report['h2']['outcome']}",
        f"h3_outcome: {report['h3']['outcome']}",
        "measured_joules: null",
        "energy_conversion: not_performed",
        "lattice_law: HYPOTHESIS_UNDER_TEST",
        "scalar_phi_formula: RETRACTED",
        "scalar_phi_expression: C = (O × A × B) × φ",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "physical_energy_savings: NOT_CLAIMED",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
    ]
    h1 = report["h1"]["metrics"]
    h2 = report["h2"]["metrics"]
    h3 = report["h3"]["metrics"]
    lines.append(f"h1_candidate_eval_reduction: {h1['candidate_eval_reduction']}")
    lines.append(f"h1_median_wall_clock_ms_adaptive: {h1['median_wall_clock_ms_adaptive']}")
    lines.append(f"h1_median_wall_clock_ms_inmem: {h1['median_wall_clock_ms_inmem']}")
    lines.append(f"h1_median_persistence_ratio_adaptive: {h1['median_persistence_ratio_adaptive']}")
    lines.append(f"h1_wilcoxon_p: {h1['wilcoxon_wall_adaptive_gt_inmem']['p_value']}")
    lines.append(f"h2_candidate_eval_reduction: {h2['candidate_eval_reduction']}")
    lines.append(f"h2_median_wall_clock_ms_cost_aware: {h2['median_wall_clock_ms_cost_aware']}")
    lines.append(f"h2_median_wall_clock_ms_persisted: {h2['median_wall_clock_ms_persisted']}")
    lines.append(f"h2_median_wall_clock_ms_adaptive: {h2['median_wall_clock_ms_adaptive']}")
    lines.append(f"h2_determinate_accuracy_cost_aware: {h2['determinate_accuracy_cost_aware']}")
    lines.append(f"h2_determinate_accuracy_persisted: {h2['determinate_accuracy_persisted']}")
    lines.append(f"h2_ambiguous_abstention_cost_aware: {h2['ambiguous_abstention_cost_aware']}")
    lines.append(f"h2_wilcoxon_p: {h2['wilcoxon_wall_cost_lt_replay']['p_value']}")
    lines.append(f"h3_median_wall_clock_ms_cost_aware: {h3['median_wall_clock_ms_cost_aware']}")
    lines.append(f"h3_median_wall_clock_ms_persisted: {h3['median_wall_clock_ms_persisted']}")
    lines.append(f"h3_median_wall_clock_ms_naive: {h3['median_wall_clock_ms_naive']}")
    lines.append(f"h3_candidate_evals_cost_aware: {h3['candidate_evals_cost_aware']}")
    lines.append(f"h3_candidate_evals_persisted: {h3['candidate_evals_persisted']}")
    lines.append(f"h3_candidate_evals_naive: {h3['candidate_evals_naive']}")
    for payload in report["primary_arms"]:
        arm = payload["arm"]
        lines.append(f"primary_determinate_accuracy_{arm}: {payload['determinate_accuracy']}")
        lines.append(f"primary_ambiguous_abstention_{arm}: {payload['ambiguous_abstention_rate']}")
        lines.append(f"primary_candidate_evals_{arm}: {payload['candidate_evals']}")
        lines.append(f"primary_fft_passes_{arm}: {payload['fft_passes']}")
        lines.append(f"primary_median_wall_clock_ms_{arm}: {payload['wall_clock_ms']['median']}")
        lines.append(f"primary_peak_memory_kib_{arm}: {payload['peak_memory_kib']['median']}")
        lines.append(f"primary_net_overhead_ratio_{arm}: {payload['net_overhead_ratio']['median']}")
    lines.append(
        "This file is a measurement of a synthetic frequency task. "
        "It does not establish general intelligence or consciousness, "
        "and it does not convert latency or operation counts into energy."
    )
    return "\n".join(lines) + "\n"


def run() -> dict[str, Any]:
    verify_sha256sums()
    return build_report()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Chapter 33 cost-aware routing study.")
    parser.add_argument("--out", type=Path, default=None, help="Write results JSON.")
    parser.add_argument("--summary", type=Path, default=None, help="Write the plain-text summary.")
    args = parser.parse_args(argv)
    verify_sha256sums()
    report = build_report()
    rendered = render_report(report)
    if json.loads(rendered) != report:
        raise SystemExit("rendered report does not reload to the same object")
    print(f"study: {report['study_id']} protocol: {report['protocol']['check']}")
    print(f"h1: {report['h1']['outcome']}")
    print(f"h2: {report['h2']['outcome']}")
    print(f"h3: {report['h3']['outcome']}")
    print("measured_joules: null")
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    if args.summary is not None:
        args.summary.write_text(render_summary(report), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
