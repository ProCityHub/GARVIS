"""Read-only cross-study claims ledger for P-LIM-052.

The ledger hashes study files, optionally re-runs committed studies in a
temporary copy, and scores treatment versus the strongest preregistered
simple baseline. It never writes into another study directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

STUDY_ID = "P-LIM-052"
FROZEN_ON = "2026-12-30"
DEFAULT_TOLERANCE = 1e-9
WILSON_Z = 1.959963984540054
H3_THRESHOLD = 0.25
EXCLUDE_STUDY_NAMES = frozenset({"limitations_ledger"})
RUNNER_NAMES = (
    "run_experiment.py",
    "run_ablation.py",
    "run_benchmark.py",
    "run_transfer.py",
    "run_curve.py",
    "run_harness.py",
    "run_fixture.py",
    "run.py",
)
CLAIM_STATUSES = (
    "TREATMENT_WINS",
    "BASELINE_MATCHES_OR_BEATS",
    "NOT_RUN",
    "NO_PREREG_BASELINE",
)
LABEL_AFFIRM = "SUPPORTED"
LABEL_NEGATE = "NOT_SUPPORTED"
LABEL_INCONCLUSIVE = "INCONCLUSIVE"
FORBIDDEN_OUTPUT_MARKERS = (
    "agi percentage",
    "agi_percentage",
    "agipercentage",
    "composite_score",
    "composite score",
)

# Frozen adapters. Keys are study directory names.
ADAPTERS: dict[str, dict[str, Any]] = {
    "autonomous_objectives": {
        "kind": "mapped",
        "treatment": "adaptive_verified_yield",
        "baselines": (
            "fixed_round_robin",
            "uniform_random",
            "naive_hypothesis_volume",
            "fixed_required_only",
        ),
        "metric_path": ("arms", "{arm}", "verified_yield_efficiency"),
        "higher_is_better": True,
        "h2_metric_path": ("arms", "adaptive_verified_yield", "verified_yield_efficiency"),
        "contrast_ci": True,
        "contrast_keys": {
            "fixed_round_robin": ("h1", "vs_fixed_round_robin", "cluster_adjusted"),
            "uniform_random": ("h1", "vs_uniform_random", "cluster_adjusted"),
            "naive_hypothesis_volume": ("h1", "vs_naive_hypothesis_volume", "cluster_adjusted"),
        },
        "required_win_contrasts": (
            "fixed_round_robin",
            "uniform_random",
            "naive_hypothesis_volume",
        ),
        "runner_module": "research.autonomous_objectives.run_experiment",
        "runner_args": ("--write",),
        "has_prereg_baseline": True,
    },
    "cost_aware_routing": {
        "kind": "cost_aware",
        "treatment": "cost_aware_incremental",
        "baselines": (
            "fixed_harmonic_inmem",
            "fixed_harmonic_persisted",
            "naive_precompute_all",
        ),
        "higher_is_better": True,
        "runner_module": "research.cost_aware_routing.run_experiment",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
        "has_prereg_baseline": True,
    },
    "escalation_ablation": {
        "kind": "escalation",
        "treatment": "A3",
        "baselines": ("A0", "A1"),
        "higher_is_better": True,
        "runner_module": "research.escalation_ablation.run_ablation",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
        "has_prereg_baseline": True,
    },
    "frequency_mode_selection": {
        "kind": "mapped",
        "treatment": "adaptive_prescoring",
        "baselines": ("fixed_spectral", "fixed_temporal", "fixed_hybrid"),
        "metric_path": ("arms", "{arm}", "determinate_accuracy"),
        "higher_is_better": True,
        "h2_metric_path": ("arms", "adaptive_prescoring", "determinate_accuracy"),
        "contrast_ci": True,
        "contrast_keys": {
            "fixed_spectral": ("h2", "vs_spectral", "cluster_adjusted"),
            "fixed_temporal": ("h2", "vs_temporal", "cluster_adjusted"),
        },
        "optional_win_contrasts": ("fixed_spectral", "fixed_temporal"),
        "runner_module": "research.frequency_mode_selection.run_experiment",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
        "has_prereg_baseline": True,
    },
    "independent_generalization": {
        "kind": "independent_generalization",
        "treatment": "dim_symbolic_abstain",
        "baselines": ("knn_local_abstain", "log_linear_ridge_abstain"),
        "higher_is_better": True,
        "runner_module": "research.independent_generalization.run_experiment",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
        "has_prereg_baseline": True,
    },
    "robotics_opav": {
        "kind": "mapped",
        "treatment": "learned_opav_gated",
        "baselines": ("fixed_nominal_gated", "fixed_conservative_gated"),
        "metric_path": ("arms", "{arm}", "navigable_goal_rate"),
        "higher_is_better": True,
        "h2_metric_path": ("arms", "learned_opav_gated", "navigable_goal_rate"),
        "contrast_ci": True,
        "contrast_keys": {
            "fixed_nominal_gated": ("h1", "vs_nominal", "cluster_adjusted"),
            "fixed_conservative_gated": ("h1", "vs_conservative", "cluster_adjusted"),
        },
        "required_win_contrasts": (
            "fixed_nominal_gated",
            "fixed_conservative_gated",
        ),
        "runner_module": "research.robotics_opav.run_experiment",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
        "has_prereg_baseline": True,
    },
    "cross_domain_transfer": {
        "kind": "unread",
        "has_prereg_baseline": True,
        "runner_module": "research.cross_domain_transfer.run_transfer",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
    },
    "dimensional_symbolic": {
        "kind": "unread",
        "has_prereg_baseline": True,
        "runner_module": "research.dimensional_symbolic.run_experiment",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
    },
    "golden_weighting": {
        "kind": "unread",
        "has_prereg_baseline": True,
        "runner_module": "research.golden_weighting.run_benchmark",
        "runner_args": ("--out", "{results}"),
    },
    "prediction_error_curve": {
        "kind": "unread",
        "has_prereg_baseline": True,
        "runner_module": "research.prediction_error_curve.run_curve",
        "runner_args": ("--out", "{results}"),
    },
    "recursive_invention": {
        "kind": "unread",
        "has_prereg_baseline": True,
        "runner_module": "research.recursive_invention.run_experiment",
        "runner_args": ("--out", "{results}", "--summary", "{summary}"),
    },
    "strategy_reliability": {
        "kind": "unread",
        "has_prereg_baseline": True,
        "runner_module": "research.strategy_reliability.run_harness",
        "runner_args": ("--out", "{results}"),
    },
    "quantum": {"kind": "unread", "has_prereg_baseline": False},
    "seed_001": {"kind": "unread", "has_prereg_baseline": False},
}


def repo_root_from(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "research").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("repository root not found")


def repo_relative(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def hash_tree(root: Path, *, exclude_names: Iterable[str] = ()) -> dict[str, str]:
    excluded = set(exclude_names)
    records: dict[str, str] = {}
    if not root.exists():
        return records
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        parts = Path(relative).parts
        if parts and parts[0] in excluded:
            continue
        if "__pycache__" in parts or path.suffix == ".pyc":
            continue
        records[relative] = sha256_file(path)
    return records


def parse_sha256sums(text: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pieces = line.split(None, 1)
        if len(pieces) != 2:
            raise ValueError(f"malformed SHA256SUMS line: {raw!r}")
        digest, name = pieces
        name = name.lstrip("*").strip()
        rows.append((digest.lower(), name))
    return rows


def verify_sha256sums_file(sums_path: Path, repo: Path | None = None) -> dict[str, Any]:
    base = sums_path.parent
    mismatches: list[dict[str, str]] = []
    checked = 0
    sums_label = repo_relative(sums_path, repo) if repo is not None else sums_path.as_posix()
    try:
        rows = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        return {
            "path": sums_label,
            "status": "FAIL",
            "checked": 0,
            "mismatches": [{"file": sums_path.name, "reason": str(exc)}],
        }
    for digest, name in rows:
        target = (base / name).resolve()
        checked += 1
        if not target.is_file():
            mismatches.append({"file": name, "reason": "missing"})
            continue
        try:
            actual = sha256_file(target)
        except OSError as exc:
            mismatches.append({"file": name, "reason": f"unreadable: {exc}"})
            continue
        if actual != digest:
            mismatches.append(
                {
                    "file": name,
                    "reason": "digest_mismatch",
                    "expected": digest,
                    "actual": actual,
                }
            )
    status = "PASS" if not mismatches else "FAIL"
    return {
        "path": sums_label,
        "status": status,
        "checked": checked,
        "mismatches": mismatches,
    }


def study_hash_status(study_dir: Path, repo: Path | None = None) -> dict[str, Any]:
    sums_files = sorted(study_dir.rglob("SHA256SUMS"))
    if not sums_files:
        return {
            "hash_status": "HASH_ABSENT",
            "sums_files": [],
            "details": [],
        }
    details = [verify_sha256sums_file(path, repo) for path in sums_files]
    failed = [item for item in details if item["status"] != "PASS"]
    return {
        "hash_status": "FAIL" if failed else "PASS",
        "sums_files": [path.relative_to(study_dir).as_posix() for path in sums_files],
        "details": details,
    }


def discover_real_studies(research_root: Path) -> list[Path]:
    studies: list[Path] = []
    if not research_root.is_dir():
        return studies
    for child in sorted(research_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in EXCLUDE_STUDY_NAMES or child.name.startswith("."):
            continue
        if child.name == "__pycache__":
            continue
        studies.append(child)
    return studies


def discover_fixture_studies(fixtures_root: Path) -> list[Path]:
    studies: list[Path] = []
    if not fixtures_root.is_dir():
        return studies
    for child in sorted(fixtures_root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            studies.append(child)
    return studies


def find_runner(study_dir: Path) -> Path | None:
    for name in RUNNER_NAMES:
        candidate = study_dir / name
        if candidate.is_file():
            return candidate
    return None


def _dig(payload: Any, path: Sequence[str]) -> Any:
    current = payload
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _interval_from(payload: Any) -> tuple[float, float] | None:
    if not isinstance(payload, Mapping):
        return None
    low = _as_float(payload.get("ci_low"))
    high = _as_float(payload.get("ci_high"))
    if low is None or high is None:
        return None
    if low > high:
        low, high = high, low
    return (low, high)


def intervals_overlap(left: tuple[float, float], right: tuple[float, float]) -> bool:
    return left[0] <= right[1] and right[0] <= left[1]


def stronger(left: float, right: float, *, higher_is_better: bool) -> bool:
    return left > right if higher_is_better else left < right


def best_baseline(
    scores: Mapping[str, float], *, higher_is_better: bool
) -> tuple[str, float] | None:
    if not scores:
        return None
    items = list(scores.items())
    if higher_is_better:
        name, value = max(items, key=lambda item: (item[1], item[0]))
    else:
        name, value = min(items, key=lambda item: (item[1], item[0]))
    return name, value


def classify_contrast(
    treatment: float,
    baseline: float,
    *,
    higher_is_better: bool,
    treatment_ci: tuple[float, float] | None = None,
    baseline_ci: tuple[float, float] | None = None,
    contrast_ci: tuple[float, float] | None = None,
    margin: float = 0.0,
) -> str:
    if higher_is_better:
        delta = treatment - baseline
        margin_met = delta > margin
        contrast_wins = contrast_ci is not None and contrast_ci[0] > 0.0
    else:
        delta = baseline - treatment
        margin_met = delta > margin
        contrast_wins = contrast_ci is not None and contrast_ci[1] < 0.0
    if contrast_ci is not None:
        if contrast_wins and margin_met:
            return "TREATMENT_WINS"
        return "BASELINE_MATCHES_OR_BEATS"
    if treatment_ci is not None and baseline_ci is not None:
        if intervals_overlap(treatment_ci, baseline_ci):
            return "BASELINE_MATCHES_OR_BEATS"
    if margin_met and stronger(treatment, baseline, higher_is_better=higher_is_better):
        return "TREATMENT_WINS"
    return "BASELINE_MATCHES_OR_BEATS"


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2.0 * n)) / denom
    inner = (phat * (1.0 - phat) + z2 / (4.0 * n)) / n
    margin = (z * math.sqrt(inner)) / denom
    low = max(0.0, centre - margin)
    high = min(1.0, centre + margin)
    return (low, high)


def h3_label(rate: float | None, low: float | None, high: float | None, n: int) -> str:
    if n <= 0 or rate is None or low is None or high is None:
        return LABEL_INCONCLUSIVE
    if low >= H3_THRESHOLD:
        return LABEL_AFFIRM
    if high < H3_THRESHOLD:
        return LABEL_NEGATE
    return LABEL_INCONCLUSIVE


def load_results(study_dir: Path) -> dict[str, Any] | None:
    path = study_dir / "results.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _fixture_claim(results: Mapping[str, Any]) -> dict[str, Any]:
    treatment = results.get("treatment")
    baselines = results.get("baselines")
    if not isinstance(treatment, Mapping) or not isinstance(baselines, list):
        return {
            "claim_status": "NO_PREREG_BASELINE",
            "reason": "fixture missing treatment or baselines",
        }
    t_metric = _as_float(treatment.get("primary_metric"))
    higher = bool(results.get("higher_is_better", True))
    margin = _as_float(results.get("margin")) or 0.0
    scores: dict[str, float] = {}
    baseline_cis: dict[str, tuple[float, float] | None] = {}
    for item in baselines:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "baseline"))
        metric = _as_float(item.get("primary_metric"))
        if metric is None:
            continue
        scores[name] = metric
        low = _as_float(item.get("ci_low"))
        high = _as_float(item.get("ci_high"))
        baseline_cis[name] = (low, high) if low is not None and high is not None else None
    chosen = best_baseline(scores, higher_is_better=higher)
    if t_metric is None or chosen is None:
        return {
            "claim_status": "NO_PREREG_BASELINE",
            "reason": "fixture metrics missing",
        }
    b_name, b_metric = chosen
    t_low = _as_float(treatment.get("ci_low"))
    t_high = _as_float(treatment.get("ci_high"))
    t_ci = (t_low, t_high) if t_low is not None and t_high is not None else None
    status = classify_contrast(
        t_metric,
        b_metric,
        higher_is_better=higher,
        treatment_ci=t_ci,
        baseline_ci=baseline_cis.get(b_name),
        margin=margin,
    )
    return {
        "claim_status": status,
        "treatment_name": str(treatment.get("name", "treatment")),
        "treatment_metric": t_metric,
        "baseline_name": b_name,
        "baseline_metric": b_metric,
        "higher_is_better": higher,
        "margin": margin,
        "primary_metric_name": str(results.get("primary_metric_name", "primary_metric")),
    }


def _mapped_claim(results: Mapping[str, Any], adapter: Mapping[str, Any]) -> dict[str, Any]:
    treatment_name = str(adapter["treatment"])
    path_tmpl: Sequence[str] = adapter["metric_path"]
    t_path = tuple(treatment_name if part == "{arm}" else part for part in path_tmpl)
    t_metric = _as_float(_dig(results, t_path))
    scores: dict[str, float] = {}
    for baseline in adapter["baselines"]:
        b_path = tuple(baseline if part == "{arm}" else part for part in path_tmpl)
        metric = _as_float(_dig(results, b_path))
        if metric is not None:
            scores[str(baseline)] = metric
    chosen = best_baseline(scores, higher_is_better=bool(adapter["higher_is_better"]))
    if t_metric is None or chosen is None:
        return {
            "claim_status": "NOT_RUN",
            "reason": "primary metric missing from committed results.json",
        }
    b_name, b_metric = chosen
    contrast_ci = None
    contrast_keys = adapter.get("contrast_keys") or {}
    if adapter.get("contrast_ci") and b_name in contrast_keys:
        contrast_ci = _interval_from(_dig(results, contrast_keys[b_name]))
    status = classify_contrast(
        t_metric,
        b_metric,
        higher_is_better=bool(adapter["higher_is_better"]),
        contrast_ci=contrast_ci,
    )
    if status == "TREATMENT_WINS":
        for required in adapter.get("required_win_contrasts") or ():
            required_ci = _interval_from(_dig(results, contrast_keys.get(required, ())))
            if required_ci is None or required_ci[0] <= 0.0:
                status = "BASELINE_MATCHES_OR_BEATS"
                break
        for optional in adapter.get("optional_win_contrasts") or ():
            optional_ci = _interval_from(_dig(results, contrast_keys.get(optional, ())))
            if optional_ci is not None and optional_ci[0] <= 0.0:
                status = "BASELINE_MATCHES_OR_BEATS"
                break
    payload = {
        "claim_status": status,
        "treatment_name": treatment_name,
        "treatment_metric": t_metric,
        "baseline_name": b_name,
        "baseline_metric": b_metric,
        "higher_is_better": bool(adapter["higher_is_better"]),
        "primary_metric_name": path_tmpl[-1],
    }
    if contrast_ci is not None:
        payload["contrast_ci_low"] = contrast_ci[0]
        payload["contrast_ci_high"] = contrast_ci[1]
    return payload


def _cost_aware_claim(results: Mapping[str, Any], adapter: Mapping[str, Any]) -> dict[str, Any]:
    arms = results.get("primary_arms")
    if not isinstance(arms, list):
        return {"claim_status": "NOT_RUN", "reason": "primary_arms missing"}
    by_name: dict[str, Mapping[str, Any]] = {}
    for item in arms:
        if isinstance(item, Mapping) and "arm" in item:
            by_name[str(item["arm"])] = item
    treatment_name = str(adapter["treatment"])
    treatment_arm = by_name.get(treatment_name)
    t_metric = _as_float(treatment_arm.get("determinate_accuracy") if treatment_arm else None)
    scores: dict[str, float] = {}
    for baseline in adapter["baselines"]:
        arm = by_name.get(str(baseline))
        metric = _as_float(arm.get("determinate_accuracy") if arm else None)
        if metric is not None:
            scores[str(baseline)] = metric
    chosen = best_baseline(scores, higher_is_better=True)
    if t_metric is None or chosen is None:
        return {"claim_status": "NOT_RUN", "reason": "determinate_accuracy missing"}
    b_name, b_metric = chosen
    status = classify_contrast(t_metric, b_metric, higher_is_better=True)
    return {
        "claim_status": status,
        "treatment_name": treatment_name,
        "treatment_metric": t_metric,
        "baseline_name": b_name,
        "baseline_metric": b_metric,
        "higher_is_better": True,
        "primary_metric_name": "determinate_accuracy",
    }


def _escalation_arm_metric(results: Mapping[str, Any], arm_name: str) -> float | None:
    arms = results.get("arms")
    if not isinstance(arms, list):
        return None
    for item in arms:
        if isinstance(item, Mapping) and item.get("arm") == arm_name:
            matched = item.get("matched_cap")
            if isinstance(matched, Mapping):
                return _as_float(matched.get("determinate_accuracy"))
    return None


def _escalation_claim(results: Mapping[str, Any], adapter: Mapping[str, Any]) -> dict[str, Any]:
    treatment_name = str(adapter["treatment"])
    t_metric = _escalation_arm_metric(results, treatment_name)
    scores: dict[str, float] = {}
    for baseline in adapter["baselines"]:
        metric = _escalation_arm_metric(results, str(baseline))
        if metric is not None:
            scores[str(baseline)] = metric
    chosen = best_baseline(scores, higher_is_better=True)
    if t_metric is None or chosen is None:
        return {"claim_status": "NOT_RUN", "reason": "matched-cap accuracy missing"}
    b_name, b_metric = chosen
    contrast_ci = _interval_from(_dig(results, ("h1", "interval")))
    # H1 contrast is A3-A1, not necessarily the strongest baseline (A0).
    if b_name != "A1":
        contrast_ci = None
    status = classify_contrast(
        t_metric,
        b_metric,
        higher_is_better=True,
        contrast_ci=contrast_ci,
    )
    payload = {
        "claim_status": status,
        "treatment_name": treatment_name,
        "treatment_metric": t_metric,
        "baseline_name": b_name,
        "baseline_metric": b_metric,
        "higher_is_better": True,
        "primary_metric_name": "determinate_accuracy",
    }
    if contrast_ci is not None:
        payload["contrast_ci_low"] = contrast_ci[0]
        payload["contrast_ci_high"] = contrast_ci[1]
    return payload


def _ig_claim(results: Mapping[str, Any], adapter: Mapping[str, Any]) -> dict[str, Any]:
    h1 = results.get("h1")
    if not isinstance(h1, Mapping):
        return {"claim_status": "NOT_RUN", "reason": "h1 block missing"}
    t_metric = _as_float(h1.get("selective_dim"))
    knn = _as_float(h1.get("selective_knn"))
    ridge = _as_float(h1.get("selective_ridge"))
    scores: dict[str, float] = {}
    if knn is not None:
        scores["knn_local_abstain"] = knn
    if ridge is not None:
        scores["log_linear_ridge_abstain"] = ridge
    chosen = best_baseline(scores, higher_is_better=True)
    if t_metric is None or chosen is None:
        return {"claim_status": "NOT_RUN", "reason": "H1 selective metrics missing"}
    b_name, b_metric = chosen
    contrast_ci = None
    if b_name == "knn_local_abstain":
        contrast_ci = _interval_from(_dig(h1, ("knn_contrast", "cluster_adjusted")))
    status = classify_contrast(
        t_metric,
        b_metric,
        higher_is_better=True,
        contrast_ci=contrast_ci,
    )
    knn_ci = _interval_from(_dig(h1, ("knn_contrast", "cluster_adjusted")))
    if status == "TREATMENT_WINS" and (knn_ci is None or knn_ci[0] <= 0.0):
        status = "BASELINE_MATCHES_OR_BEATS"
    payload = {
        "claim_status": status,
        "treatment_name": str(adapter["treatment"]),
        "treatment_metric": t_metric,
        "baseline_name": b_name,
        "baseline_metric": b_metric,
        "higher_is_better": True,
        "primary_metric_name": "selective_accuracy_representable",
    }
    if contrast_ci is not None:
        payload["contrast_ci_low"] = contrast_ci[0]
        payload["contrast_ci_high"] = contrast_ci[1]
    return payload


def score_claim(study_name: str, study_dir: Path, results: dict[str, Any] | None) -> dict[str, Any]:
    adapter = ADAPTERS.get(study_name)
    if study_dir.parent.name == "fixtures" or (study_dir / "FIXTURE").is_file():
        if results is None:
            hash_info = study_hash_status(study_dir)
            if hash_info["hash_status"] == "FAIL":
                return {
                    "claim_status": "NOT_RUN",
                    "reason": "tamper fixture has no scored arms",
                }
            return {"claim_status": "NOT_RUN", "reason": "fixture results.json missing"}
        return _fixture_claim(results)
    if adapter is None:
        if results is None:
            return {
                "claim_status": "NO_PREREG_BASELINE",
                "reason": "no frozen adapter and no committed results.json",
            }
        return {
            "claim_status": "NO_PREREG_BASELINE",
            "reason": "no frozen adapter for this study directory",
        }
    if not adapter.get("has_prereg_baseline"):
        return {
            "claim_status": "NO_PREREG_BASELINE",
            "reason": "study has no preregistered simple baseline for this ledger",
        }
    if results is None:
        return {
            "claim_status": "NOT_RUN",
            "reason": "no committed results.json",
        }
    kind = adapter.get("kind")
    if kind == "mapped":
        return _mapped_claim(results, adapter)
    if kind == "cost_aware":
        return _cost_aware_claim(results, adapter)
    if kind == "escalation":
        return _escalation_claim(results, adapter)
    if kind == "independent_generalization":
        return _ig_claim(results, adapter)
    return {
        "claim_status": "NOT_RUN",
        "reason": "committed results.json is present but adapter kind is unread",
    }


def extract_h2_metric(
    study_name: str, results: Mapping[str, Any], study_dir: Path
) -> tuple[str, float] | None:
    if (study_dir / "FIXTURE").is_file() or study_dir.parent.name == "fixtures":
        treatment = results.get("treatment")
        if isinstance(treatment, Mapping):
            metric = _as_float(treatment.get("primary_metric"))
            if metric is not None:
                return ("treatment.primary_metric", metric)
        return None
    adapter = ADAPTERS.get(study_name, {})
    if study_name == "cost_aware_routing":
        arms = results.get("primary_arms")
        if isinstance(arms, list):
            for item in arms:
                if isinstance(item, Mapping) and item.get("arm") == "cost_aware_incremental":
                    metric = _as_float(item.get("determinate_accuracy"))
                    if metric is not None:
                        return ("cost_aware_incremental.determinate_accuracy", metric)
        return None
    if study_name == "escalation_ablation":
        metric = _escalation_arm_metric(results, "A3")
        if metric is not None:
            return ("A3.matched_cap.determinate_accuracy", metric)
        return None
    if study_name == "independent_generalization":
        metric = _as_float(_dig(results, ("h1", "selective_dim")))
        if metric is not None:
            return ("h1.selective_dim", metric)
        return None
    path = adapter.get("h2_metric_path")
    if isinstance(path, tuple):
        metric = _as_float(_dig(results, path))
        if metric is not None:
            return (".".join(path), metric)
    return None


def _copy_runtime_tree(repo: Path, dest: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(repo / "research", dest / "research", ignore=ignore)
    src = repo / "src"
    if src.is_dir():
        shutil.copytree(src, dest / "src", ignore=ignore)


def rerun_study(
    repo: Path,
    study_name: str,
    study_dir: Path,
    *,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    runner = find_runner(study_dir)
    results_path = study_dir / "results.json"
    if runner is None or not results_path.is_file():
        return {
            "reproduce_status": "NOT_APPLICABLE",
            "reason": "study lacks committed results.json or a deterministic runner",
        }
    adapter = ADAPTERS.get(study_name, {})
    module = adapter.get("runner_module")
    if not module:
        if runner.name == "run_fixture.py":
            module = None
        else:
            module = f"research.{study_name}.{runner.stem}"
    try:
        committed = load_results(study_dir)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        return {
            "reproduce_status": "FAIL",
            "reason": "committed results.json is unreadable or not valid JSON",
            "results_error_verbatim": str(exc),
        }
    if committed is None:
        return {
            "reproduce_status": "FAIL",
            "reason": "committed results.json is unreadable or not valid JSON",
        }
    extracted = extract_h2_metric(study_name, committed, study_dir)
    if extracted is None:
        adapter_kind = str(adapter.get("kind") or "")
        if study_name not in ADAPTERS or adapter_kind == "unread":
            return {
                "reproduce_status": "UNMAPPED",
                "reason": "ledger lacks a primary-metric mapping for this study",
            }
        return {
            "reproduce_status": "FAIL",
            "reason": "primary metric missing from committed results.json",
        }
    metric_name, committed_value = extracted
    with tempfile.TemporaryDirectory(prefix="p-lim-052-") as tmp:
        dest = Path(tmp)
        _copy_runtime_tree(repo, dest)
        copied_study = dest / "research" / study_name
        if study_dir.parent.name == "fixtures":
            copied_study = dest / "research" / "limitations_ledger" / "fixtures" / study_name
        out_results = copied_study / "results.json"
        out_summary = copied_study / "SUMMARY.txt"
        if out_results.is_file():
            # Stamp a known sentinel mtime without changing bytes so a later
            # rewrite is detectable even if the copied timestamp is in the future.
            os.utime(out_results, ns=(1_000_000_000, 1_000_000_000))
        before_mtime_ns = out_results.stat().st_mtime_ns if out_results.is_file() else None
        before_digest = sha256_file(out_results) if out_results.is_file() else None
        env = os.environ.copy()
        pythonpath = [str(dest), str(dest / "src")]
        if env.get("PYTHONPATH"):
            pythonpath.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if runner.name == "run_fixture.py":
            command = [sys.executable, str(copied_study / "run_fixture.py")]
        else:
            command = [sys.executable, "-m", str(module)]
            raw_args = adapter.get("runner_args") or ()
            for item in raw_args:
                if item == "{results}":
                    command.append(str(out_results))
                elif item == "{summary}":
                    command.append(str(out_summary))
                else:
                    command.append(str(item))
        try:
            completed = subprocess.run(
                command,
                cwd=str(dest),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "reproduce_status": "ERROR",
                "reason": f"runner timed out after {timeout_s}s",
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        if completed.returncode != 0:
            err = (completed.stderr or completed.stdout or "").strip()
            return {
                "reproduce_status": "ERROR",
                "reason": f"runner exit {completed.returncode}",
                "stderr_verbatim": err[-4000:],
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        if not out_results.is_file():
            return {
                "reproduce_status": "FAIL",
                "reason": "runner did not write results.json in the temporary copy",
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        after_mtime_ns = out_results.stat().st_mtime_ns
        after_digest = sha256_file(out_results)
        wrote_output = before_mtime_ns is None or after_mtime_ns != before_mtime_ns
        if before_digest is not None and after_digest != before_digest:
            wrote_output = True
        if not wrote_output:
            return {
                "reproduce_status": "FAIL",
                "reason": "runner exited 0 but did not write a new results.json",
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        try:
            rerun_payload = json.loads(out_results.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            return {
                "reproduce_status": "FAIL",
                "reason": "re-run results.json is unreadable or not valid JSON",
                "rerun_error_verbatim": str(exc),
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        if not isinstance(rerun_payload, dict):
            return {
                "reproduce_status": "FAIL",
                "reason": "re-run results.json is not a JSON object",
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        rerun_extracted = extract_h2_metric(study_name, rerun_payload, copied_study)
        if rerun_extracted is None:
            return {
                "reproduce_status": "FAIL",
                "reason": "primary metric missing from re-run results.json",
                "metric_name": metric_name,
                "committed_metric": committed_value,
            }
        _, rerun_value = rerun_extracted
        delta = abs(rerun_value - committed_value)
        tolerance = DEFAULT_TOLERANCE
        status = "PASS" if delta <= tolerance else "FAIL"
        return {
            "reproduce_status": status,
            "metric_name": metric_name,
            "committed_metric": committed_value,
            "rerun_metric": rerun_value,
            "abs_delta": delta,
            "tolerance": tolerance,
            "reason": (
                "within tolerance" if status == "PASS" else "primary metric delta exceeds tolerance"
            ),
        }


def score_study(
    repo: Path,
    study_dir: Path,
    *,
    rerun: bool,
) -> dict[str, Any]:
    name = study_dir.name
    hash_info = study_hash_status(study_dir, repo)
    results = None
    results_error = None
    results_exist = (study_dir / "results.json").is_file()
    try:
        results = load_results(study_dir)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        results_error = str(exc)
    claim = score_claim(name, study_dir, results)
    runner = find_runner(study_dir)
    if results_exist and runner is not None and (results_error or results is None):
        reproduce = {
            "reproduce_status": "FAIL",
            "reason": "committed results.json is unreadable or not valid JSON",
            "results_error_verbatim": results_error or "unreadable",
        }
    elif rerun and results is not None and runner is not None:
        reproduce = rerun_study(repo, name, study_dir)
    elif results is not None and runner is not None:
        reproduce = {
            "reproduce_status": "NOT_APPLICABLE",
            "reason": "re-run disabled for this ledger invocation",
        }
    else:
        reproduce = {
            "reproduce_status": "NOT_APPLICABLE",
            "reason": "study lacks committed results.json or a deterministic runner",
        }
    row: dict[str, Any] = {
        "study": name,
        "path": repo_relative(study_dir, repo),
        "hash_status": hash_info["hash_status"],
        "hash_details": hash_info,
        "reproduce_status": reproduce["reproduce_status"],
        "reproduce_details": reproduce,
        "claim_status": claim["claim_status"],
        "claim_details": claim,
        "has_results_json": (study_dir / "results.json").is_file(),
        "has_runner": runner is not None,
        "has_preregistration": (study_dir / "PREREGISTRATION.md").is_file(),
    }
    if results_error:
        row["results_error_verbatim"] = results_error
    return row


def aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {status: 0 for status in CLAIM_STATUSES}
    hash_counts = {"PASS": 0, "FAIL": 0, "HASH_ABSENT": 0}
    repro_counts = {"PASS": 0, "FAIL": 0, "ERROR": 0, "UNMAPPED": 0, "NOT_APPLICABLE": 0}
    hash_fail_studies: list[str] = []
    repro_fail_studies: list[str] = []
    for row in rows:
        claim = str(row["claim_status"])
        counts[claim] = counts.get(claim, 0) + 1
        hash_status = str(row["hash_status"])
        hash_counts[hash_status] = hash_counts.get(hash_status, 0) + 1
        repro = str(row["reproduce_status"])
        repro_counts[repro] = repro_counts.get(repro, 0) + 1
        if hash_status == "FAIL":
            hash_fail_studies.append(str(row["study"]))
        if repro in {"FAIL", "ERROR"}:
            repro_fail_studies.append(str(row["study"]))
    scored = counts["TREATMENT_WINS"] + counts["BASELINE_MATCHES_OR_BEATS"]
    baseline_n = counts["BASELINE_MATCHES_OR_BEATS"]
    rate: float | None
    low: float | None
    high: float | None
    if scored == 0:
        rate = None
        low = None
        high = None
    else:
        rate = baseline_n / scored
        low, high = wilson_interval(baseline_n, scored)
    hashed_studies = hash_counts["PASS"] + hash_counts["FAIL"]
    h1_software = "PASS" if hash_counts["FAIL"] == 0 and hashed_studies > 0 else "FAIL"
    if hashed_studies == 0:
        h1_software = "FAIL"
    applicable_repro = (
        repro_counts["PASS"]
        + repro_counts["FAIL"]
        + repro_counts["ERROR"]
        + repro_counts["UNMAPPED"]
    )
    if applicable_repro == 0:
        h2_software = "FAIL"
        h2_label = LABEL_INCONCLUSIVE
    elif repro_counts["FAIL"] == 0 and repro_counts["ERROR"] == 0 and repro_counts["UNMAPPED"] == 0:
        h2_software = "PASS"
        h2_label = LABEL_AFFIRM
    elif repro_counts["FAIL"] == 0 and repro_counts["ERROR"] == 0:
        h2_software = "FAIL"
        h2_label = LABEL_INCONCLUSIVE
    else:
        h2_software = "FAIL"
        h2_label = LABEL_NEGATE
    h1_label = LABEL_AFFIRM if h1_software == "PASS" else LABEL_NEGATE
    h3 = h3_label(rate, low, high, scored)
    return {
        "n_studies": len(rows),
        "claim_counts": counts,
        "hash_counts": hash_counts,
        "reproduce_counts": repro_counts,
        "hash_fail_studies": hash_fail_studies,
        "reproduce_fail_studies": repro_fail_studies,
        "n_scored_for_r": scored,
        "n_baseline_matches_or_beats": baseline_n,
        "r": rate,
        "r_wilson_low": low,
        "r_wilson_high": high,
        "h1_software": h1_software,
        "h2_software": h2_software,
        "h1_label": h1_label,
        "h2_label": h2_label,
        "h3_label": h3,
        "h3_threshold": H3_THRESHOLD,
    }


def scan_forbidden_markers(payload: Any) -> list[str]:
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                key_l = str(key).lower()
                for marker in FORBIDDEN_OUTPUT_MARKERS:
                    if marker.replace(" ", "_") in key_l or marker in key_l:
                        found.append(f"key:{key}")
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            text = node.lower()
            for marker in FORBIDDEN_OUTPUT_MARKERS:
                if marker in text:
                    found.append(f"text:{marker}")

    walk(payload)
    return found


def build_ledger(
    repo: Path | None = None,
    *,
    rerun: bool = True,
    fixtures_only: bool = False,
) -> dict[str, Any]:
    root = repo or repo_root_from()
    research_root = root / "research"
    fixtures_root = research_root / "limitations_ledger" / "fixtures"
    if fixtures_only:
        study_dirs = discover_fixture_studies(fixtures_root)
        scan_kind = "fixtures"
    else:
        study_dirs = discover_real_studies(research_root)
        scan_kind = "real_studies"
    rows = [score_study(root, study_dir, rerun=rerun) for study_dir in study_dirs]
    summary = aggregate(rows)
    fixture_rows = [
        score_study(root, study_dir, rerun=False)
        for study_dir in discover_fixture_studies(fixtures_root)
    ]
    controls = evaluate_controls(fixture_rows)
    report: dict[str, Any] = {
        "study_id": STUDY_ID,
        "frozen_on": FROZEN_ON,
        "scan_kind": scan_kind,
        "lattice_law": "HYPOTHESIS_UNDER_TEST",
        "canonical_score_unchanged": "C = O · A^(1/φ) · B^(1/φ²)",
        "scalar_phi_formula": "RETRACTED",
        "general_intelligence": "NOT_ESTABLISHED",
        "consciousness": "NOT_ESTABLISHED",
        "network_calls": False,
        "runtime_import": False,
        "read_only_other_studies": True,
        "rerun_enabled": rerun,
        "default_tolerance": DEFAULT_TOLERANCE,
        "studies": rows,
        "aggregate": summary,
        "controls": controls,
        "protocol_integrity": "PASS" if controls["all_controls_pass"] else "FAIL",
    }
    markers = scan_forbidden_markers(report)
    report["forbidden_marker_hits"] = markers
    if markers:
        report["protocol_integrity"] = "FAIL"
    return report


def evaluate_controls(fixture_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_name = {str(row["study"]): row for row in fixture_rows}
    expected = {
        "positive": {"claim_status": "TREATMENT_WINS", "hash_status": "PASS"},
        "negative": {"claim_status": "BASELINE_MATCHES_OR_BEATS", "hash_status": "PASS"},
        "null": {"claim_status": "BASELINE_MATCHES_OR_BEATS", "hash_status": "PASS"},
        "tamper": {"hash_status": "FAIL"},
    }
    details: dict[str, Any] = {}
    all_pass = True
    for name, want in expected.items():
        row = by_name.get(name)
        if row is None:
            details[name] = {"status": "FAIL", "reason": "fixture missing"}
            all_pass = False
            continue
        mismatches = []
        for key, value in want.items():
            if row.get(key) != value:
                mismatches.append({"field": key, "expected": value, "actual": row.get(key)})
        ok = not mismatches
        details[name] = {"status": "PASS" if ok else "FAIL", "mismatches": mismatches}
        if not ok:
            all_pass = False
    return {
        "all_controls_pass": all_pass,
        "details": details,
        "fixture_studies": [row["study"] for row in fixture_rows],
    }


def render_summary(report: Mapping[str, Any]) -> str:
    agg = report["aggregate"]
    lines = [
        f"study_id: {report['study_id']}",
        "benchmark: chapter_52_limitations_claims_ledger",
        f"protocol_integrity: {report['protocol_integrity']}",
        f"lattice_law: {report['lattice_law']}",
        f"canonical_score_unchanged: {report['canonical_score_unchanged']}",
        f"scalar_phi_formula: {report['scalar_phi_formula']}",
        "general_intelligence: NOT_ESTABLISHED",
        "consciousness: NOT_ESTABLISHED",
        "measurement_only: true",
        "network_calls: false",
        "runtime_import: false",
        "read_only_other_studies: true",
        f"h1_software: {agg['h1_software']}",
        f"h1_label: {agg['h1_label']}",
        f"h2_software: {agg['h2_software']}",
        f"h2_label: {agg['h2_label']}",
        f"h3_label: {agg['h3_label']}",
        f"n_studies: {agg['n_studies']}",
        f"n_scored_for_r: {agg['n_scored_for_r']}",
        f"n_baseline_matches_or_beats: {agg['n_baseline_matches_or_beats']}",
        f"r: {agg['r']}",
        f"r_wilson_low: {agg['r_wilson_low']}",
        f"r_wilson_high: {agg['r_wilson_high']}",
        f"claim_TREATMENT_WINS: {agg['claim_counts']['TREATMENT_WINS']}",
        f"claim_BASELINE_MATCHES_OR_BEATS: {agg['claim_counts']['BASELINE_MATCHES_OR_BEATS']}",
        f"claim_NOT_RUN: {agg['claim_counts']['NOT_RUN']}",
        f"claim_NO_PREREG_BASELINE: {agg['claim_counts']['NO_PREREG_BASELINE']}",
        f"hash_PASS: {agg['hash_counts']['PASS']}",
        f"hash_FAIL: {agg['hash_counts']['FAIL']}",
        f"hash_HASH_ABSENT: {agg['hash_counts']['HASH_ABSENT']}",
        f"reproduce_PASS: {agg['reproduce_counts']['PASS']}",
        f"reproduce_FAIL: {agg['reproduce_counts']['FAIL']}",
        f"reproduce_ERROR: {agg['reproduce_counts']['ERROR']}",
        f"reproduce_UNMAPPED: {agg['reproduce_counts']['UNMAPPED']}",
        f"reproduce_NOT_APPLICABLE: {agg['reproduce_counts']['NOT_APPLICABLE']}",
    ]
    hash_fails = agg["hash_fail_studies"]
    repro_fails = agg["reproduce_fail_studies"]
    lines.append("hash_fail_studies_verbatim: " + (", ".join(hash_fails) if hash_fails else "none"))
    lines.append(
        "reproduce_fail_studies_verbatim: " + (", ".join(repro_fails) if repro_fails else "none")
    )
    for row in report["studies"]:
        prefix = f"study_{row['study']}"
        lines.append(f"{prefix}_hash_status: {row['hash_status']}")
        lines.append(f"{prefix}_reproduce_status: {row['reproduce_status']}")
        lines.append(f"{prefix}_claim_status: {row['claim_status']}")
        details = row.get("claim_details") or {}
        if "treatment_metric" in details:
            lines.append(f"{prefix}_treatment_metric: {details['treatment_metric']}")
            lines.append(f"{prefix}_baseline_name: {details.get('baseline_name')}")
            lines.append(f"{prefix}_baseline_metric: {details.get('baseline_metric')}")
        reason = details.get("reason")
        if reason:
            lines.append(f"{prefix}_claim_reason_verbatim: {reason}")
        repro = row.get("reproduce_details") or {}
        if repro.get("reason") and row["reproduce_status"] in {"FAIL", "ERROR"}:
            lines.append(f"{prefix}_reproduce_reason_verbatim: {repro['reason']}")
            if "stderr_verbatim" in repro:
                lines.append(f"{prefix}_reproduce_stderr_verbatim: {repro['stderr_verbatim']}")
        hash_details = row.get("hash_details") or {}
        if row["hash_status"] == "FAIL":
            lines.append(
                f"{prefix}_hash_details_verbatim: {json.dumps(hash_details, sort_keys=True)}"
            )
    controls = report.get("controls") or {}
    lines.append("controls_all_pass: " + ("PASS" if controls.get("all_controls_pass") else "FAIL"))
    lines.append(
        "This file is a read-only claims ledger over research studies. "
        "It does not establish general intelligence or consciousness."
    )
    return "\n".join(lines) + "\n"


def _refuse_unsafe_output_file(path: Path, repo: Path) -> None:
    if path.is_symlink():
        raise SystemExit(f"refusing to write ledger output through symlink: {path}")
    if not path.exists():
        return
    resolved = path.resolve()
    research_root = repo / "research"
    for study_dir in discover_real_studies(research_root):
        try:
            resolved.relative_to(study_dir.resolve())
        except ValueError:
            continue
        raise SystemExit(f"refusing to write ledger outputs into another study: {resolved}")


def write_outputs(report: Mapping[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    repo = repo_root_from()
    results_path = directory / "results.json"
    summary_path = directory / "SUMMARY.txt"
    _refuse_unsafe_output_file(results_path, repo)
    _refuse_unsafe_output_file(summary_path, repo)
    results_path.write_text(canonical_json(report), encoding="utf-8")
    summary_path.write_text(render_summary(report), encoding="utf-8")
