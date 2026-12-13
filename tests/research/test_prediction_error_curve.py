"""Deterministic tests for the prediction-error curve harness."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from typing import Any, TypedDict

import pytest

from research.prediction_error_curve.analysis import (
    BENCHMARK_N,
    N_PERMUTATIONS,
    OUTCOME_AFFIRMED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_NEGATIVE,
    absolute_error,
    baseline_predictions,
    bootstrap_slope_ci,
    exclusion_counts,
    h1_outcome,
    leakage_check,
    mae,
    negative_trend,
    rmse,
    skill_score,
    spearman_rho,
    theil_sen_slope,
)
from research.prediction_error_curve.extract import iter_observations, open_filer
from research.prediction_error_curve.run_curve import (
    HASHED_FILES,
    render_report,
    run,
    verify_sha256sums,
)
from research.prediction_error_curve.simulate import (
    SIGMA0,
    synthetic_stream,
    write_episodes,
)

_REPO = Path(__file__).resolve().parents[2]
_HARNESS = _REPO / "research" / "prediction_error_curve"


def test_undefined_residual_is_held_and_not_zero() -> None:
    assert absolute_error(None, 1.0) is None
    assert absolute_error(1.0, None) is None
    assert absolute_error(float("nan"), 1.0) is None
    assert absolute_error(0.0, 1.0) == 1.0
    held = mae([None, None])
    assert held is None
    assert held != 0.0
    assert rmse([None]) is None
    assert rmse([None]) != 0.0
    # A null beside a real residual does not pull the mean toward zero.
    assert mae([None, 1.0]) == pytest.approx(1.0)
    assert skill_score(None, 1.0) is None
    assert skill_score(0.2, 0.0) is None
    assert skill_score(0.2, None) is None
    assert skill_score(0.25, 1.0) == pytest.approx(0.75)


def test_theil_sen_spearman_and_baselines() -> None:
    assert theil_sen_slope([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert theil_sen_slope([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert theil_sen_slope([1], [1]) is None
    assert spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman_rho([1, 1, 1], [1, 2, 3]) is None
    baselines = baseline_predictions([2.0, 4.0, 6.0])
    assert baselines["persistence"] == [None, 2.0, 4.0]
    assert baselines["running_mean"] == [None, 2.0, 3.0]
    assert baselines["constant"] == [2.0, 2.0, 2.0]
    assert baseline_predictions([]) == {
        "persistence": [],
        "running_mean": [],
        "constant": [],
    }


def test_permutation_and_bootstrap_are_seeded() -> None:
    times = list(range(1, 13))
    decreasing = [1.0 / math.sqrt(t) for t in times]
    first = negative_trend(times, decreasing, n_perm=400, seed=11, exact=True)
    second = negative_trend(times, decreasing, n_perm=400, seed=11, exact=True)
    early = negative_trend(times, decreasing, n_perm=400, seed=11, exact=False)
    assert first == second
    assert first["rejects"] is True
    assert first["slope"] < 0.0
    assert first["p_value"] < 0.05
    assert early["rejects"] is True
    flat = negative_trend(times, [1.0] * len(times), n_perm=200, seed=3, exact=True)
    assert flat["slope"] == pytest.approx(0.0)
    assert flat["rejects"] is False
    interval = bootstrap_slope_ci(times, decreasing, n_resamples=200, seed=9)
    assert interval == bootstrap_slope_ci(times, decreasing, n_resamples=200, seed=9)
    assert interval["ci_low"] < interval["ci_high"]
    assert N_PERMUTATIONS == 10_000


def test_h1_gate_and_leakage_flag() -> None:
    rejecting = {"rejects": True}
    passing = {axis: rejecting for axis in ("C", "O", "A", "B")}
    assert h1_outcome(passing, n_scored=80, minimum_n=64) == OUTCOME_AFFIRMED
    assert h1_outcome(passing, n_scored=10, minimum_n=64) == OUTCOME_INSUFFICIENT
    failing = dict(passing)
    failing["A"] = {"rejects": False}
    assert h1_outcome(failing, n_scored=80, minimum_n=64) == OUTCOME_NEGATIVE
    copied = leakage_check([0.0, 0.0, 0.0], saw_raw_post=True)
    assert copied["mae"] == 0.0
    assert copied["leaky"] is True
    noisy = leakage_check([0.2, 0.4], saw_raw_post=True)
    assert noisy["leaky"] is False
    hidden = leakage_check([None, None], saw_raw_post=True)
    assert hidden["mae"] is None
    assert hidden["mae"] != 0.0
    assert hidden["leaky"] is False
    assert exclusion_counts([None, "undefined_c", "stale", "undefined_c"])["undefined_c"] == 2


def test_exclusions_are_counted_and_lanes_stay_separate(tmp_path: Path) -> None:
    draws = synthetic_stream(5, learning=False, seed=19)
    write_episodes(tmp_path, draws, cycle_prefix="ep", model_only=1)
    _tamper_chain(tmp_path, "ep-0002")
    _tamper_body(tmp_path, "ep-0003")
    _tamper_previous(tmp_path, "ep-0004")
    _drop_predict_reference(tmp_path, "ep-0005")
    _file_undefined(tmp_path, "bad-c")
    _file_partial(tmp_path, "partial")
    _file_without_post(tmp_path, "mid")
    before = _tree_digest(tmp_path)
    observations = list(iter_observations(open_filer(tmp_path)))
    after = _tree_digest(tmp_path)
    assert before == after
    counts = exclusion_counts([row.exclusion_reason for row in observations])
    assert counts["broken_chain"] == 1
    assert counts["replayed"] == 1
    assert counts["stale"] == 1
    assert counts["missing_frozen_predict"] == 2
    assert counts["undefined_c"] == 1
    assert counts["incomplete"] == 1
    held = next(row for row in observations if row.exclusion_reason == "undefined_c")
    assert held.as_tuple()[1] is None
    assert held.as_tuple()[2] is None
    assert held.measured is None
    empirical = [
        row for row in observations if row.lane == "EMPIRICAL" and row.exclusion_reason is None
    ]
    model_only = [row for row in observations if row.lane == "MODEL_ONLY"]
    assert len(empirical) == 1
    assert len(model_only) == 1
    assert empirical[0].predict_frozen_before_act is True
    assert model_only[0].measured is None
    assert {row.t for row in empirical}.isdisjoint({row.t for row in model_only})
    assert SIGMA0 == pytest.approx(0.05)
    assert BENCHMARK_N == 80


def test_preregistration_locks_rules_and_src_does_not_import_harness() -> None:
    text = (_HARNESS / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "SUPPORTED" not in text
    assert "NOT_SUPPORTED" not in text
    assert "HYPOTHESIS_UNDER_TEST" in text
    assert "RETRACTED" in text
    assert "26121301" in text
    assert "INSUFFICIENT_N" in text
    assert "0.05" in text
    for path in (_REPO / "src").rglob("*"):
        if path.suffix.lower() not in {".py", ".ts", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        assert "prediction_error_curve" not in source
    analysis = ast.parse((_HARNESS / "analysis.py").read_text(encoding="utf-8"))
    extract_source = (_HARNESS / "extract.py").read_text(encoding="utf-8")
    assert "assess_records" in extract_source
    assert "EpisodeFiler" in extract_source
    assert "def chain_digest" not in extract_source
    for node in ast.walk(analysis):
        imported = ""
        if isinstance(node, ast.Import):
            imported = " ".join(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported = node.module or ""
        else:
            continue
        assert "garvis" not in imported
        assert "filer" not in imported


def test_seeded_run_is_byte_identical_and_read_only(tmp_path: Path) -> None:
    draws = synthetic_stream(1, learning=False, seed=23)
    write_episodes(tmp_path, draws, cycle_prefix="keep", model_only=0)
    _file_undefined(tmp_path, "held-c")
    before = _tree_digest(tmp_path)
    verify_sha256sums()
    first = run(tmp_path)
    midway = _tree_digest(tmp_path)
    second = run(tmp_path)
    after = _tree_digest(tmp_path)
    assert before == midway == after
    rendered = render_report(first)
    assert render_report(second) == rendered
    assert json.loads(rendered) == first
    assert first["harness_status"] == "VALID"
    assert first["pooled"] is False
    assert first["epistemic_status"]["lattice_law"] == "HYPOTHESIS_UNDER_TEST"
    assert first["epistemic_status"]["scalar_phi_formula"] == "RETRACTED"
    assert first["epistemic_status"]["consciousness"] == "NOT_ESTABLISHED"
    assert first["epistemic_status"]["general_intelligence"] == "NOT_ESTABLISHED"
    assert first["epistemic_status"]["prediction_error_claim"] == "not_made"
    h3 = first["h3"]
    assert h3["positive_control"]["h1"] == OUTCOME_AFFIRMED
    assert h3["positive_control"]["extract_matches_generator"] is True
    assert h3["positive_control"]["predict_frozen_before_act"] is True
    assert h3["positive_control"]["saw_raw_post"] is False
    assert h3["positive_control"]["pooled"] is False
    assert h3["positive_control"]["n_model_only"] == 2
    assert h3["positive_control"]["n_empirical"] == BENCHMARK_N
    assert h3["leakage_control"]["leaky"] is True
    assert h3["leakage_control"]["mae"] == 0.0
    assert h3["leakage_control"]["predict_frozen_before_act"] is True
    minimum_n = h3["minimum_n"]
    assert isinstance(minimum_n, int)
    assert minimum_n <= BENCHMARK_N
    assert h3["power_at_minimum_n"] >= 0.80
    assert h3["power_at_benchmark_n"] >= 0.80
    assert h3["false_positive_rate_at_benchmark_n"] <= 0.05
    assert h3["false_positive_rate_at_minimum_n"] <= 0.05
    recorded = first["recorded_episodes"]
    assert recorded["evaluated"] is True
    assert recorded["withheld"] is False
    assert recorded["pooled"] is False
    assert recorded["h1"] == OUTCOME_INSUFFICIENT
    assert recorded["h2"] == OUTCOME_INSUFFICIENT
    assert recorded["n_empirical_scored"] == 1
    assert recorded["n_empirical_scored"] < minimum_n
    assert recorded["exclusion_counts"]["undefined_c"] == 1
    assert set(HASHED_FILES) == {
        "PREREGISTRATION.md",
        "__init__.py",
        "extract.py",
        "analysis.py",
        "simulate.py",
        "run_curve.py",
    }


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


class _Provenance(TypedDict):
    producing_component: str
    source: str
    source_time: str
    units: str


def _provenance() -> _Provenance:
    return {
        "producing_component": "unit-test",
        "source": "unit-test",
        "source_time": "unit-test",
        "units": "dimensionless",
    }


def _file_undefined(root: Path, cycle_id: str) -> None:
    from garvis.episodes.filer import EpisodeFiler

    filer = EpisodeFiler(root)
    common = _provenance()
    filer.append_raw_pre(cycle_id, body={"kind": "undefined"}, **common)
    filer.append_predict(
        cycle_id,
        body={
            "article_xix_scope": "MEASUREMENT",
            "article_xix_learning": {
                "measurements": {
                    "observer": {"value": 2},
                    "actor": {"value": 3},
                    "bridge": {"value": 5},
                },
                "coherence": 1.5,
            },
        },
        **common,
    )
    filer.append_act(cycle_id, body={"kind": "undefined"}, **common)
    filer.append_raw_post(
        cycle_id,
        body={"measured_observation": {"raw_o": 0, "raw_a": 3, "raw_b": 5}},
        **common,
    )
    filer.append_diff(cycle_id, body={"kind": "undefined"}, **common)
    filer.append_verify(cycle_id, outcome="AMBIGUOUS", body={"kind": "undefined"}, **common)
    filer.append_learn(
        cycle_id,
        previous=1.0,
        coherence=None,
        claim=None,
        memory_ref="unit-test",
        hold_reason="undefined c",
        **common,
    )


def _file_partial(root: Path, cycle_id: str) -> None:
    from garvis.episodes.filer import EpisodeFiler

    filer = EpisodeFiler(root)
    filer.append_raw_pre(
        cycle_id,
        body={"kind": "partial"},
        producing_component="unit-test",
        source="unit-test",
        source_time="unit-test",
        units="dimensionless",
    )


def _file_without_post(root: Path, cycle_id: str) -> None:
    from garvis.episodes.filer import EpisodeFiler

    filer = EpisodeFiler(root)
    common = _provenance()
    filer.append_raw_pre(cycle_id, body={"kind": "mid"}, **common)
    filer.append_predict(
        cycle_id,
        body={
            "article_xix_scope": "MEASUREMENT",
            "article_xix_learning": {
                "measurements": {
                    "observer": {"value": 2},
                    "actor": {"value": 3},
                    "bridge": {"value": 5},
                },
                "coherence": 1.5,
            },
        },
        **common,
    )
    filer.append_act(cycle_id, body={"kind": "mid"}, **common)


def _rewrite_record(path: Path, mutate: Any) -> None:
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    mutate(record)
    path.write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _tamper_chain(root: Path, cycle_id: str) -> None:
    def mutate(record: dict[str, Any]) -> None:
        record["chain_sha256"] = "0" * 64

    _rewrite_record(root / cycle_id / "ACT.jsonl", mutate)


def _tamper_body(root: Path, cycle_id: str) -> None:
    def mutate(record: dict[str, Any]) -> None:
        body = record["body"]
        assert isinstance(body, dict)
        body["kind"] = "tampered"

    _rewrite_record(root / cycle_id / "RAW_PRE.jsonl", mutate)


def _tamper_previous(root: Path, cycle_id: str) -> None:
    def mutate(record: dict[str, Any]) -> None:
        record["prev_sha256"] = "ab" * 32

    _rewrite_record(root / cycle_id / "PREDICT.jsonl", mutate)


def _drop_predict_reference(root: Path, cycle_id: str) -> None:
    """Remove the frozen-predict citation. It lives beside the body, so the body hash stays."""

    path = root / cycle_id / "ACT.jsonl"
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    references = record.get("references")
    assert isinstance(references, list)
    record["references"] = [
        item
        for item in references
        if not str(item).startswith("predict_sha256:") and not str(item).startswith("predict:")
    ]
    path.write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
