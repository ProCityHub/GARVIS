"""Regression checks for GARVIS evidence integrity replacement (PR #170).
Uses an isolated temporary ledger. No network, runtime memory, or PR writes.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ADAPTER = Path(__file__).resolve().parents[2] / "ci-fix-bot" / "garvis_brain_adapter.py"
spec = importlib.util.spec_from_file_location("garvis_brain_adapter_tested", ADAPTER)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
BrainAdapter = module.BrainAdapter


def ledger_path(tmp_path):
    return tmp_path / ".garvis" / "brain-ledger.json"


def load_record(tmp_path):
    return json.loads(ledger_path(tmp_path).read_text())


def save_record(tmp_path, data):
    ledger_path(tmp_path).write_text(json.dumps(data))


def committed_cycle(tmp_path):
    brain = BrainAdapter(agent_name="test", repo_path=tmp_path)
    brain.predict("case", 1.0, 0.9)
    result = brain.observe("case", 0.0, phase=0.0)
    assert result.verdict == "FALSIFIED"
    return load_record(tmp_path)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), True, "0"])
def test_invalid_phase_fails_without_consuming_prediction(tmp_path, invalid):
    brain = BrainAdapter("test", tmp_path)
    brain.predict("case", 0.5, 0.8)
    before = ledger_path(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="phase"):
        brain.observe("case", 0.4, phase=invalid)
    assert ledger_path(tmp_path).read_bytes() == before


def test_missing_prediction_rejected(tmp_path):
    brain = BrainAdapter("test", tmp_path)
    with pytest.raises(ValueError, match="NO_RESONANT_ESTIMATE"):
        brain.observe("case", 0.0)


def test_duplicate_frozen_prediction_rejected(tmp_path):
    brain = BrainAdapter("test", tmp_path)
    brain.predict("case", 0.5, 0.8)
    with pytest.raises(ValueError, match="already exists"):
        brain.predict("case", 0.2, 0.8)


def test_completed_prediction_cannot_be_rewritten(tmp_path):
    committed_cycle(tmp_path)
    with pytest.raises(ValueError, match="already completed"):
        BrainAdapter("test", tmp_path).predict("case", 1.0, 0.9)


@pytest.mark.parametrize("tamper", [
    lambda r: r["agents"]["test"]["observations"][0]["frozen_prediction"].pop("predicted"),
    lambda r: r["agents"]["test"]["observations"][0]["raw_observation"].pop("observed"),
    lambda r: r["agents"]["test"]["observations"][0].update(prediction_error=0.0),
    lambda r: r["agents"]["test"]["observations"][0].update(verdict="CONFIRMED"),
    lambda r: r["agents"]["test"]["observations"][0]["raw_observation"].update(phase="bad"),
    lambda r: r["agents"]["test"]["observations"][0]["raw_observation"].update(timestamp=0),
    lambda r: r["agents"]["test"].update(falsified=0),
])
def test_tampered_historical_evidence_fails_closed(tmp_path, tamper):
    record = committed_cycle(tmp_path)
    tamper(record)
    save_record(tmp_path, record)
    original = ledger_path(tmp_path).read_bytes()
    with pytest.raises(RuntimeError, match="original preserved"):
        BrainAdapter("test", tmp_path)
    assert ledger_path(tmp_path).read_bytes() == original


def test_verified_falsification_preserves_distinct_evidence(tmp_path):
    record = committed_cycle(tmp_path)
    entry = record["agents"]["test"]["observations"][0]
    assert entry["frozen_prediction"]["predicted"] == 1.0
    assert entry["raw_observation"]["observed"] == 0.0
    assert entry["prediction_error"] == -1.0
    assert record["total_falsified"] == 1


def test_unresolved_intent_blocks_further_changes(tmp_path):
    brain = BrainAdapter("test", tmp_path)
    brain.predict("case", 0.5, 0.8)
    pending = ledger_path(tmp_path).with_suffix(".pending")
    pending.write_text('{"state":"UNRESOLVED"}')
    with pytest.raises(RuntimeError, match="reconciliation required"):
        brain.observe("case", 0.3)
