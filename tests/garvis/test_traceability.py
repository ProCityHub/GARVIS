"""Executable checks for the Genesis X traceability matrix.

These tests turn ``genesis-x/TRACEABILITY.md`` rows into checks that fail
if a traced artefact disappears, a recorded merge SHA is dropped, the
canonical O/A/B role naming regresses, a historical definition is deleted
instead of preserved as superseded/contextual, or a report-only sensor is
quietly converted into a gate. They invent no GX44 requirements: no
``GX-44``/``GX44`` identifier or ``genesis-x/44`` path exists in the
repository, so the matrix records that absence instead.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACEABILITY = ROOT / "genesis-x" / "TRACEABILITY.md"
PRIME_INDEX = ROOT / "docs" / "PRIME_INDEX.md"
SENSOR_WORKFLOW = ROOT / ".github" / "workflows" / "core-quality-observe.yml"

TRACED_PATHS = (
    ".github/workflows/core-quality-observe.yml",
    ".github/core-mypy.ini",
    ".github/core-coverage.ini",
    "src/garvis/evidence_memory_trace.py",
    "src/garvis/article_xix_math.py",
    "src/garvis/article_xix_learning.py",
    "docs/PRIME_INDEX.md",
    "genesis-x/TRACEABILITY.md",
    ".github/CODEOWNERS",
    ".github/ISSUE_TEMPLATE",
    ".github/PULL_REQUEST_TEMPLATE",
)

# Per-document baselines: each SHA must stay in the document recording it.
TRACEABILITY_MERGE_SHAS = ("f64de27", "28a018d", "b3d66c8", "e819599", "e02f5e4")
PRIME_INDEX_MERGE_SHAS = TRACEABILITY_MERGE_SHAS + ("3f69e68",)
CANONICAL_ROLES = ("O = Observer", "A = Actor", "B = Bridge")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_traced_artefacts_exist() -> None:
    missing = [p for p in TRACED_PATHS if not (ROOT / p).exists()]
    assert missing == []


def test_canonical_oab_roles_recorded() -> None:
    for document in (TRACEABILITY, PRIME_INDEX):
        text = _read(document)
        for role in CANONICAL_ROLES:
            assert role in text, (document, role)
    assert "Observer" in _read(SENSOR_WORKFLOW)


def test_historical_definitions_preserved_as_superseded() -> None:
    text = _read(TRACEABILITY)
    assert "superseded" in text.lower()
    assert "total mass" in text
    assert "total volume" in text
    assert "overlap density" in text


def test_recorded_merge_shas_preserved() -> None:
    traceability = _read(TRACEABILITY)
    for sha in TRACEABILITY_MERGE_SHAS:
        assert sha in traceability, sha
    prime_index = _read(PRIME_INDEX)
    for sha in PRIME_INDEX_MERGE_SHAS:
        assert sha in prime_index, sha


def test_gx44_absence_recorded_not_invented() -> None:
    text = _read(TRACEABILITY)
    assert "GX-44" in text
    assert "GX44" in text
    assert not (ROOT / "genesis-x" / "44").exists()


def test_issue96_stays_open_for_falsification() -> None:
    text = _read(TRACEABILITY)
    assert "#96" in text
    assert "open for falsification" in text.lower()


def test_sensors_remain_report_only() -> None:
    workflow = _read(SENSOR_WORKFLOW)
    assert "continue-on-error: false" not in workflow
    for job in ("lint-sensor", "typecheck-sensor", "coverage-sensor"):
        assert f"{job}:" in workflow, job
        block = workflow.split(f"{job}:", 1)[1][:600]
        assert "continue-on-error: true" in block, job


def test_traceability_internal_paths_exist() -> None:
    text = _read(TRACEABILITY)
    candidates = set(re.findall(r"`([A-Za-z0-9_./-]+)`", text))
    checked = [
        c.rstrip("/")
        for c in candidates
        if ("/" in c or c.endswith(".md")) and c.rstrip("/") != "genesis-x/44"
    ]
    missing = [c for c in checked if not (ROOT / c).exists()]
    assert missing == []
