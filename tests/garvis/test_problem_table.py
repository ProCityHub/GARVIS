from pathlib import Path

import pytest

from garvis.article_xix_learning import freeze_math
from garvis.article_xix_math import Measurement
from garvis.meaning_memory import MeaningMemory
from garvis.problem_table import TABLE, diagnose


@pytest.mark.parametrize("label", ["O", "Observer", "Observation", "approved", "5", ""])
@pytest.mark.parametrize(
    "code,number",
    [
        ("MISSING_READING", 2),
        ("MATH_UNRESOLVED", 4),
        ("APPROVAL_REQUIRED", 5),
        ("CONFLICT", 3),
        ("unrecognized", 8),
    ],
)
def test_stop_is_independent_of_word(tmp_path: Path, label: str, code: str, number: int) -> None:
    m = MeaningMemory(tmp_path)
    assert diagnose(m, label, stop_code=code, measured_role="observer").number == number


def test_role_and_history(tmp_path: Path) -> None:
    m = MeaningMemory(tmp_path)
    assert [e.number for e in TABLE] == list(range(1, 9))

    def route(term: str, role: str | None = None) -> int:
        return diagnose(m, term, stop_code="LABEL", measured_role=role).number

    assert route("observation") == 1
    assert route("  ") == 1
    assert route("O") == 6
    assert route("O", "actor") == 3
    assert route("O", "observer") == 7
    for role in ("observer", "actor"):
        w = freeze_math(
            None,
            {
                k: Measurement(
                    1.0, "sensor" if role == k else k, "unit", "synthetic", "2026-01-01T00:00:00Z"
                )
                for k in ("observer", "actor", "bridge")
            },
        )
        row = m.annotate("sensor", role=role, witness=w, verification="VERIFIED", source="fixture")
        before = m.history(row["number"])
        assert route("sensor") == (6 if role == "observer" else 3)
        assert m.history(row["number"]) == before
