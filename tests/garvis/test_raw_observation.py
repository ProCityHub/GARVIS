"""Raw inputs and phase stay beside scalar C."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from garvis.lattice_body import LatticeCycleInput, run_lattice_cycle
from garvis.lattice_body.scoring import score_axes
from garvis.raw_observation import raw_observation


def test_opposite_phase_with_the_same_axes_stays_in_the_record() -> None:
    bright = score_axes(2, 2, 2, phase=0.0, units="dimensionless")
    dark = score_axes(2, 2, 2, phase=math.pi, units="dimensionless")
    assert bright.positive_domain_c == pytest.approx(4)
    assert dark.positive_domain_c == pytest.approx(bright.positive_domain_c)
    assert bright.c == pytest.approx(dark.c)
    stored = [bright.as_dict(), dark.as_dict()]
    assert stored[0]["raw_o"] == stored[1]["raw_o"] == 2
    assert stored[0]["raw_a"] == stored[1]["raw_a"]
    assert stored[0]["raw_b"] == stored[1]["raw_b"]
    assert stored[0]["positive_domain_c"] == pytest.approx(stored[1]["positive_domain_c"])
    assert stored[0]["phase"] != stored[1]["phase"]
    assert json.dumps(stored[0], sort_keys=True) != json.dumps(stored[1], sort_keys=True)


def test_zero_signed_missing_and_nonfinite_leave_c_undefined() -> None:
    zero = score_axes(0.0, 1.0, 1.0)
    assert zero.raw_o == 0.0
    assert zero.positive_domain_c is None
    assert zero.positive_domain_c_status == "undefined"
    assert zero.c == 0

    signed = score_axes(1.0, -0.25, 2.0, units="sensor")
    assert signed.raw_a == -0.25
    assert signed.raw_b == 2.0
    assert signed.a == 0.0
    assert signed.positive_domain_c is None

    missing = score_axes(None, 1.0, 1.0)
    assert missing.raw_o is None
    assert missing.positive_domain_c is None

    not_a_number = score_axes(float("nan"), 1.0, 1.0)
    assert not_a_number.raw_o == "nan"
    assert not_a_number.positive_domain_c is None

    negative_infinity = score_axes(1.0, float("-inf"), 1.0)
    assert negative_infinity.raw_a == "-inf"
    assert negative_infinity.positive_domain_c is None

    signed_zero = raw_observation(
        -0.0,
        1.0,
        1.0,
        source="sensor",
        source_time=None,
        units="sensor",
    )
    assert signed_zero["raw_o"] == "-0"
    assert signed_zero["source_time"] == "unavailable"
    assert signed_zero["positive_domain_c_status"] == "undefined"


def test_lattice_digest_stores_raw_axes_and_phase(tmp_path: Path) -> None:
    result = run_lattice_cycle(
        LatticeCycleInput(
            task="Read the fixture lattice note and record it.",
            output_dir=tmp_path / "out",
            workspace=tmp_path,
            phase=-1.25,
            phase_unit="radian",
        )
    )
    assert result.scores["phase"] == -1.25
    assert result.scores["raw_o"] == result.scores["o"]
    digest = (Path(result.output_dir) / "lattice-digest.md").read_text(encoding="utf-8")
    payload_path = Path(result.output_dir) / "lattice-digest.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert "raw O:" in digest
    assert "phase: -1.25" in digest
    assert "journal positive-domain C:" in digest
    assert payload["scores"]["phase"] == -1.25
    assert "raw_o" in payload["scores"]
