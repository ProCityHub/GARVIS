"""Synthetic checks for the double-slit phase resolver. Not an optical result."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from garvis.double_slit import ALPHA, BETA, demo, resolve

VISIBILITY = 2 * math.sqrt(ALPHA * BETA)
DARK_FRINGE = (math.sqrt(ALPHA) - math.sqrt(BETA)) ** 2


def _pattern(phase_degrees: float) -> list[float]:
    return [
        abs(math.sqrt(ALPHA) + math.sqrt(BETA) * complex(math.cos(angle), math.sin(angle))) ** 2
        for angle in (math.radians(phase_degrees + step) for step in (0, 90, 180, 270))
    ]


def test_coherent_visibility_and_dark_fringe() -> None:
    assert ALPHA + BETA == pytest.approx(1)
    assert VISIBILITY == pytest.approx(0.971737, abs=5e-7)
    assert DARK_FRINGE == pytest.approx(0.028263, abs=5e-7)
    assert DARK_FRINGE == pytest.approx(1 - VISIBILITY)
    dark = _pattern(180)
    assert min(dark) == pytest.approx(DARK_FRINGE)
    resolved = resolve(dark)
    assert resolved["status"] == "RESOLVED"
    assert resolved["visibility"] == pytest.approx(VISIBILITY)
    assert resolved["phase_degrees"] == pytest.approx(180)


def test_published_readings_and_equal_intensities() -> None:
    resolved = resolve([15, 10, 5, 10])
    assert resolved["status"] == "RESOLVED"
    assert resolved["phase_degrees"] == pytest.approx(0)
    assert resolved["visibility"] == pytest.approx(0.5)

    equal = resolve([10, 10, 10, 10])
    assert equal["status"] == "PHASE_UNDEFINED"
    assert equal.get("phase_degrees") is None
    assert equal["visibility"] == pytest.approx(0)

    assert resolve([0, 0, 0, 0])["status"] == "NO_SIGNAL"


def test_atan2_sign_convention() -> None:
    first = resolve([3, 1, 1, 3])
    expected = math.degrees(math.atan2(3 - 1, 3 - 1)) % 360
    assert first["status"] == "RESOLVED"
    assert first["phase_degrees"] == pytest.approx(expected)
    assert expected == pytest.approx(45)

    second = resolve([3, 3, 1, 1])
    expected = math.degrees(math.atan2(1 - 3, 3 - 1)) % 360
    assert second["phase_degrees"] == pytest.approx(expected)
    assert expected == pytest.approx(315)


def _angle_mismatch(actual: object, expected: float) -> float:
    assert isinstance(actual, float)
    return abs((actual - expected + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("phase", [0, 30, 90, 180, 270, 359])
def test_phase_round_trip(phase: int) -> None:
    resolved = resolve(_pattern(phase))
    assert resolved["status"] == "RESOLVED"
    assert resolved["visibility"] == pytest.approx(VISIBILITY)
    assert _angle_mismatch(resolved["phase_degrees"], float(phase)) < 1e-8


def test_demo_controls_pass(tmp_path: Path) -> None:
    assert demo(tmp_path / "demo") is True


@pytest.mark.parametrize("tolerance", [math.nan, math.inf, -math.inf, -1, True])
def test_invalid_tolerance_cannot_produce_phase(tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        resolve([1, 1, 1, 1], tolerance=tolerance)


def test_boolean_intensity_is_invalid() -> None:
    with pytest.raises(ValueError, match="intensities"):
        resolve([True, 0, 0, 1])
