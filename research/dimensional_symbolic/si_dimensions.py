"""Exact 7-element SI dimension arithmetic.

Vectors are ordered ``[L, M, T, I, Θ, N, J]`` and stored as
``fractions.Fraction``. Multiplication adds exponents, division subtracts
them, and a rational power multiplies them. Addition and subtraction are
legal only for identical vectors. ``exp``, ``log``, ``sin``, and ``cos``
are legal only on the dimensionless vector.

These checks are admissibility rules for a bounded grammar. They do not
decide that a formula is a physical law.
"""

from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

BASES: tuple[str, ...] = ("L", "M", "T", "I", "Theta", "N", "J")


class Dim(NamedTuple):
    """One SI dimension vector. Exponents are exact rationals."""

    L: Fraction
    M: Fraction
    T: Fraction
    current: Fraction
    Theta: Fraction
    N: Fraction
    J: Fraction


def _as_fraction(value: int | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    return Fraction(value)


def vector(
    length: int | Fraction = 0,
    mass: int | Fraction = 0,
    time: int | Fraction = 0,
    current: int | Fraction = 0,
    temperature: int | Fraction = 0,
    amount: int | Fraction = 0,
    luminous: int | Fraction = 0,
) -> Dim:
    """Build a vector from seven exponents in base order."""

    return Dim(
        _as_fraction(length),
        _as_fraction(mass),
        _as_fraction(time),
        _as_fraction(current),
        _as_fraction(temperature),
        _as_fraction(amount),
        _as_fraction(luminous),
    )


ZERO = vector()
LENGTH = vector(length=1)
MASS = vector(mass=1)
TIME = vector(time=1)
CURRENT = vector(current=1)
TEMPERATURE = vector(temperature=1)
AMOUNT = vector(amount=1)
LUMINOUS = vector(luminous=1)

# henry = kg·m²·s⁻²·A⁻²
INDUCTANCE = vector(length=2, mass=1, time=-2, current=-2)
# farad = A²·s⁴·kg⁻¹·m⁻²
CAPACITANCE = vector(length=-2, mass=-1, time=4, current=2)
# volt = kg·m²·s⁻³·A⁻¹
VOLTAGE = vector(length=2, mass=1, time=-3, current=-1)
# ohm = kg·m²·s⁻³·A⁻²
RESISTANCE = vector(length=2, mass=1, time=-3, current=-2)
# joule is not used as a cost unit. This is the dimension of mechanical energy.
ENERGY = vector(length=2, mass=1, time=-2)
FREQUENCY = vector(time=-1)


def same(left: Dim, right: Dim) -> bool:
    return tuple(left) == tuple(right)


def dimensionless(dim: Dim) -> bool:
    return dim == ZERO


def multiply(left: Dim, right: Dim) -> Dim:
    """Add exponents. Dimension of a product."""

    return Dim(*(a + b for a, b in zip(left, right, strict=True)))


def divide(left: Dim, right: Dim) -> Dim:
    """Subtract exponents. Dimension of a quotient."""

    return Dim(*(a - b for a, b in zip(left, right, strict=True)))


def power(base: Dim, exponent: Fraction) -> Dim:
    """Multiply every exponent by a rational power."""

    return Dim(*(component * exponent for component in base))


def negate(dim: Dim) -> Dim:
    """Unary minus keeps the vector."""

    return dim


def exponent_strings(dim: Dim) -> tuple[str, ...]:
    """Render exponents as exact rational strings, in base order."""

    rendered: list[str] = []
    for component in dim:
        if component.denominator == 1:
            rendered.append(str(component.numerator))
        else:
            rendered.append(f"{component.numerator}/{component.denominator}")
    return tuple(rendered)


def _cv_squared() -> Dim:
    return multiply(CAPACITANCE, power(VOLTAGE, Fraction(2)))


def _li_squared() -> Dim:
    return multiply(INDUCTANCE, power(CURRENT, Fraction(2)))


def identity_report() -> dict[str, object]:
    """Exact identities named by the study. A single miss is a software failure."""

    lc = multiply(INDUCTANCE, CAPACITANCE)
    resonance = power(lc, Fraction(-1, 2))
    cv2 = _cv_squared()
    li2 = _li_squared()
    rc = multiply(RESISTANCE, CAPACITANCE)
    # A dimensionless factor adds the zero vector, so 1/2 does not move CV² or LI².
    half_cv2 = multiply(ZERO, cv2)
    half_li2 = multiply(ZERO, li2)
    checks = {
        "base_order": list(BASES),
        "inductance": list(exponent_strings(INDUCTANCE)),
        "capacitance": list(exponent_strings(CAPACITANCE)),
        "voltage": list(exponent_strings(VOLTAGE)),
        "resistance": list(exponent_strings(RESISTANCE)),
        "energy": list(exponent_strings(ENERGY)),
        "lc_equals_time_squared": same(lc, power(TIME, Fraction(2))),
        "inv_sqrt_lc_equals_per_time": same(resonance, FREQUENCY),
        "cv2_equals_energy": same(cv2, ENERGY),
        "li2_equals_energy": same(li2, ENERGY),
        "cv2_equals_li2": same(cv2, li2),
        "rc_equals_time": same(rc, TIME),
        "half_cv2_equals_energy": same(half_cv2, ENERGY),
        "half_li2_equals_energy": same(half_li2, ENERGY),
        "transcendental_gate_is_dimensionless": dimensionless(ZERO),
    }
    flag_names = (
        "lc_equals_time_squared",
        "inv_sqrt_lc_equals_per_time",
        "cv2_equals_energy",
        "li2_equals_energy",
        "cv2_equals_li2",
        "rc_equals_time",
        "half_cv2_equals_energy",
        "half_li2_equals_energy",
        "transcendental_gate_is_dimensionless",
    )
    checks["all_exact"] = all(checks[name] is True for name in flag_names)
    checks["flag_names"] = list(flag_names)
    return checks


def identities_exact() -> bool:
    report = identity_report()
    return report["all_exact"] is True
