"""GENESIS X / APOLLYON CORE identity — shared with Hypercube Heartbeat reports.

Identity 666 is an engineering verification constant.
OAB is relationship architecture, not an AGI/consciousness score.
φ-performance remains HYPOTHESIS UNDER TEST / NOT_SUPPORTED.
Forbidden retracted lattice: C = (O×A×B)·φ.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _canonical_math():
    """Use the installed Article XIX module, or the sibling source file.

    ``pip install -e .`` inside ``genesis-x`` does not install GARVIS.
    The identity checks still run from this repository by loading
    ``src/garvis/article_xix_math.py`` directly. When that module is already
    imported, this returns the same object.
    """

    loaded = sys.modules.get("garvis.article_xix_math")
    if loaded is not None:
        return loaded
    try:
        import garvis.article_xix_math as math_api
    except ImportError:
        math_api = None
    if math_api is not None:
        return math_api
    path = Path(__file__).resolve().parents[1] / "src" / "garvis" / "article_xix_math.py"
    spec = importlib.util.spec_from_file_location("_genesis_article_xix_math", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_math = _canonical_math()
PHI = _math.PHI
INV_PHI = _math.ALPHA
INV_PHI2 = _math.BETA
lattice_c = _math.lattice_c

CORE = (0.0, 0.6, 1.0, 6, 8, 8, 666, PHI, INV_PHI, INV_PHI2, 1)
MAX_ACTIONS = 666
CORNERS = 8
CAPACITY = 144


def lattice_C(O: float, A: float, B: float) -> float:
    if O <= 0 or A <= 0 or B <= 0:
        raise ValueError("O,A,B must be > 0")
    try:
        return lattice_c(O, A, B)
    except ValueError:
        # Nonfinite values that pass the historical > 0 check stay on that
        # boundary. Positive finite inputs return the canonical product.
        return (O ** 1.0) * (A ** INV_PHI) * (B ** INV_PHI2)


def identity_checks() -> list[dict]:
    primes7 = [2, 3, 5, 7, 11, 13, 17]
    t36 = 36 * 37 / 2
    primes_sq = sum(p * p for p in primes7)
    phi_sum = INV_PHI + INV_PHI2
    c111 = lattice_C(1.0, 1.0, 1.0)
    return [
        {"name": "T_36", "pass": t36 == 666, "value": t36},
        {"name": "sum_first_7_primes_squared", "pass": primes_sq == 666, "value": primes_sq},
        {"name": "phi_identity", "pass": abs(phi_sum - 1.0) < 1e-12, "value": phi_sum},
        {"name": "lattice_OAB_1", "pass": abs(c111 - 1.0) < 1e-12, "value": c111},
        {"name": "six_wall_not_inv_phi", "pass": abs(0.6 - INV_PHI) > 1e-9, "value": 0.6},
    ]


def all_identity_pass() -> bool:
    return all(c["pass"] for c in identity_checks())
