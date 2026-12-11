"""One Article XIX product across the former C and phi call sites.

Research ``check_bridge.py`` loads ``article_xix_math.py`` with ``runpy`` so it
does not initialize the agent package. That loader is the same source file;
this module checks it against the installed package instead of giving the
script a second import path.
"""

from __future__ import annotations

import importlib.util
import math
import runpy
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from garvis.article_xix_math import ALPHA, BETA, PHI, Measurement, lattice_c, lattice_law
from garvis.double_slit import ALPHA as SLIT_ALPHA, BETA as SLIT_BETA, PHI as SLIT_PHI
from garvis.heartbeat_kernel import (
    ALPHA as HEART_ALPHA,
    BETA as HEART_BETA,
    PHI as HEART_PHI,
    phi_candidate,
)
from garvis.lattice_body.scoring import score_axes
from hypercube_brain.core import PHI as COHERENCE_PHI, coherence

_REPO = Path(__file__).resolve().parents[2]
_MATH = _REPO / "src" / "garvis" / "article_xix_math.py"
_IDENTITY = _REPO / "genesis-x" / "core_identity.py"


def _measurement(value: float) -> Measurement:
    return Measurement(value, "synthetic fixture", "dimensionless", "unit test", "fixture")


def _load_core_identity():
    spec = importlib.util.spec_from_file_location("genesis_x_core_identity_parity", _IDENTITY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_genesis_brain():
    spec = importlib.util.spec_from_file_location(
        "genesis_x_brain_parity",
        _REPO / "genesis-x" / "brain.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def core_identity():
    return _load_core_identity()


@pytest.fixture(scope="module")
def genesis_brain():
    return _load_genesis_brain()


def test_constants_and_names_are_the_canonical_objects(core_identity) -> None:
    assert HEART_PHI is PHI
    assert HEART_ALPHA is ALPHA
    assert HEART_BETA is BETA
    assert SLIT_PHI is PHI
    assert SLIT_ALPHA is ALPHA
    assert SLIT_BETA is BETA
    assert COHERENCE_PHI is PHI
    assert core_identity.PHI is PHI
    assert core_identity.INV_PHI is ALPHA
    assert core_identity.INV_PHI2 is BETA
    assert abs(0.6 - ALPHA) > 1e-9


def test_research_runpy_loader_matches_the_package() -> None:
    loaded = runpy.run_path(str(_MATH))
    assert loaded["PHI"] == PHI
    assert loaded["ALPHA"] == ALPHA
    assert loaded["BETA"] == BETA
    sample = loaded["Measurement"](
        2,
        "synthetic fixture",
        "dimensionless",
        "unit test",
        "fixture",
    )
    packaged = _measurement(2)
    assert loaded["lattice_law"](sample, sample, sample) == lattice_law(
        packaged,
        packaged,
        packaged,
    )
    assert loaded["lattice_c"](2, 3, 5) == lattice_c(2, 3, 5)


@pytest.mark.parametrize(
    "axes",
    [
        (1.0, 1.0, 1.0),
        (0.2, 0.5, 0.8),
        (0.3, 0.3, 0.3),
        (2.0, 3.0, 5.0),
        (4.0, 4.0, 4.0),
    ],
)
def test_positive_domain_call_sites_match(
    core_identity,
    genesis_brain,
    axes: tuple[float, float, float],
) -> None:
    expected = lattice_c(*axes)
    packaged = tuple(_measurement(value) for value in axes)
    assert lattice_law(*packaged) == expected
    assert phi_candidate(*axes) == expected
    assert core_identity.lattice_C(*axes) == expected
    assert coherence(*axes) == expected
    assert genesis_brain.canonical_lattice_score(*axes) == expected
    assert genesis_brain.PHI is PHI


@pytest.mark.parametrize("direction", [1, -1])
def test_extreme_scales_match_including_issue_156(
    core_identity,
    genesis_brain,
    direction: int,
) -> None:
    axes = tuple(10.0 ** (power * direction) for power in (240, 200, -280))
    expected = lattice_law(*(_measurement(value) for value in axes))
    with localcontext() as context:
        context.prec = 80
        phi = (1 + Decimal(5).sqrt()) / 2
        decimal_value = (
            Decimal(axes[0]) * Decimal(axes[1]) ** (1 / phi) * Decimal(axes[2]) ** (1 / phi**2)
        )
    assert math.isclose(expected, float(decimal_value), rel_tol=1e-12, abs_tol=0.0)
    assert lattice_c(*axes) == expected
    assert phi_candidate(*axes) == expected
    assert core_identity.lattice_C(*axes) == expected
    assert coherence(*axes) == expected
    assert genesis_brain.canonical_lattice_score(*axes) == expected


def test_nonpositive_and_nonfinite_are_undefined(core_identity, genesis_brain) -> None:
    undefined_inputs = (
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (float("nan"), 1.0, 1.0),
        (float("inf"), 1.0, 1.0),
        (1.0, float("-inf"), 1.0),
        (None, 1.0, 1.0),
    )
    for axes in undefined_inputs:
        assert phi_candidate(*axes) is None
        assert coherence(*axes) is None
        assert genesis_brain.canonical_lattice_score(*axes) is None
    with pytest.raises(ValueError):
        lattice_c(0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="O,A,B must be > 0"):
        core_identity.lattice_C(0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        core_identity.lattice_C(float("nan"), 1.0, 1.0)

    # The journal heuristic still zeros stabilized_c below 0.3. Article XIX
    # positive-domain C stays undefined for a real zero and is not an epsilon.
    undefined = score_axes(0.0, 1.0, 1.0)
    assert undefined.c == 0.0
    assert undefined.stabilized_c == 0.0
    assert undefined.raw_o == 0.0
    assert undefined.positive_domain_c is None
    assert undefined.positive_domain_c_status == "undefined"
    assert undefined.state == "FRAGMENTED"
    assert undefined.integrated is False

    tiny = score_axes(1e-12, 1.0, 1.0)
    assert tiny.c == lattice_c(1e-12, 1.0, 1.0)
    assert tiny.positive_domain_c == tiny.c
    assert tiny.positive_domain_c_status == "defined"
    assert tiny.stabilized_c == 0.0
    assert tiny.c is not None
    assert 0.0 < tiny.c < 1e-6
    assert tiny.state == "FRAGMENTED"


def test_standalone_loaders_do_not_import_the_agent_package() -> None:
    script = r"""
import importlib.util
import sys
from pathlib import Path

repo = Path(sys.argv[1])
assert "garvis" not in sys.modules

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

brain = load("standalone_brain", repo / "genesis-x" / "brain.py")
core = load("standalone_hypercube_core", repo / "src" / "hypercube_brain" / "core.py")
math_mod = load("standalone_math", repo / "src" / "garvis" / "article_xix_math.py")
assert "garvis" not in sys.modules
assert "agents" not in sys.modules
sample = (2.0, 3.0, 5.0)
expected = math_mod.lattice_c(*sample)
assert brain.canonical_lattice_score(*sample) == expected
assert core.coherence(*sample) == expected
assert brain.canonical_lattice_score(0.0, 1.0, 1.0) is None
assert brain.canonical_lattice_score(-1.0, 1.0, 1.0) is None
assert brain.canonical_lattice_score(float("nan"), 1.0, 1.0) is None
assert core.coherence(0.0, 1.0, 1.0) is None
assert core.coherence(float("inf"), 1.0, 1.0) is None
assert core.coherence(None, 1.0, 1.0) is None
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(_REPO)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
