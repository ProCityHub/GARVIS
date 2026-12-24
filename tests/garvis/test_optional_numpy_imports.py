"""Optional numpy imports must not crash a zero-dependency GARVIS install."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from math import sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_BLOCK_NUMPY = """
import sys

class _BlockNumpy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("No module named 'numpy'")
        return None

sys.meta_path.insert(0, _BlockNumpy())
for name in list(sys.modules):
    if name == "numpy" or name.startswith("numpy."):
        del sys.modules[name]
"""


def _run(code: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    environment.pop("PYTHONHOME", None)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )


def test_modules_import_cleanly_when_numpy_is_unavailable() -> None:
    result = _run(
        _BLOCK_NUMPY
        + """
import golden_ratio_optimization
import garvis.facebook_integration as facebook_integration

assert golden_ratio_optimization.np is None
assert facebook_integration.np is None
print("OPTIONAL_NUMPY_IMPORT_OK")
"""
    )
    assert result.returncode == 0, result.stderr
    assert "OPTIONAL_NUMPY_IMPORT_OK" in result.stdout


def test_numpy_requiring_functions_raise_clear_importerror_without_numpy() -> None:
    result = _run(
        _BLOCK_NUMPY
        + """
import golden_ratio_optimization
import garvis.facebook_integration as facebook_integration

phi_ai = golden_ratio_optimization.PhiResonanceAI()
params = phi_ai.get_golden_parameters()
assert params["phi"] > 1.6

try:
    phi_ai.golden_gradient_step([0.1, -0.05, 0.02])
except ImportError as exc:
    message = str(exc)
    assert "numpy" in message
    assert "pip install numpy" in message
else:
    raise AssertionError("golden_gradient_step should require numpy")

try:
    facebook_integration.QuantumSocialAnalyzer()
except ImportError as exc:
    message = str(exc)
    assert "numpy" in message
    assert "pip install numpy" in message
else:
    raise AssertionError("QuantumSocialAnalyzer should require numpy")

from datetime import datetime
signature = facebook_integration.QuantumSocialAnalyzer.generate_quantum_signature(
    "hello", datetime(2026, 12, 24)
)
assert signature.startswith("Q")

print("OPTIONAL_NUMPY_IMPORTERROR_OK")
"""
    )
    assert result.returncode == 0, result.stderr
    assert "OPTIONAL_NUMPY_IMPORTERROR_OK" in result.stdout


def test_existing_numpy_behavior_remains_intact() -> None:
    np = pytest.importorskip("numpy")

    from garvis.facebook_integration import QuantumSocialAnalyzer
    from golden_ratio_optimization import GoldenOptimizer, PhiResonanceAI

    phi_ai = PhiResonanceAI()
    params = phi_ai.get_golden_parameters()
    phi = (1 + sqrt(5)) / 2
    assert params["phi"] == pytest.approx(phi)
    assert params["learning_rate"] == pytest.approx(1 / (phi ** 2))
    assert params["momentum"] == pytest.approx(1 / phi)

    gradient = np.array([0.1, -0.05, 0.02])
    updated, momentum = phi_ai.golden_gradient_step(gradient)
    expected_momentum = phi_ai.golden_learning_rate * gradient
    expected_update = (
        gradient * phi_ai.golden_learning_rate
        + phi_ai.golden_momentum * expected_momentum
    )
    np.testing.assert_allclose(momentum, expected_momentum)
    np.testing.assert_allclose(updated, expected_update)

    optimizer = GoldenOptimizer()
    weights = {"w": np.array([1.0, 2.0])}
    grads = {"w": np.array([0.1, -0.2])}
    updated_weights = optimizer.update(weights, grads)
    expected_w = weights["w"] - optimizer.learning_rate * grads["w"]
    np.testing.assert_allclose(updated_weights["w"], expected_w)

    analyzer = QuantumSocialAnalyzer()
    score = analyzer.analyze_post_consciousness("awareness and wisdom")
    assert 0.0 <= score <= 1.0
    signature = analyzer.generate_quantum_signature("hello", datetime(2026, 12, 24))
    assert signature.startswith("Q")
