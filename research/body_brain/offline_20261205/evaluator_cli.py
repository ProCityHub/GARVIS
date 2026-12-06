"""Test-only standard-input bridge; no live transport or actions."""
import json
import sys
from garvis.article_xix_math import Measurement
from garvis.body_brain_evaluator import evaluate_visibility

values = json.load(sys.stdin)
if set(values) != {'O', 'A', 'B'}:
    raise ValueError('unexpected keys')
inputs = [Measurement(values[k], k, 'dimensionless', 'synthetic offline fixture',
                      '2026-12-05T00:00:00Z') for k in ('O', 'A', 'B')]
print(json.dumps(evaluate_visibility(*inputs), allow_nan=False))
