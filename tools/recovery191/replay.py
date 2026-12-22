"""Run the real recovery method with isolated persistence and brain doubles."""

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

CycleStatus = NS(COMPLETED=NS(value="completed"))
InternalAction = NS(LEARN="learn")
require_self_authority = MagicMock()
tree = ast.parse(Path(sys.argv[1]).read_text())
method = next(
    n
    for n in ast.walk(tree)
    if isinstance(n, ast.FunctionDef) and n.name == "_recover_brain_results"
)
exec(compile(ast.Module([method], type_ignores=[]), "recovery", "exec"))
v = {
    "article_xix_math_verified": True,
    "sequence_verified": True,
    "omega_to_alpha_verified": True,
    "judgment": {"scope": "internal_software_cycle", "verified": True},
    "contradictions": [],
    "genesis_context_observation": {"key": "main", "value": 1, "verified": True},
}
base = {"status": "completed", "verification": v, "contradictions": []}
cases = {
    "valid": base,
    "failed status": dict(base, status="failed"),
    "missing outer": {"status": "completed", "verification": v},
    "null outer": dict(base, contradictions=None),
    "contradiction": dict(base, contradictions=["x"]),
    "inner conflict": dict(base, verification=dict(v, contradictions=["x"])),
    "explicit failure": dict(base, verification=dict(v, verified=False)),
    "no judgment": dict(base, verification=dict(v, judgment=None)),
    "negative judgment": dict(
        base, verification=dict(v, judgment=dict(v["judgment"], verified=False))
    ),
    "null verification": dict(base, verification=None),
}
errors = []
for label, result in cases.items():
    obj = MagicMock()
    obj._read_state.return_value = {}
    obj.brain.engine.cycle_id = obj.sequence = obj._brain_result_rowid = 0
    obj.predictions.db.execute.return_value = [
        (
            1,
            "cycle",
            json.dumps({"brain": {"cycle_id": 1}, "next_sequence": 1}),
            json.dumps(result),
            "timestamp",
        )
    ]
    try:
        globals()["_recover_brain_results"](obj)
        counts = (obj.brain.learn_verified_cycle.call_count, obj.context_memory.learn.call_count)
        if counts != (int(label == "valid"),) * 2:
            errors.append((label, counts))
    except Exception as exc:
        errors.append((label, type(exc).__name__))
print("Cases", len(cases), "unexpected outcomes", errors)
sys.exit(bool(errors))
