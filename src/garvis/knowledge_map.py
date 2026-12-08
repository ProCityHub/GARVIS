"""Offline source knowledge propagation — Adrien D. Thomas / ProCityHub."""
from __future__ import annotations

import ast
from hashlib import sha256, sha1
from time import perf_counter_ns, time_ns
import json
from pathlib import Path


def blob_id(data: bytes) -> str:
    return sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()



def assignment_names(target):
    """Names bound by a supported assignment target, including unpacking."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for item in target.elts for name in assignment_names(item)}
    if isinstance(target, ast.Starred):
        return assignment_names(target.value)
    return set()


def investigate(root: Path, origin: str, target: str, expected: dict[str, str]) -> dict:
    """Verify a direct relative import against pinned source, not runtime behavior."""
    root = Path(root).resolve()
    if any(not name.isidentifier() for name in (origin, target)) or origin == target:
        raise ValueError("distinct local module names required")
    start = mark = perf_counter_ns()
    timing = {}

    def stage(name):
        nonlocal mark
        now = perf_counter_ns()
        timing[name] = now - mark
        mark = now

    def read(name):
        path = root / (name + ".py")
        if path.is_symlink():
            raise ValueError("symlink not accepted")
        data = path.read_bytes()
        return {"module": name, "blob": blob_id(data), "sha256": sha256(data).hexdigest(),
                "observed_at_ns": time_ns()}, ast.parse(data)

    pre, tree = read(origin)
    stage("RAW_PRE")
    names = sorted({alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                    and node.level == 1 and node.module == target for alias in node.names})
    frozen = json.dumps({"raw_pre": pre, "target": target, "symbols_expected": names,
                         "expected_target_blob": expected.get(target)}, sort_keys=True)
    digest = sha256(frozen.encode()).hexdigest()
    stage("PREDICT")
    post = None
    error = None
    try:
        post, target_tree = read(target)
        declared = set()
        for node in target_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                declared.add(node.name)
            elif isinstance(node, ast.Assign):
                declared.update(name for x in node.targets for name in assignment_names(x))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                declared.add(node.target.id)
        post["declared_symbols"] = sorted(declared)
    except (OSError, ValueError, SyntaxError) as exc:
        error = type(exc).__name__
    stage("ACT")
    stage("RAW_POST")
    missing = sorted(set(names) - set(post.get("declared_symbols", []))) if post else names
    stage("DIFF")
    integrity = bool(post and pre["blob"] == expected.get(origin) and
                     post["blob"] == expected.get(target))
    status = "VERIFIED_SOURCE" if integrity and names and not missing else (
        "FAILED" if integrity and names and missing else "AMBIGUOUS")
    stage("VERIFY")
    knowledge = [{"origin": origin, "relation": "imports_declared_symbol", "target": target,
                  "symbol": name, "source_blob": pre["blob"], "target_blob": post["blob"]}
                 for name in names] if status == "VERIFIED_SOURCE" else []
    if knowledge:
        next_question = f"Which verified imports from {target} are actually exercised by {origin} at runtime?"
    else:
        next_question = f"Can the source relationship from {origin} to {target} be verified with complete pinned evidence?"
    stage("LEARN")
    return {"prediction": json.loads(frozen), "prediction_sha256": digest, "raw_post": post,
            "missing_symbols": missing, "status": status, "error": error, "knowledge": knowledge,
            "next_question": next_question, "rsi_updated": False, "latency_ns": timing,
            "total_ns": perf_counter_ns() - start}
