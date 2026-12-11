"""The claim-status vocabulary is closed over strings the code emits."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from garvis.claim_status import (
    CANONICAL_CLAIM_STATUSES,
    ClaimStatus,
    claim_status_values,
    normalize_claim_status,
)
from garvis.lattice_body.scoring import HYPOTHESIS
from garvis.self_authority import (
    CONSCIOUSNESS_EMPIRICAL_STATUS,
    GENERAL_AGI_CLAIM_STATUS,
    consciousness_claim_status,
)

_REPO = Path(__file__).resolve().parents[2]
_SCOPES = (
    _REPO / "src" / "garvis",
    _REPO / "src" / "hypercube_brain",
    _REPO / "genesis-x",
    _REPO / "ci-fix-bot",
    _REPO / "prototypes",
)


def _strings_in(node: ast.AST | None):
    if node is None:
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.IfExp):
        yield from _strings_in(node.body)
        yield from _strings_in(node.orelse)
    elif isinstance(node, ast.BoolOp):
        for value in node.values:
            yield from _strings_in(value)
    elif isinstance(node, ast.BinOp):
        yield from _strings_in(node.left)
        yield from _strings_in(node.right)


def _iter_returns(node: ast.AST):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, ast.Return):
        yield node
        return
    for child in ast.iter_child_nodes(node):
        yield from _iter_returns(child)


def _local_assignments(function: ast.AST) -> dict[str, list[ast.AST]]:
    assigned: dict[str, list[ast.AST]] = {}
    body = getattr(function, "body", [])
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, []).append(node.value)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                assigned.setdefault(node.target.id, []).append(node.value)
    return assigned


def _take(expr: ast.AST | None, assigned: dict[str, list[ast.AST]]):
    if isinstance(expr, ast.Name) and expr.id in assigned:
        for source in assigned[expr.id]:
            yield from _strings_in(source)
    else:
        yield from _strings_in(expr)


def _status_names(node: ast.AST) -> list[str]:
    names = []
    targets = node.targets if isinstance(node, ast.Assign) else []
    for target in targets:
        if isinstance(target, ast.Name) and target.id.lower().endswith("_status"):
            names.append(target.id)
        elif isinstance(target, ast.Attribute) and target.attr.lower().endswith("_status"):
            names.append(target.attr)
    return names


class _StatusVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.found: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        assigned = _local_assignments(node)
        if node.name.lower().endswith("status"):
            for statement in node.body:
                for returned in _iter_returns(statement):
                    self.found.update(_take(returned.value, assigned))
        for sub in ast.walk(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not node:
                continue
            if isinstance(sub, ast.Assign) and _status_names(sub):
                self.found.update(_take(sub.value, assigned))
            if (
                isinstance(sub, ast.AnnAssign)
                and isinstance(sub.target, ast.Name)
                and sub.target.id.lower().endswith("_status")
                and sub.value is not None
            ):
                self.found.update(_take(sub.value, assigned))
            if isinstance(sub, ast.keyword) and sub.arg and sub.arg.lower().endswith("_status"):
                self.found.update(_take(sub.value, assigned))
            if isinstance(sub, ast.Dict):
                for key, value in zip(sub.keys, sub.values):
                    if (
                        isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and key.value.lower().endswith("_status")
                    ):
                        self.found.update(_take(value, assigned))
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name.lower().endswith("status"):
            for statement in node.body:
                if not isinstance(statement, ast.Assign):
                    continue
                for target in statement.targets:
                    if (
                        isinstance(target, ast.Name)
                        and isinstance(statement.value, ast.Constant)
                        and isinstance(statement.value.value, str)
                    ):
                        self.found.add(statement.value.value)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        names = [
            target.id
            for target in node.targets
            if isinstance(target, ast.Name) and target.id.lower().endswith("_status")
        ]
        if names:
            self.found.update(_strings_in(node.value))
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            isinstance(node.target, ast.Name)
            and node.target.id.lower().endswith("_status")
            and node.value is not None
        ):
            self.found.update(_strings_in(node.value))
        self.generic_visit(node)


def _emitted_status_strings() -> set[str]:
    visitor = _StatusVisitor()
    for scope in _SCOPES:
        for path in scope.rglob("*.py"):
            visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
    return visitor.found


def test_canonical_labels_are_present() -> None:
    assert [item.value for item in CANONICAL_CLAIM_STATUSES] == [
        "VERIFIED",
        "HYPOTHESIS_UNDER_TEST",
        "NOT_SUPPORTED",
        "NO_RESONANT_ESTIMATE",
        "RETRACTED",
    ]


def test_aliases_map_without_collapsing_other_grades() -> None:
    assert normalize_claim_status("verified") is ClaimStatus.VERIFIED
    assert normalize_claim_status("VERIFIED") is ClaimStatus.VERIFIED
    assert normalize_claim_status("retracted") is ClaimStatus.RETRACTED
    assert normalize_claim_status("hypothesis") is ClaimStatus.HYPOTHESIS_UNDER_TEST
    assert normalize_claim_status("HYPOTHESIS") is ClaimStatus.HYPOTHESIS_UNDER_TEST
    assert normalize_claim_status("hypothesis only") is ClaimStatus.HYPOTHESIS_UNDER_TEST
    assert normalize_claim_status("HYPOTHESIS UNDER TEST") is ClaimStatus.HYPOTHESIS_UNDER_TEST
    assert normalize_claim_status("NOT SUPPORTED") is ClaimStatus.NOT_SUPPORTED
    assert normalize_claim_status("not_supported") is ClaimStatus.NOT_SUPPORTED
    assert normalize_claim_status("supported") is ClaimStatus.SUPPORTED
    assert normalize_claim_status("PASS") is ClaimStatus.PASS
    assert normalize_claim_status("FAIL") is ClaimStatus.FAIL
    assert normalize_claim_status("undefined") is ClaimStatus.UNDEFINED
    assert normalize_claim_status("self_claim") is ClaimStatus.SELF_CLAIM
    with pytest.raises(ValueError, match="unknown claim status"):
        normalize_claim_status("invented-status")


def test_existing_claim_constants_keep_their_gate_strings() -> None:
    assert CONSCIOUSNESS_EMPIRICAL_STATUS == "NOT_SUPPORTED"
    assert consciousness_claim_status() == "NOT_SUPPORTED"
    assert GENERAL_AGI_CLAIM_STATUS == "NO_RESONANT_ESTIMATE"
    assert HYPOTHESIS == "HYPOTHESIS_UNDER_TEST"


def test_lattice_law_and_ibm_fez_keep_their_labels() -> None:
    preregistration = (_REPO / "PREREGISTRATION.md").read_text(encoding="utf-8")
    section = preregistration.split("### P-001", 1)[1].split("### P-002", 1)[0]
    assert "NOT_SUPPORTED" in section
    assert "ibm_fez" in section
    assert normalize_claim_status("NOT_SUPPORTED") is ClaimStatus.NOT_SUPPORTED
    assert normalize_claim_status("HYPOTHESIS_UNDER_TEST") is ClaimStatus.HYPOTHESIS_UNDER_TEST
    assert ClaimStatus.RETRACTED.value == "RETRACTED"


def test_every_emitted_status_string_is_in_the_set() -> None:
    emitted = _emitted_status_strings()
    missing = sorted(emitted - claim_status_values())
    assert missing == []
    assert "defined" in emitted
    assert "undefined" in emitted
    assert "HYPOTHESIS_UNDER_TEST" in emitted
