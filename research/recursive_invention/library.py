"""Verified Stage-1 primitives, shuffled controls, and the append-only ledger.

Only a VERIFIED primitive enters the macro pool. Shuffled macros match
the 7-SI vector and the macro count. They do not reuse the true skeleton.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from research.dimensional_symbolic.grammar import (
    Expr,
    binary,
    canonical,
    compile_expr,
    const,
    dimension_of,
    eval_code,
    unary,
    var,
)
from research.dimensional_symbolic.si_dimensions import (
    ENERGY,
    FREQUENCY,
    TIME,
    ZERO,
    Dim,
    exponent_strings,
    same,
)

GENESIS_HASH = "0" * 64
MACRO_IDS: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")


class LedgerEntry(NamedTuple):
    """One append-only verification record."""

    seq: int
    macro_id: str
    canonical: str
    dimension: tuple[str, ...]
    guards: tuple[str, ...]
    status: str
    prediction_hash: str
    previous_hash: str
    entry_hash: str


@dataclass(frozen=True)
class Macro:
    """One typed leaf. ``expr`` is the defining tree on base variables."""

    macro_id: str
    expr: Expr
    dimension: Dim
    guards: tuple[str, ...]
    variables: tuple[str, ...]


def primitive_expr(macro_id: str) -> Expr:
    """Named Stage-1 expression. The 1/2 factors stay inside P3 and P4."""

    if macro_id == "P1":
        return unary("inv", unary("sqrt", binary("mul", var("L"), var("C"))))
    if macro_id == "P2":
        return binary("mul", var("R"), var("C"))
    if macro_id == "P3":
        return binary("mul", const("1/2"), binary("mul", var("C"), unary("square", var("V"))))
    if macro_id == "P4":
        return binary("mul", const("1/2"), binary("mul", var("L"), unary("square", var("I"))))
    if macro_id == "P5":
        return binary("div", var("t"), binary("mul", var("R"), var("C")))
    raise ValueError(f"unknown primitive {macro_id}")


def primitive_dimension(macro_id: str) -> Dim:
    if macro_id == "P1":
        return FREQUENCY
    if macro_id == "P2":
        return TIME
    if macro_id in {"P3", "P4"}:
        return ENERGY
    if macro_id == "P5":
        return ZERO
    raise ValueError(f"unknown primitive {macro_id}")


def primitive_guards(macro_id: str) -> tuple[str, ...]:
    if macro_id == "P1":
        return ("L>0", "C>0")
    if macro_id == "P2":
        return ("R>0", "C>0")
    if macro_id == "P3":
        return ("C>0",)
    if macro_id == "P4":
        return ("L>0",)
    if macro_id == "P5":
        return ("R>0", "C>0")
    raise ValueError(f"unknown primitive {macro_id}")


def primitive_variables(macro_id: str) -> tuple[str, ...]:
    if macro_id == "P1":
        return ("L", "C")
    if macro_id == "P2":
        return ("R", "C")
    if macro_id == "P3":
        return ("C", "V")
    if macro_id == "P4":
        return ("L", "I")
    if macro_id == "P5":
        return ("t", "R", "C")
    raise ValueError(f"unknown primitive {macro_id}")


def primitive_macro(macro_id: str) -> Macro:
    return Macro(
        macro_id=macro_id,
        expr=primitive_expr(macro_id),
        dimension=primitive_dimension(macro_id),
        guards=primitive_guards(macro_id),
        variables=primitive_variables(macro_id),
    )


PRIMITIVES: tuple[Macro, ...] = tuple(primitive_macro(macro_id) for macro_id in MACRO_IDS)


def _has(variables: Sequence[str], *names: str) -> bool:
    present = set(variables)
    return all(name in present for name in names)


def shuffled_expr(macro_id: str, variables: Sequence[str]) -> Expr:
    """Frozen shuffled recipe. The first matching clause wins."""

    if macro_id == "P1":
        if _has(variables, "I", "C", "V"):
            return binary("div", var("I"), binary("mul", var("C"), var("V")))
        if _has(variables, "t"):
            return unary("inv", var("t"))
    elif macro_id == "P2":
        if _has(variables, "t"):
            return var("t")
        if _has(variables, "L", "C"):
            return unary("sqrt", binary("mul", var("L"), var("C")))
    elif macro_id == "P3":
        if _has(variables, "V", "I", "L", "C"):
            return binary(
                "mul",
                var("V"),
                binary("mul", var("I"), unary("sqrt", binary("mul", var("L"), var("C")))),
            )
        if _has(variables, "V", "I", "t"):
            return binary("mul", var("V"), binary("mul", var("I"), var("t")))
        if _has(variables, "V", "R", "t"):
            return binary("mul", binary("div", unary("square", var("V")), var("R")), var("t"))
    elif macro_id == "P4":
        if _has(variables, "V", "L", "C"):
            impedance = unary("sqrt", binary("div", var("L"), var("C")))
            tau = unary("sqrt", binary("mul", var("L"), var("C")))
            return binary("mul", binary("div", unary("square", var("V")), impedance), tau)
        if _has(variables, "R", "I", "t"):
            return binary("mul", var("R"), binary("mul", unary("square", var("I")), var("t")))
        if _has(variables, "V", "I", "t"):
            return binary("mul", var("V"), binary("mul", var("I"), var("t")))
    elif macro_id == "P5":
        if _has(variables, "t", "L", "C"):
            return binary("div", var("t"), unary("sqrt", binary("mul", var("L"), var("C"))))
        if _has(variables, "V", "I", "R"):
            return binary("div", var("V"), binary("mul", var("I"), var("R")))
    raise ValueError(f"no shuffled recipe for {macro_id} on {tuple(variables)}")


def shuffled_macro(macro_id: str, variables: Sequence[str], env: Mapping[str, Dim]) -> Macro:
    expr = shuffled_expr(macro_id, variables)
    dimension = dimension_of(expr, env)
    expected = primitive_dimension(macro_id)
    if dimension is None or not same(dimension, expected):
        raise ValueError(f"shuffled {macro_id} is not dimensionally matched")
    if canonical(expr) == canonical(primitive_expr(macro_id)):
        raise ValueError(f"shuffled {macro_id} reused the true skeleton")
    used = tuple(name for name in variables if _contains_var(expr, name))
    return Macro(
        macro_id=f"S{macro_id[1]}",
        expr=expr,
        dimension=expected,
        guards=(),
        variables=used,
    )


def _contains_var(expr: Expr, name: str) -> bool:
    if expr.op == "var" and expr.leaf == name:
        return True
    if expr.a is not None and _contains_var(expr.a, name):
        return True
    return expr.b is not None and _contains_var(expr.b, name)


def macros_for_task(variables: Sequence[str], verified: Sequence[Macro]) -> tuple[Macro, ...]:
    """Keep a verified macro only when every defining variable is present."""

    present = set(variables)
    return tuple(macro for macro in verified if set(macro.variables) <= present)


def shuffled_for_task(
    variables: Sequence[str],
    env: Mapping[str, Dim],
    offered: Sequence[Macro],
) -> tuple[Macro, ...]:
    return tuple(shuffled_macro(macro.macro_id, variables, env) for macro in offered)


def expand(expr: Expr, macros: Mapping[str, Expr]) -> Expr:
    """Substitute macro leaves by their defining trees."""

    if expr.op == "var" and expr.leaf in macros:
        return macros[expr.leaf]
    left = expand(expr.a, macros) if expr.a is not None else None
    right = expand(expr.b, macros) if expr.b is not None else None
    return Expr(expr.op, a=left, b=right, leaf=expr.leaf)


def rewrite_exp(expr: Expr) -> Expr:
    """Rewrite ``1/exp(u)`` as ``exp(-u)``. The two trees are the same function."""

    left = rewrite_exp(expr.a) if expr.a is not None else None
    right = rewrite_exp(expr.b) if expr.b is not None else None
    node = Expr(expr.op, a=left, b=right, leaf=expr.leaf)
    if node.op == "inv" and node.a is not None and node.a.op == "exp" and node.a.a is not None:
        return unary("exp", unary("neg", node.a.a))
    if node.op == "div" and node.a is not None and node.b is not None and node.b.op == "exp":
        if node.b.a is None:
            return node
        return binary("mul", node.a, unary("exp", unary("neg", node.b.a)))
    return node


def expanded_canonical(expr: Expr, macros: Mapping[str, Expr]) -> str:
    return canonical(rewrite_exp(expand(expr, macros)))


def guards_hold(macro: Macro, row: Mapping[str, float]) -> bool:
    for guard in macro.guards:
        name, _, raw = guard.partition(">")
        if row[name] <= float(raw):
            return False
    return True


def macro_value(macro: Macro, row: Mapping[str, float]) -> float | None:
    if not guards_hold(macro, row):
        return None
    return eval_code(compile_expr(macro.expr), row)


def inject_macros(
    rows: Sequence[Mapping[str, float]],
    macros: Sequence[Macro],
) -> tuple[dict[str, float], ...] | None:
    """Copy rows and add one numeric field per macro. Null if any row fails."""

    injected: list[dict[str, float]] = []
    for row in rows:
        copy = dict(row)
        for macro in macros:
            value = macro_value(macro, row)
            if value is None:
                return None
            copy[macro.macro_id] = value
        injected.append(copy)
    return tuple(injected)


def env_with_macros(env: Mapping[str, Dim], macros: Sequence[Macro]) -> dict[str, Dim]:
    merged = dict(env)
    for macro in macros:
        merged[macro.macro_id] = macro.dimension
    return merged


def ledger_payload(entry: Mapping[str, object]) -> str:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"))


def append_ledger(
    ledger: Sequence[LedgerEntry],
    *,
    macro_id: str,
    canonical_name: str,
    dimension: Dim,
    guards: tuple[str, ...],
    status: str,
    prediction_hash: str,
) -> tuple[LedgerEntry, ...]:
    previous = ledger[-1].entry_hash if ledger else GENESIS_HASH
    body = {
        "seq": len(ledger) + 1,
        "macro_id": macro_id,
        "canonical": canonical_name,
        "dimension": list(exponent_strings(dimension)),
        "guards": list(guards),
        "status": status,
        "prediction_hash": prediction_hash,
        "previous_hash": previous,
    }
    digest = hashlib.sha256(f"{previous}|{ledger_payload(body)}".encode()).hexdigest()
    entry = LedgerEntry(
        seq=len(ledger) + 1,
        macro_id=macro_id,
        canonical=canonical_name,
        dimension=tuple(exponent_strings(dimension)),
        guards=guards,
        status=status,
        prediction_hash=prediction_hash,
        previous_hash=previous,
        entry_hash=digest,
    )
    return tuple(ledger) + (entry,)


def verified_macros(ledger: Sequence[LedgerEntry]) -> tuple[Macro, ...]:
    verified_ids = [entry.macro_id for entry in ledger if entry.status == "VERIFIED"]
    return tuple(primitive_macro(macro_id) for macro_id in verified_ids)
