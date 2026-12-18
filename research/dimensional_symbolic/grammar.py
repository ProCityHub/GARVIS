"""Bounded expression grammar for the dimensional symbolic study.

The grammar is a finite, designer-chosen set of trees. It is not an
unrestricted search over mathematics. Operators are addition, subtraction,
multiplication, division, negation, square, square root, reciprocal,
``exp``, ``log``, ``sin``, and ``cos``.

Small trees (at most four nodes) are enumerated completely. Three larger
shapes, appended after that prefix, contain the resonance, harmonic, and
RC skeletons. Task admissibility is exact: every operation is legal, every
transcendental argument is dimensionless, and the root vector equals the
task target.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from research.dimensional_symbolic.si_dimensions import (
    ZERO,
    Dim,
    dimensionless,
    divide,
    multiply,
    power,
    same,
)

UNARY: tuple[str, ...] = ("neg", "exp", "log", "sin", "cos", "sqrt", "inv", "square")
BINARY: tuple[str, ...] = ("add", "sub", "div", "mul")
CONSTANTS: tuple[str, ...] = ("1", "2", "1/2", "pi")
CONST_VALUES: dict[str, float] = {
    "1": 1.0,
    "2": 2.0,
    "1/2": 0.5,
    "pi": math.pi,
}
MAX_SMALL_NODES = 4
_TRANSCENDENTAL = frozenset({"exp", "log", "sin", "cos"})


@dataclass(frozen=True, slots=True)
class Expr:
    """One grammar node. ``leaf`` is a variable name, a constant name, or empty."""

    op: str
    a: Expr | None = None
    b: Expr | None = None
    leaf: str = ""


def var(name: str) -> Expr:
    return Expr("var", leaf=name)


def const(name: str) -> Expr:
    if name not in CONST_VALUES:
        raise ValueError(f"unknown constant {name}")
    return Expr("const", leaf=name)


def unary(op: str, child: Expr) -> Expr:
    if op not in UNARY and op != "tanh":
        raise ValueError(f"unknown unary {op}")
    return Expr(op, a=child)


def binary(op: str, left: Expr, right: Expr) -> Expr:
    if op not in BINARY:
        raise ValueError(f"unknown binary {op}")
    return Expr(op, a=left, b=right)


def dimension_of(expr: Expr, env: Mapping[str, Dim]) -> Dim | None:
    """Return the root vector, or ``None`` when a node is dimensionally illegal."""

    if expr.op == "var":
        return env.get(expr.leaf)
    if expr.op == "const":
        if expr.leaf not in CONST_VALUES:
            return None
        return ZERO
    if expr.a is None:
        return None
    if expr.op in UNARY or expr.op == "tanh":
        child = dimension_of(expr.a, env)
        if child is None:
            return None
        if expr.op == "neg":
            return child
        if expr.op == "sqrt":
            return power(child, Fraction(1, 2))
        if expr.op == "square":
            return power(child, Fraction(2))
        if expr.op == "inv":
            return power(child, Fraction(-1))
        if expr.op in _TRANSCENDENTAL or expr.op == "tanh":
            if not dimensionless(child):
                return None
            return ZERO
        return None
    if expr.b is None:
        return None
    left = dimension_of(expr.a, env)
    right = dimension_of(expr.b, env)
    if left is None or right is None:
        return None
    if expr.op in {"add", "sub"}:
        if not same(left, right):
            return None
        return left
    if expr.op == "mul":
        return multiply(left, right)
    if expr.op == "div":
        return divide(left, right)
    return None


def task_admissible(expr: Expr, env: Mapping[str, Dim], target: Dim) -> bool:
    """Legal operations, dimensionless transcendentals, and the target vector."""

    root = dimension_of(expr, env)
    return root is not None and same(root, target)


def _leaves(variables: Sequence[str]) -> list[Expr]:
    leaves = [var(name) for name in variables]
    leaves.extend(const(name) for name in CONSTANTS)
    return leaves


def _enumerate_small(leaves: Sequence[Expr], max_nodes: int) -> list[Expr]:
    """Every tree of ``1 .. max_nodes`` nodes, smaller sizes first."""

    pools: list[list[Expr]] = [[] for _ in range(max_nodes + 1)]
    pools[1] = list(leaves)
    for size in range(2, max_nodes + 1):
        bucket = pools[size]
        for op in UNARY:
            for child in pools[size - 1]:
                bucket.append(unary(op, child))
        for left_size in range(1, size - 1):
            right_size = size - 1 - left_size
            if right_size < 1:
                continue
            for op in BINARY:
                for left in pools[left_size]:
                    for right in pools[right_size]:
                        bucket.append(binary(op, left, right))
    ordered: list[Expr] = []
    for size in range(1, max_nodes + 1):
        ordered.extend(pools[size])
    return ordered


def _shape_resonance(variables: Sequence[str]) -> list[Expr]:
    """``unop(unop(binop(var, var)))``, including ``1/sqrt(L*C)``."""

    found: list[Expr] = []
    for outer in UNARY:
        for inner in UNARY:
            for op in BINARY:
                for left in variables:
                    for right in variables:
                        found.append(unary(outer, unary(inner, binary(op, var(left), var(right)))))
    return found


def _shape_harmonic(variables: Sequence[str]) -> list[Expr]:
    """``binop(var, unop(binop(var, var)))``, including ``A*sin(omega*t)``."""

    found: list[Expr] = []
    for op in BINARY:
        for outer in variables:
            for un in UNARY:
                for inner in BINARY:
                    for left in variables:
                        for right in variables:
                            found.append(
                                binary(
                                    op,
                                    var(outer),
                                    unary(un, binary(inner, var(left), var(right))),
                                )
                            )
    return found


def _shape_rc(variables: Sequence[str]) -> list[Expr]:
    """``v0 ⊗ f(−v1/(v2 ⊗ v3))``. The midpoint stays division, as frozen."""

    found: list[Expr] = []
    for outer in ("mul", "div"):
        for head in variables:
            for trans in ("exp", "log", "sin", "cos"):
                for left in variables:
                    for inner in ("mul", "div"):
                        for right_a in variables:
                            for right_b in variables:
                                product = binary(inner, var(right_a), var(right_b))
                                ratio = binary("div", var(left), product)
                                found.append(
                                    binary(outer, var(head), unary(trans, unary("neg", ratio)))
                                )
    return found


def _q(exponent: Fraction) -> tuple[object, ...]:
    return ("q", exponent.numerator, exponent.denominator)


def _exponent_of(node: object) -> Fraction | None:
    if (
        isinstance(node, tuple)
        and len(node) == 3
        and node[0] == "q"
        and isinstance(node[1], int)
        and isinstance(node[2], int)
    ):
        return Fraction(node[1], node[2])
    return None


def _ir(expr: Expr) -> tuple[object, ...]:
    """Rewrite the tree into powers, products, and sums. Division becomes a power."""

    if expr.op == "var":
        return ("v", expr.leaf)
    if expr.op == "const":
        return ("c", expr.leaf)
    if expr.a is None:
        return (expr.op,)
    child = _ir(expr.a)
    if expr.op == "sqrt":
        return ("pow", child, _q(Fraction(1, 2)))
    if expr.op == "square":
        return ("pow", child, _q(Fraction(2)))
    if expr.op == "inv":
        return ("pow", child, _q(Fraction(-1)))
    if expr.op in UNARY or expr.op == "tanh":
        return (expr.op, child)
    if expr.b is None:
        return (expr.op, child)
    left = child
    right = _ir(expr.b)
    if expr.op == "sub":
        return ("add", left, ("neg", right))
    if expr.op == "div":
        return ("mul", left, ("pow", right, _q(Fraction(-1))))
    return (expr.op, left, right)


def _even_integer(exponent: Fraction) -> bool:
    """True for a nonzero even integer. ``(u^{2k})^{1/2}`` is ``|u|^k``, not ``u^k``."""

    return exponent.denominator == 1 and exponent.numerator != 0 and exponent.numerator % 2 == 0


def _raise_factors(
    factors: list[tuple[tuple[object, ...], Fraction]],
    exponent: Fraction,
) -> list[tuple[tuple[object, ...], Fraction]]:
    """Raise each powered base. A fractional power of an even integer keeps ``abs``."""

    raised: list[tuple[tuple[object, ...], Fraction]] = []
    for base, inner in factors:
        if exponent.denominator != 1 and _even_integer(inner):
            raised.append((("abs", base), inner * exponent))
        else:
            raised.append((base, inner * exponent))
    return raised


def _scale_and_factors(
    node: tuple[object, ...],
) -> tuple[Fraction, list[tuple[tuple[object, ...], Fraction]]]:
    """Split a multiplicative node into a rational scale and powered bases."""

    kind = node[0]
    if kind == "neg":
        inner = node[1]
        if isinstance(inner, tuple):
            scale, negated = _scale_and_factors(inner)
            return -scale, negated
        return Fraction(-1), []
    if kind == "mul":
        scale = Fraction(1)
        product: list[tuple[tuple[object, ...], Fraction]] = []
        for child in node[1:]:
            if isinstance(child, tuple):
                child_scale, child_factors = _scale_and_factors(child)
                scale *= child_scale
                product.extend(child_factors)
        return scale, product
    if kind == "pow":
        exponent = _exponent_of(node[2])
        base = node[1]
        if exponent is None or not isinstance(base, tuple):
            return Fraction(1), [(node, Fraction(1))]
        scale, factors = _scale_and_factors(base)
        powered = _raise_factors(factors, exponent)
        if not powered and scale > 0 and exponent.denominator == 1:
            return scale**exponent.numerator, []
        if scale < 0 and exponent.denominator == 1:
            sign = Fraction(-1) ** exponent.numerator
            return sign * (abs(scale) ** exponent.numerator), powered
        if scale != 1:
            const = ("c", str(abs(scale)) if scale > 0 else str(scale))
            powered.append((const, exponent))
            if scale < 0 and exponent.denominator != 1:
                return Fraction(1), powered
            return Fraction(1), powered
        return Fraction(1), powered
    if kind == "c" and node[1] != "pi":
        return Fraction(str(node[1])), []
    normalized = _normalize_opaque(node)
    return Fraction(1), [(normalized, Fraction(1))]


def _normalize_opaque(node: tuple[object, ...]) -> tuple[object, ...]:
    """Normalize a node that is not itself a product. Inner signs stay put."""

    kind = node[0]
    if kind in {"v", "c", "pi"}:
        return node
    if kind in {"exp", "log", "sin", "cos", "tanh"}:
        inner = node[1]
        if not isinstance(inner, tuple):
            return node
        return (kind, _with_scale(_scale_and_factors(inner)))
    if kind == "add":
        terms: list[tuple[object, ...]] = []
        for child in node[1:]:
            if isinstance(child, tuple):
                terms.append(_with_scale(_scale_and_factors(child)))
        terms.sort(key=repr)
        return ("add", *terms)
    return node


def _rebuild_factors(
    factors: list[tuple[tuple[object, ...], Fraction]],
) -> tuple[object, ...]:
    """Combine bases. An empty product is the constant 1."""

    combined: dict[tuple[object, ...], Fraction] = {}
    for base, exponent in factors:
        combined[base] = combined.get(base, Fraction(0)) + exponent
    rendered: list[tuple[object, ...]] = []
    for base, exponent in combined.items():
        if exponent == 0:
            continue
        if exponent == 1:
            rendered.append(base)
        else:
            rendered.append(("pow", base, _q(exponent)))
    rendered.sort(key=repr)
    if not rendered:
        return ("c", "1")
    if len(rendered) == 1:
        return rendered[0]
    return ("mul", *rendered)


def _with_scale(
    parts: tuple[Fraction, list[tuple[tuple[object, ...], Fraction]]],
) -> tuple[object, ...]:
    """Keep a rational scale that changes a transcendental argument or a sum."""

    scale, factors = parts
    body = _rebuild_factors(factors)
    if scale == 1:
        return body
    if scale == -1:
        return ("neg", body)
    text = (
        str(scale.numerator) if scale.denominator == 1 else f"{scale.numerator}/{scale.denominator}"
    )
    return ("mul", ("c", text), body)


def canon_form(expr: Expr) -> tuple[object, ...]:
    """Scale-free multiplicative normal form.

    ``inv(sqrt(x))``, ``sqrt(inv(x))``, and ``x / (1/x)`` share one skeleton.
    A fitted scale absorbs a top-level rational factor, including a sign.
    Signs inside ``exp``, ``log``, ``sin``, and ``cos`` stay in the skeleton.
    """

    _scale, factors = _scale_and_factors(_ir(expr))
    return _rebuild_factors(factors)


def _render(node: tuple[object, ...]) -> str:
    head = node[0]
    if head in {"v", "c"}:
        return f"{head}:{node[1]}"
    if head == "pow":
        base = node[1]
        exponent = node[2]
        if not isinstance(base, tuple) or not isinstance(exponent, tuple):
            return "pow(?)"
        return f"pow({_render(base)},{exponent[1]}/{exponent[2]})"
    parts: list[str] = []
    for child in node[1:]:
        if isinstance(child, tuple):
            parts.append(_render(child))
    return f"{head}({','.join(parts)})"


def canonical(expr: Expr) -> str:
    """Stable identity string. Equal strings are the same skeleton."""

    return _render(canon_form(expr))


def compile_expr(expr: Expr) -> tuple[tuple[str, str], ...]:
    """Postfix code. The second field is a leaf name, or empty for operators."""

    code: list[tuple[str, str]] = []

    def walk(node: Expr) -> None:
        if node.op in {"var", "const"}:
            code.append((node.op, node.leaf))
            return
        if node.a is not None:
            walk(node.a)
        if node.b is not None:
            walk(node.b)
        code.append((node.op, ""))

    walk(expr)
    return tuple(code)


def eval_code(code: Sequence[tuple[str, str]], row: Mapping[str, float]) -> float | None:
    """Evaluate one row. ``None`` means the tree is numerically undefined here."""

    stack: list[float] = []
    for op, leaf in code:
        if op == "var":
            stack.append(row[leaf])
            continue
        if op == "const":
            stack.append(CONST_VALUES[leaf])
            continue
        if op in {"neg", "exp", "log", "sin", "cos", "sqrt", "square", "inv", "tanh"}:
            value = stack.pop()
            if op == "neg":
                stack.append(-value)
            elif op == "square":
                stack.append(value * value)
            elif op == "inv":
                if abs(value) < 1e-12:
                    return None
                stack.append(1.0 / value)
            elif op == "sqrt":
                if value < 0.0:
                    return None
                stack.append(math.sqrt(value))
            elif op == "exp":
                if value > 40.0 or value < -40.0:
                    return None
                stack.append(math.exp(value))
            elif op == "log":
                if value <= 0.0:
                    return None
                stack.append(math.log(value))
            elif op == "sin":
                stack.append(math.sin(value))
            elif op == "cos":
                stack.append(math.cos(value))
            else:
                stack.append(math.tanh(value))
            continue
        right = stack.pop()
        left = stack.pop()
        if op == "add":
            stack.append(left + right)
        elif op == "sub":
            stack.append(left - right)
        elif op == "mul":
            stack.append(left * right)
        elif op == "div":
            if abs(right) < 1e-12:
                return None
            stack.append(left / right)
        else:
            return None
    if len(stack) != 1 or not math.isfinite(stack[0]):
        return None
    return stack[0]


def predict_rows(
    code: Sequence[tuple[str, str]],
    rows: Sequence[Mapping[str, float]],
) -> list[float] | None:
    """Evaluate every row. One undefined row rejects the tree."""

    values: list[float] = []
    for row in rows:
        value = eval_code(code, row)
        if value is None:
            return None
        values.append(value)
    return values


def _build(variables: tuple[str, ...]) -> tuple[Expr, ...]:
    leaves = _leaves(variables)
    expressions = _enumerate_small(leaves, MAX_SMALL_NODES)
    expressions.extend(_shape_resonance(variables))
    expressions.extend(_shape_harmonic(variables))
    expressions.extend(_shape_rc(variables))
    return tuple(expressions)


@lru_cache(maxsize=16)
def expressions_for(variables: tuple[str, ...]) -> tuple[Expr, ...]:
    return _build(variables)


@lru_cache(maxsize=16)
def codes_for(variables: tuple[str, ...]) -> tuple[tuple[tuple[str, str], ...], ...]:
    return tuple(compile_expr(expr) for expr in expressions_for(variables))


@lru_cache(maxsize=16)
def canonicals_for(variables: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(canonical(expr) for expr in expressions_for(variables))


def index_of(variables: tuple[str, ...], skeleton: str) -> int | None:
    """0-based index of the first tree with this canonical string."""

    for index, found in enumerate(canonicals_for(variables)):
        if found == skeleton:
            return index
    return None


def admissibility_mask(
    variables: tuple[str, ...],
    env: Mapping[str, Dim],
    target: Dim,
) -> tuple[bool, ...]:
    return tuple(task_admissible(expr, env, target) for expr in expressions_for(variables))


def grammar_contains_tanh(variables: tuple[str, ...]) -> bool:
    return any(expr.op == "tanh" or _contains_tanh(expr) for expr in expressions_for(variables))


def _contains_tanh(expr: Expr) -> bool:
    if expr.op == "tanh":
        return True
    if expr.a is not None and _contains_tanh(expr.a):
        return True
    return expr.b is not None and _contains_tanh(expr.b)
