"""Native validation — stdlib replacement for pydantic/griffe use.

Sole ownership: Adrien D. Thomas / ProCityHub. Fresh code, stdlib only.
Schema = dict of field -> (type, required, default). Strict types, no coercion
of bool to int, unknown fields rejected.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable, Iterable
from typing import Any


class ValidationError(ValueError):
    def __init__(self, errors: Iterable[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _check(name: str, value: Any, typ: Any) -> Any:
    if typ is typing.Any:
        return value
    origin = typing.get_origin(typ)
    args = typing.get_args(typ)
    if origin is typing.Union:
        for member in args:
            try:
                return _check(name, value, member)
            except ValidationError:
                pass
        raise ValidationError([f"{name}: no union member matched"])
    if origin in (list,):
        if not isinstance(value, list):
            raise ValidationError([f"{name}: expected list"])
        item_type = args[0] if args else typing.Any
        return [
            _check(f"{name}[{index}]", item, item_type)
            for index, item in enumerate(value)
        ]
    if origin in (dict,):
        if not isinstance(value, dict):
            raise ValidationError([f"{name}: expected dict"])
        value_type = args[1] if len(args) > 1 else typing.Any
        return {
            key: _check(f"{name}.{key}", item, value_type)
            for key, item in value.items()
        }
    if typ is bool:
        if not isinstance(value, bool):
            raise ValidationError([f"{name}: expected bool"])
        return value
    if typ is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValidationError([f"{name}: expected int"])
        return value
    if typ is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError([f"{name}: expected float"])
        return float(value)
    if isinstance(typ, type):
        if not isinstance(value, typ):
            raise ValidationError([f"{name}: expected {typ.__name__}"])
        return value
    return value


def validate(
    schema: dict[str, Any], data: dict[str, Any]
) -> dict[str, Any]:
    """Validate data against schema.

    Schema values are a type, or a ``(type, default)`` pair where the
    default makes the field optional.
    """
    if not isinstance(data, dict):
        raise ValidationError(["expected object"])
    errors: list[str] = []
    out: dict[str, Any] = {}
    for key in data:
        if key not in schema:
            errors.append(f"{key}: unknown field")
    for field, spec in schema.items():
        typ, default = spec if isinstance(spec, tuple) else (spec, ...)
        if field not in data:
            if default is ...:
                errors.append(f"{field}: required")
            else:
                out[field] = default() if callable(default) else default
            continue
        try:
            out[field] = _check(field, data[field], typ)
        except ValidationError as exc:
            errors.extend(exc.errors)
    if errors:
        raise ValidationError(errors)
    return out


def function_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """JSON-schema for a function from annotations — replaces griffe parsing."""
    hints = typing.get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    names: dict[Any, str] = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }
    for name, param in inspect.signature(fn).parameters.items():
        hint = hints.get(name, typing.Any)
        props[name] = {"type": names.get(hint, "string")}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }
