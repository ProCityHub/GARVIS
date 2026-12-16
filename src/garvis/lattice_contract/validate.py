"""Check adapter documents against the vendored lattice schemas.

The checker implements the draft 2020-12 keywords those files use. It does
not substitute values and it does not accept a document that fails the schema.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Mapping

_SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
_SOURCE_PATH = Path(__file__).resolve().parent / "SOURCE.json"

_SCHEMAS: dict[str, dict[str, object]] = {}
_BY_ID: dict[str, dict[str, object]] = {}


def _load() -> None:
    source = json.loads(_SOURCE_PATH.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise RuntimeError("lattice contract source record is not an object")
    for path in sorted(_SCHEMA_DIR.glob("*.schema.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise RuntimeError(f"{path.name} is not a schema object")
        _SCHEMAS[path.name] = document
        schema_id = document.get("$id")
        if isinstance(schema_id, str):
            _BY_ID[schema_id] = document
    if set(_SCHEMAS) != {
        "bridge_cycle_io.schema.json",
        "journal_entry.schema.json",
        "memory_hint.schema.json",
        "schedule_advice.schema.json",
        "verifier_result.schema.json",
    }:
        raise RuntimeError("vendored lattice schemas do not match the source record")
    files = source.get("files")
    if not isinstance(files, dict):
        raise RuntimeError("lattice contract source record has no files")
    for name in _SCHEMAS:
        if name not in files:
            raise RuntimeError(f"source record is missing {name}")


_load()

SOURCE: Mapping[str, object] = json.loads(_SOURCE_PATH.read_text(encoding="utf-8"))
SCHEMAS_COMMIT = str(SOURCE["schemas_commit"])
UPSTREAM_MAIN = str(SOURCE["main"])


def _pointer(root: Mapping[str, object], ref: str) -> dict[str, object]:
    if ref == "#":
        if isinstance(root, dict):
            return root
        raise KeyError(ref)
    if not ref.startswith("#/"):
        raise KeyError(ref)
    node: object = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise KeyError(ref)
        node = node[part]
    if not isinstance(node, dict):
        raise KeyError(ref)
    return node


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return True
    return math.isfinite(value)


def _is_integer(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def _type_ok(spec: object, instance: object) -> bool:
    if isinstance(spec, list):
        return any(_type_ok(item, instance) for item in spec)
    if spec == "null":
        return instance is None
    if spec == "boolean":
        return isinstance(instance, bool)
    if spec == "string":
        return isinstance(instance, str)
    if spec == "integer":
        return _is_integer(instance)
    if spec == "number":
        return _is_number(instance)
    if spec == "array":
        return isinstance(instance, list)
    if spec == "object":
        return isinstance(instance, dict)
    return False


def _errors(schema: dict[str, object], instance: object, path: str, root: dict[str, object]) -> list[str]:
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref.startswith("#"):
            try:
                target = _pointer(root, ref)
            except KeyError:
                return [f"{path} references an unknown local schema"]
            return _errors(target, instance, path, root)
        external_target = _BY_ID.get(ref)
        if external_target is None:
            return [f"{path} references an unknown schema"]
        return _errors(external_target, instance, path, external_target)

    errors: list[str] = []
    if "type" in schema and not _type_ok(schema["type"], instance):
        return [f"{path} has the wrong type"]
    if "enum" in schema and instance not in schema["enum"]:  # type: ignore[operator]
        errors.append(f"{path} is not an allowed value")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path} is not the required value")
    if isinstance(instance, str):
        minimum = schema.get("minLength")
        maximum = schema.get("maxLength")
        if isinstance(minimum, int) and len(instance) < minimum:
            errors.append(f"{path} is shorter than {minimum}")
        if isinstance(maximum, int) and len(instance) > maximum:
            errors.append(f"{path} is longer than {maximum}")
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and re.search(pattern, instance) is None:
            errors.append(f"{path} does not match the required pattern")
    if _is_number(instance):
        lower = schema.get("minimum")
        upper = schema.get("maximum")
        if isinstance(lower, (int, float)) and not isinstance(lower, bool):
            try:
                below = instance < lower  # type: ignore[operator]
            except (TypeError, OverflowError):
                below = True
            if below:
                errors.append(f"{path} is below the minimum")
        if isinstance(upper, (int, float)) and not isinstance(upper, bool):
            try:
                above = instance > upper  # type: ignore[operator]
            except (TypeError, OverflowError):
                above = True
            if above:
                errors.append(f"{path} is above the maximum")
    if schema.get("type") == "array" or "items" in schema or "minItems" in schema or "maxItems" in schema:
        if not isinstance(instance, list):
            errors.append(f"{path} must be an array")
        else:
            min_items = schema.get("minItems")
            max_items = schema.get("maxItems")
            if isinstance(min_items, int) and len(instance) < min_items:
                errors.append(f"{path} has fewer than {min_items} items")
            if isinstance(max_items, int) and len(instance) > max_items:
                errors.append(f"{path} has more than {max_items} items")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for index, item in enumerate(instance):
                    errors.extend(_errors(item_schema, item, f"{path}[{index}]", root))
    if (
        schema.get("type") == "object"
        or "properties" in schema
        or "required" in schema
        or "additionalProperties" in schema
    ):
        if not isinstance(instance, dict):
            errors.append(f"{path} must be an object")
        else:
            properties = schema.get("properties")
            props = properties if isinstance(properties, dict) else {}
            required = schema.get("required")
            if isinstance(required, list):
                for key in required:
                    if isinstance(key, str) and key not in instance:
                        errors.append(f"{path}.{key} is required")
            if schema.get("additionalProperties") is False:
                allowed = {key for key in props if isinstance(key, str)}
                for key in instance:
                    if key not in allowed:
                        errors.append(f"{path}.{key} is not allowed")
            for key, sub in props.items():
                if isinstance(key, str) and isinstance(sub, dict) and key in instance:
                    errors.extend(_errors(sub, instance[key], f"{path}.{key}", root))
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for sub in all_of:
            if isinstance(sub, dict):
                errors.extend(_errors(sub, instance, path, root))
    if "if" in schema and isinstance(schema["if"], dict):
        if not _errors(schema["if"], instance, path, root):
            then_schema = schema.get("then")
            if isinstance(then_schema, dict):
                errors.extend(_errors(then_schema, instance, path, root))
    one_of = schema.get("oneOf")
    if isinstance(one_of, list):
        matches = 0
        for sub in one_of:
            if isinstance(sub, dict) and not _errors(sub, instance, path, root):
                matches += 1
        if matches != 1:
            errors.append(f"{path} must match exactly one alternative")
    return errors


def _check(schema_name: str, instance: object, *, definition: str | None = None) -> list[str]:
    root = _SCHEMAS[schema_name]
    schema: dict[str, object] = root
    if definition is not None:
        defs = root.get("$defs")
        if not isinstance(defs, dict) or not isinstance(defs.get(definition), dict):
            return [f"missing schema definition {definition}"]
        schema = defs[definition]
    return _errors(schema, instance, "$", root)


def validate_memory_hint(instance: object) -> list[str]:
    return _check("memory_hint.schema.json", instance)


def validate_journal_entry(instance: object) -> list[str]:
    return _check("journal_entry.schema.json", instance)


def validate_verifier_result(instance: object) -> list[str]:
    return _check("verifier_result.schema.json", instance)


def validate_schedule_advice(instance: object) -> list[str]:
    return _check("schedule_advice.schema.json", instance)


def validate_bridge_hints(instance: object) -> list[str]:
    return _check("bridge_cycle_io.schema.json", instance, definition="hintsInput")


def validate_bridge_cycle(instance: object) -> list[str]:
    return _check("bridge_cycle_io.schema.json", instance, definition="cycleOutput")
