"""A closed, provider-neutral subset of JSON Schema for tool inputs."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TypeAlias

ToolArguments: TypeAlias = Mapping[str, Any]


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return freeze_object(value)
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("expected a finite JSON value")


def freeze_object(value: ToolArguments) -> ToolArguments:
    """Detach definitions and proposals before exposing them to any callback."""
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise ValueError("expected a JSON object with string keys")
    return MappingProxyType({key: _freeze(item) for key, item in value.items()})


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return json_object(value)
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def json_object(value: ToolArguments) -> dict[str, Any]:
    """Produce an independent, wire-friendly copy of a frozen object."""
    return {key: _plain(item) for key, item in value.items()}


_SCALARS = {
    "string": (str,), "boolean": (bool,), "integer": (int,),
    "number": (int, float), "null": (type(None),),
}
_BOUNDS = {
    "string": ("minLength", "maxLength"),
    "array": ("minItems", "maxItems"),
    "integer": ("minimum", "maximum"),
    "number": ("minimum", "maximum"),
}


def _check_schema(node: Any, path: str) -> None:
    """Normalize closed objects and reject constraints we cannot enforce."""
    if not isinstance(node, dict):
        raise TypeError(f"{path}: expected a schema object")
    kind = node.get("type")
    if not isinstance(kind, str) or not isinstance(node.get("description", ""), str):
        raise TypeError(f"{path}: invalid type or description")
    allowed = {"type", "description"}
    if kind == "object":
        allowed.update(("properties", "required", "additionalProperties"))
        props = node.setdefault("properties", {})
        required = node.get("required", [])
        extra = node.setdefault("additionalProperties", False)
        if not isinstance(props, dict) or extra is not False:
            raise ValueError(f"{path}: expected properties and additionalProperties=false")
        if (
            not isinstance(required, list)
            or any(not isinstance(key, str) or key not in props for key in required)
            or len(set(required)) != len(required)
        ):
            raise ValueError(f"{path}: invalid required fields")
        for key, child in props.items():
            _check_schema(child, f"{path}.{key}")
    elif kind == "array":
        allowed.add("items")
        _check_schema(node.get("items"), f"{path}[]")
    elif kind in _SCALARS:
        allowed.add("enum")
        if "enum" in node:
            choices = node["enum"]
            if (
                not isinstance(choices, list) or not choices
                or any(type(item) not in _SCALARS[kind] for item in choices)
                or len(set(choices)) != len(choices)
            ):
                raise ValueError(f"{path}: invalid enum")
    else:
        raise ValueError(f"{path}: unsupported schema type {kind!r}")

    if kind in _BOUNDS:
        low, high = _BOUNDS[kind]
        allowed.update((low, high))
        for key in (low, high):
            if key not in node:
                continue
            value = node[key]
            if type(value) not in (int, float) or (
                kind in ("array", "string") and (type(value) is not int or value < 0)
            ):
                raise ValueError(f"{path}: invalid {key}")
        if low in node and high in node and node[low] > node[high]:
            raise ValueError(f"{path}: inverted bounds")
    if unknown := node.keys() - allowed:
        raise ValueError(f"{path}: unsupported schema keywords: {sorted(unknown)}")


def _validate(schema: ToolArguments, value: Any, path: str) -> None:
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: expected object")
        props = schema["properties"]
        for key in schema.get("required", ()):
            if key not in value:
                raise ValueError(f"{path}.{key}: required")
        for key, item in value.items():
            if key not in props:
                raise ValueError(f"{path}.{key}: unexpected field")
            _validate(props[key], item, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, (tuple, list)):
            raise ValueError(f"{path}: expected array")
        for index, item in enumerate(value):
            _validate(schema["items"], item, f"{path}[{index}]")
    elif type(value) not in _SCALARS[kind]:  # bool is not a JSON integer.
        raise ValueError(f"{path}: expected {kind}")
    elif type(value) is float and not math.isfinite(value):
        raise ValueError(f"{path}: expected a finite number")
    elif "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: not in enum")
    if kind in _BOUNDS:
        low, high = _BOUNDS[kind]
        size = len(value) if kind in ("string", "array") else value
        if (low in schema and size < schema[low]) or (high in schema and size > schema[high]):
            raise ValueError(f"{path}: outside allowed bounds")


_TEXT_SCHEMA = freeze_object({
    "type": "object", "properties": {"argument": {"type": "string"}},
    "required": ["argument"], "additionalProperties": False,
})


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Model-visible metadata only. Omit parameters for the original text API."""

    name: str
    description: str
    parameters: ToolArguments | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name.strip() != self.name:
            raise ValueError("tool requires a non-empty name without surrounding whitespace")
        if not isinstance(self.description, str):
            raise TypeError("tool description must be text")
        if self.parameters is not None:
            schema = json_object(freeze_object(self.parameters))
            if schema.get("type") != "object":
                raise ValueError("tool parameters must describe an object")
            _check_schema(schema, self.name)
            object.__setattr__(self, "parameters", freeze_object(schema))

    def json_schema(self) -> dict[str, Any]:
        return json_object(self.parameters or _TEXT_SCHEMA)

    def validate(self, arguments: ToolArguments) -> None:
        """Enforce exactly the schema advertised to the model; never coerce values."""
        _validate(self.parameters or _TEXT_SCHEMA, arguments, self.name)
