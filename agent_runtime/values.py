"""Snapshot JSON values shared by model requests, tool contracts and durable facts."""
from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any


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


def freeze_object(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Detach a document and recursively reject non-JSON values."""
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise ValueError("expected a JSON object with string keys")
    return MappingProxyType({key: _freeze(item) for key, item in value.items()})


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return json_object(value)
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def json_object(value: Mapping[str, Any]) -> dict[str, Any]:
    """Produce an independent, wire-friendly copy of a frozen object."""
    return {key: _plain(item) for key, item in value.items()}
