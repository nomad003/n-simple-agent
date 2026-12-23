"""Build a tool inventory once per plugin scope, never in the model loop."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Generic, TypeVar

from .permissions import ToolPermission
from .schema import ToolArguments, ToolSpec

_Input = TypeVar("_Input", str, ToolArguments)


@dataclass(frozen=True, slots=True)
class Tool(Generic[_Input]):
    spec: ToolSpec
    execute: Callable[[_Input], Awaitable[str]]
    permission: ToolPermission = ToolPermission.ALLOW
    version: str = "1"  # Bump when the meaning of a persisted proposal changes.


class ToolRegistry:
    """One name, one binding. Only specs are exposed for model discovery."""

    def __init__(self, tools: Iterable[Tool[Any]]) -> None:
        entries: dict[str, Tool[Any]] = {}
        for tool in tools:
            if not isinstance(tool, Tool) or not isinstance(tool.spec, ToolSpec):
                raise TypeError("expected a Tool with a ToolSpec")
            name = tool.spec.name
            if not callable(tool.execute):
                raise TypeError("tool requires a callable executor")
            if not isinstance(tool.permission, ToolPermission):
                raise TypeError("tool permission must be a ToolPermission")
            if not isinstance(tool.version, str) or not tool.version.strip():
                raise ValueError("tool version must be non-empty text")
            if name in entries:
                raise ValueError(f"duplicate tool: {name}")
            entries[name] = tool
        self._entries = MappingProxyType(entries)
        self.specs = tuple(
            tool.spec for tool in entries.values() if tool.permission is not ToolPermission.DENY
        )

    def resolve(self, name: str) -> Tool[Any]:
        if name not in self._entries:
            raise ValueError(f"unknown tool: {name}")
        return self._entries[name]
