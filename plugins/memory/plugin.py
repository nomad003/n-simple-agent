"""Bind memory to one authenticated principal, never to model-supplied arguments."""
from __future__ import annotations

import json
import logging
import sqlite3
from hashlib import sha256

from agent_runtime import (
    ContextNote,
    ModelContext,
    Plugin,
    Tool,
    ToolArguments,
    ToolPermission,
    ToolSpec,
    UserMessage,
)

from .store import MAX_KEY, MAX_VALUE, MemoryStore, check_scope

logger = logging.getLogger(__name__)


def _write_tools(store: MemoryStore, owner: str) -> tuple[Tool[ToolArguments], ...]:
    # A pending write must not be resumed against a different owner or database.
    scope = json.dumps([str(store.path), owner]).encode()
    version = "memory-v1:" + sha256(scope).hexdigest()
    key = {"type": "string", "minLength": 1, "maxLength": MAX_KEY}
    value = {"type": "string", "minLength": 1, "maxLength": MAX_VALUE}
    save = ToolSpec("memory_save", "Save or replace one fact only at the user's request.", {
        "type": "object", "properties": {"key": key, "value": value},
        "required": ["key", "value"],
    })
    forget = ToolSpec("memory_forget", "Forget one saved key only at the user's request.", {
        "type": "object", "properties": {"key": key}, "required": ["key"],
    })

    async def remember(args: ToolArguments) -> str:
        await store.remember(owner, args["key"], args["value"])
        return "Memory saved."

    async def remove(args: ToolArguments) -> str:
        deleted = await store.forget(owner, args["key"])
        return "Memory removed." if deleted else "Memory not found."

    return (
        Tool(save, remember, permission=ToolPermission.REQUIRE_APPROVAL, version=version),
        Tool(forget, remove, permission=ToolPermission.REQUIRE_APPROVAL, version=version),
    )


def memory_plugin(
    store: MemoryStore, *, user_id: str, limit: int = 3, priority: int = 5,
    allow_writes: bool = False,
) -> Plugin:
    """Recall only matches for the current question, as optional reference data."""
    check_scope(user_id, limit)
    if type(allow_writes) is not bool:
        raise TypeError("allow_writes must be a boolean")
    if type(priority) is not int:
        raise TypeError("memory priority must be an integer")

    async def recall(view: ModelContext) -> ContextNote | None:
        query = next((m.text for m in reversed(view.messages) if isinstance(m, UserMessage)), "")
        if not query:
            return None
        try:
            matches = await store.search(user_id, query, limit=limit)
        except sqlite3.Error as exc:
            # Recall is optional. Explicit mutations must instead surface any error.
            logger.warning("memory recall unavailable: %s", type(exc).__name__)
            return None
        if not matches:
            return None
        facts = {item.key: item.value for item in matches}
        return ContextNote("Saved facts: " + json.dumps(facts, ensure_ascii=False), priority)

    tools = _write_tools(store, user_id) if allow_writes else ()
    return Plugin("memory", tools=tools, before_model=recall)
