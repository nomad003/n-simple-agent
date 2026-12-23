"""Progressive disclosure through a budgeted catalog and one governed read tool."""
from __future__ import annotations

import asyncio

from agent_runtime import (
    ContextNote,
    ModelContext,
    Plugin,
    Tool,
    ToolArguments,
    ToolSpec,
)

from .discovery import SkillCatalog


def skills_plugin(catalog: SkillCatalog, *, priority: int = 10) -> Plugin:
    """Advertise names and descriptions, not paths, file contents or new permissions."""
    skills = catalog.skills
    if not skills:
        return Plugin("skills")
    note = ContextNote(
        "Available skills (load_skill):\n" + "\n".join(
            f"- {s.name}: {s.description}" for s in skills
        ),
        priority=priority,
    )
    spec = ToolSpec("load_skill", "Read one available SKILL.md by name when relevant.", {
        "type": "object",
        "properties": {"name": {"type": "string", "enum": [s.name for s in skills]}},
        "required": ["name"],
    })

    def describe(view: ModelContext) -> ContextNote | None:
        return note if any(tool.name == spec.name for tool in view.tools) else None

    async def load(args: ToolArguments) -> str:
        return await asyncio.to_thread(catalog.load, args["name"])

    tool = Tool(spec, load, version=catalog.version)
    return Plugin("skills", tools=(tool,), before_model=describe)
