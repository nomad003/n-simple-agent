"""Explicit local skill discovery and on-demand loading."""
from .discovery import SkillCatalog
from .loader import SkillError, SkillInfo
from .plugin import skills_plugin

__all__ = ["SkillCatalog", "SkillError", "SkillInfo", "skills_plugin"]
