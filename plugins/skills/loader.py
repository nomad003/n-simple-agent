"""Read a bounded SKILL.md header separately from the on-demand document."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

_HEADER_LIMIT = 8192
_DOCUMENT_LIMIT = 128 * 1024
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class SkillError(ValueError):
    """Invalid, unavailable or ambiguous skill."""


@dataclass(frozen=True, slots=True)
class SkillInfo:
    name: str
    description: str
    disable_model_invocation: bool = False


def _scalar(value: str) -> str:
    if value.startswith('"'):
        parsed = json.loads(value)
        if not isinstance(parsed, str):
            raise SkillError("expected quoted text")
        return parsed
    if value.startswith("'"):
        if len(value) < 2 or not value.endswith("'"):
            raise SkillError("unterminated single-quoted text")
        return value[1:-1].replace("''", "'")
    return value


def _header(file: BinaryIO) -> SkillInfo:
    # This is a small frontmatter dialect, not a YAML object loader. Unknown
    # metadata (including allowed-tools) never grants permissions or runs code.
    if file.readline(_HEADER_LIMIT + 1).decode("utf-8-sig").strip() != "---":
        raise SkillError("expected a frontmatter header")
    fields: dict[str, str] = {}
    block = False
    while True:
        remaining = _HEADER_LIMIT - file.tell()
        if remaining <= 0 or not (raw := file.readline(remaining + 1)) or len(raw) > remaining:
            raise SkillError("missing or oversized frontmatter")
        line = raw.decode("utf-8").rstrip("\r\n")
        if line == "---":
            break
        if not line.strip() or line.startswith("#"):
            continue
        if line[0].isspace():
            if block:
                fields["description"] += " " + line.strip()
            continue
        key, colon, value = line.partition(":")
        key, value = key.strip(), value.strip()
        block = False
        if not colon or key in fields:
            raise SkillError("invalid or repeated frontmatter field")
        if key not in ("name", "description", "disable-model-invocation"):
            continue
        block = key == "description" and value in ("|", "|-", ">", ">-")
        fields[key] = "" if block else _scalar(value)

    name = fields.get("name", "")
    description = " ".join(fields.get("description", "").split())
    disabled = fields.get("disable-model-invocation", "false").lower()
    if len(name) > 64 or not _NAME.fullmatch(name):
        raise SkillError("expected a lowercase, hyphen-separated skill name, up to 64 characters")
    if not description or len(description) > 1024:
        raise SkillError("expected a description of 1 to 1024 characters")
    if disabled not in ("true", "false"):
        raise SkillError("disable-model-invocation must be true or false")
    return SkillInfo(name, description, disabled == "true")


def read_header(path: Path) -> SkillInfo:
    try:
        with path.open("rb") as file:
            return _header(file)
    except (OSError, ValueError) as exc:
        raise SkillError(f"invalid skill at {path}: {exc}") from exc


def load_document(path: Path, expected: SkillInfo) -> str:
    """Re-check the discovered file and its metadata, then read the full Markdown."""
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            raise SkillError("invalid skill path")
        with path.open("rb") as file:
            data = file.read(_DOCUMENT_LIMIT + 1)
        snapshot = BytesIO(data)
        if _header(snapshot) != expected:
            raise SkillError("skill metadata changed")
        if len(data) > _DOCUMENT_LIMIT or not data[snapshot.tell():].strip():
            raise SkillError("empty or oversized skill")
        return data.decode("utf-8-sig")
    except (OSError, ValueError, RuntimeError) as exc:
        raise SkillError(f"cannot load skill {expected.name}; check file and rediscover") from exc
