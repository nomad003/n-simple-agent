"""Deterministic discovery in explicitly trusted directories only."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from .loader import SkillError, SkillInfo, load_document, read_header


def _documents(root: Path) -> Iterator[Path]:
    if not root.is_dir():
        raise NotADirectoryError(root)
    for directory, children, names in os.walk(root):
        parent = Path(directory)
        children[:] = sorted(
            name for name in children
            if not name.startswith(".") and not (parent / name).is_symlink()
            and (parent / name).resolve() == parent / name
        )
        path = parent / "SKILL.md"
        if "SKILL.md" in names and not path.is_symlink() and path.is_file():
            yield path


class SkillCatalog:
    """Snapshot of public descriptors and their private, host-selected paths."""

    def __init__(self, root: str | Path, *additional_roots: str | Path) -> None:
        entries: dict[str, tuple[SkillInfo, Path]] = {}
        for location in (root, *additional_roots):
            for path in _documents(Path(location).resolve(strict=True)):
                info = read_header(path)
                if info.disable_model_invocation:
                    continue
                if info.name in entries:
                    raise SkillError(f"duplicate skill: {info.name}")
                entries[info.name] = (info, path)
        self._entries = MappingProxyType(entries)
        # A host may require approval even for a read. Do not let a pending load
        # switch to a different catalog after restart. Bodies remain lazy.
        binding = [(name, str(path), info.description) for name, (info, path) in entries.items()]
        identity = json.dumps(sorted(binding), ensure_ascii=False).encode()
        self.version = "skills-v1:" + sha256(identity).hexdigest()

    @property
    def skills(self) -> tuple[SkillInfo, ...]:
        return tuple(self._entries[name][0] for name in sorted(self._entries))

    def load(self, name: str) -> str:
        if name not in self._entries:
            raise SkillError("unknown skill")
        info, path = self._entries[name]
        return load_document(path, info)
