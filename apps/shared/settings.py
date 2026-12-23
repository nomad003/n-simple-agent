"""Host settings, independent of the delivery protocol and optional HTTP libraries."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class Settings:
    model: str = ""
    api_key: str = field(default="", repr=False)
    api_base: str = field(default="https://api.openai.com/v1", repr=False)
    session_dir: Path | None = None
    trace_file: Path | None = None
    skills_dir: Path | None = None
    memory_db: Path | None = None
    memory_writes: bool = False
    max_steps: int = 8
    max_input_tokens: int = 128_000 - 8_192  # Leave space for output and estimation error.
    timeout: float = 120.0
    context_turns: int | None = None

    def __post_init__(self) -> None:
        if bool(self.model.strip()) != bool(self.api_key.strip()):
            raise ValueError("set both LLM_MODEL and LLM_API_KEY, or use offline mode")
        if self.model and not self.model.strip():
            raise ValueError("invalid LLM_MODEL")
        if not self.api_key.isascii() or not self.api_key.isprintable() or " " in self.api_key:
            raise ValueError("invalid LLM_API_KEY")
        url = urlsplit(self.api_base)
        if (
            not url.hostname or url.username is not None or url.query or url.fragment
            or url.port == 0 or any(c.isspace() for c in self.api_base)
            or url.scheme not in ("http", "https")
            or (url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"))
        ):
            raise ValueError("LLM_API_BASE must be HTTPS or a local HTTP endpoint")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("AGENT_TIMEOUT must be finite and positive")
        if self.max_steps < 1 or self.max_input_tokens < 1:
            raise ValueError("invalid step or input limit")
        if self.context_turns is not None and self.context_turns < 0:
            raise ValueError("invalid history limit")
        if self.memory_writes and self.memory_db is None:
            raise ValueError("AGENT_MEMORY_WRITES requires AGENT_MEMORY_DB")
        if self.trace_file is not None:
            trace = self.trace_file.resolve()
            if self.memory_db is not None and trace == self.memory_db.resolve():
                raise ValueError("trace and memory must use different files")
            if self.session_dir is not None and trace.is_relative_to(self.session_dir.resolve()):
                raise ValueError("put telemetry outside the session directory")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, offline: bool = False) -> Settings:
        values = os.environ if env is None else env

        def path(name: str) -> Path | None:
            raw = values.get(name, "").strip()
            return Path(raw).expanduser() if raw else None

        writes = values.get("AGENT_MEMORY_WRITES", "0").lower()
        if writes not in ("0", "1", "true", "false"):
            raise ValueError("AGENT_MEMORY_WRITES must be true or false")
        base = None if offline else values.get("LLM_API_BASE", "").strip()
        model = "" if offline else values.get("LLM_MODEL", "").strip()
        if base and not model:
            raise ValueError("LLM_API_BASE requires LLM_MODEL and LLM_API_KEY")
        turns = values.get("AGENT_CONTEXT_TURNS")
        defaults = cls()
        return cls(
            model=model,
            api_key="" if offline else values.get("LLM_API_KEY", "").strip(),
            api_base=base or defaults.api_base,
            session_dir=path("AGENT_SESSION_DIR"),
            trace_file=path("AGENT_TRACE_FILE"),
            skills_dir=path("AGENT_SKILLS_DIR"),
            memory_db=path("AGENT_MEMORY_DB"),
            memory_writes=writes in ("1", "true"),
            max_steps=int(values.get("AGENT_MAX_STEPS", defaults.max_steps)),
            max_input_tokens=int(values.get("AGENT_MAX_INPUT_TOKENS", defaults.max_input_tokens)),
            timeout=float(values.get("AGENT_TIMEOUT", defaults.timeout)),
            context_turns=int(turns) if turns else None,
        )
