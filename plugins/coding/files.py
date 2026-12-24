"""Workspace-bound UTF-8 file operations. Never interpret a model path as a shell expression."""
from __future__ import annotations

import asyncio
import codecs
import os
import re
import stat
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from agent_runtime import ToolArguments, ToolDenied

MAX_BYTES = 50 * 1024
MAX_LINES = 2000
MAX_FILE = 4 * 1024 * 1024
_PRIVATE = {
    ".git", ".agent", ".ssh", ".aws", ".gnupg", ".netrc", ".npmrc", ".pypirc", ".kube", ".pi",
    "auth.json", "providers.toml", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
}
_DEVICES = re.compile(r"(?:con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[1-9¹²³])", re.IGNORECASE)


class FileProblem(ValueError):
    """A recoverable tool error, with no private text from the file or OS."""


def _blocked(part: str) -> bool:
    name = part.casefold()
    return (
        name in _PRIVATE or name.startswith((".env", "secrets.", "credentials."))
        or name.endswith((".key", ".pem", ".pfx", ".p12"))
        or ":" in part or part.endswith((".", " "))
        or bool(_DEVICES.fullmatch(part.partition(".")[0].rstrip()))
    )


def _text(data: bytes) -> str:
    if b"\x00" in data:
        raise FileProblem("expected UTF-8 text, not a binary file")
    return data.decode("utf-8")


def _page(file: BinaryIO, offset: int, limit: int) -> str:
    # Skip and read in bounded pieces even for a very long line or growing file.
    size = os.fstat(file.fileno()).st_size
    for _ in range(offset - 1):
        while file.tell() < size:
            piece = file.readline(min(MAX_BYTES, size - file.tell()))
            if not piece:
                raise FileProblem("file changed while reading")
            if piece.endswith(b"\n"):
                break
        else:
            raise FileProblem("offset beyond end of file")
    start = file.tell()
    if offset > 1 and start >= size:
        raise FileProblem("offset beyond end of file")
    data = bytearray()
    lines = 0
    while lines < min(limit, MAX_LINES) and file.tell() < size:
        line = file.readline(min(MAX_BYTES + 1 - len(data), size - file.tell()))
        if not line:
            break
        if len(data) + len(line) > MAX_BYTES:
            if not lines:
                raise FileProblem(f"line {offset} exceeds the 50 KiB read limit")
            break
        data.extend(line)
        lines += 1
    text = _text(bytes(data))
    if start == 0:
        text = text.removeprefix("\ufeff")
    if start + len(data) < size:
        text += f"\n[More content. Use offset={offset + lines} to continue.]"
    return text


def _edit(data: bytes, edits: Sequence[ToolArguments]) -> bytes:
    if len(data) > MAX_FILE:
        raise FileProblem("file too large for edit")
    original = _text(data).removeprefix("\ufeff")
    normalized = original.replace("\r\n", "\n")
    newline = "\r\n" if "\r\n" in original else "\n"
    changes: list[tuple[int, int, str]] = []
    for i, edit in enumerate(edits):
        old = edit["oldText"].replace("\r\n", "\n")
        start = normalized.find(old)
        if start < 0 or normalized.find(old, start + 1) >= 0:
            raise FileProblem(f"edits[{i}].oldText must match exactly once; nothing changed")
        replacement = edit["newText"].replace("\r\n", "\n").replace("\n", newline)
        changes.append((start, start + len(old), replacement))

    # Map sorted LF offsets back to the original in one pass. Don't rewrite the
    # rest of a mixed-ending file or build a regex from large model inputs.
    extra = 0
    crlf = original.find("\r\n")

    def original_offset(index: int) -> int:
        nonlocal extra, crlf
        while 0 <= crlf < index + extra:
            extra += 1
            crlf = original.find("\r\n", crlf + 2)
        return index + extra

    parts: list[str] = []
    cursor = 0
    for start, end, replacement in sorted(changes):
        if start + extra < cursor:
            raise FileProblem("overlapping edits; nothing changed")
        parts.extend((original[cursor:original_offset(start)], replacement))
        cursor = original_offset(end)
    parts.append(original[cursor:])
    bom = codecs.BOM_UTF8 if data.startswith(codecs.BOM_UTF8) else b""
    updated = bom + "".join(parts).encode("utf-8")
    if data == updated:
        raise FileProblem("edits would not change the file")
    return updated


class Workspace:
    """One host-selected local directory. Not an OS sandbox for approved commands."""

    def __init__(self, root: str | Path, protected: Iterable[Path] = ()) -> None:
        self.root = Path(root).resolve(strict=True)
        self._identity = self.root.stat()
        if not stat.S_ISDIR(self._identity.st_mode):
            raise NotADirectoryError("workspace root must be a directory")
        self._protected = tuple(path.resolve() for path in protected)
        self._mutating = asyncio.Lock()
        # An approval from another directory (or a replaced root) is not transferable.
        scope = f"{self.root}\0{self._identity.st_dev}\0{self._identity.st_ino}"
        self.version = "workspace-v1:" + sha256(os.fsencode(scope)).hexdigest()

    def check_root(self) -> None:
        if not os.path.samestat(self.root.lstat(), self._identity):
            raise ToolDenied("workspace root changed")

    def path(self, raw: str) -> Path:
        path = Path(raw)
        if not raw.strip() or "\0" in raw or ".." in PureWindowsPath(raw).parts:
            raise ToolDenied("invalid workspace path")
        if path.anchor:
            if not path.is_absolute() or not path.is_relative_to(self.root):
                raise ToolDenied("outside the workspace")
            path = path.relative_to(self.root)
        if not path.parts or any(_blocked(part) for part in path.parts):
            raise ToolDenied("protected path")
        target = self.root / path
        if any(target.is_relative_to(item) for item in self._protected):
            raise ToolDenied("protected host data")
        return target

    def _check(self, path: Path) -> os.stat_result | None:
        self.check_root()
        current = self.root
        for part in path.relative_to(self.root).parts:
            current /= part
            try:
                info = current.lstat()
            except FileNotFoundError:
                return None
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ToolDenied("links are not allowed")
            if current == path:
                if stat.S_ISDIR(info.st_mode):
                    raise FileProblem("expected a file, not a directory")
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ToolDenied("expected a regular file without hard links")
            elif not stat.S_ISDIR(info.st_mode):
                raise FileProblem("parent is not a directory")
            if os.name == "nt" and current.resolve(strict=True) != current:
                raise ToolDenied("path aliases are not allowed")
        return info

    @staticmethod
    @contextmanager
    def _open(path: Path, info: os.stat_result | None) -> Iterator[BinaryIO]:
        if info is None:
            raise FileProblem("file not found")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags | getattr(os, "O_NONBLOCK", 0)), "rb") as file:
            if not os.path.samestat(info, os.fstat(file.fileno())):
                raise ToolDenied("file changed during open")
            yield file

    def _replace(self, path: Path, content: bytes, info: os.stat_result | None) -> None:
        if len(content) > MAX_FILE or b"\0" in content:
            raise FileProblem("expected a text file of at most 4 MiB")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._check(path)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                file.write(content)
            if info is not None:
                temporary.chmod(info.st_mode & 0o777)
            current = self._check(path)
            if info is None:
                unchanged = current is None
            else:
                unchanged = (
                    current is not None and os.path.samestat(info, current)
                    and info.st_size == current.st_size and info.st_mtime_ns == current.st_mtime_ns
                )
            if not unchanged:
                raise FileProblem("file changed during update; read it again")
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _run(self, name: str, args: ToolArguments) -> str:
        path = self.path(args["path"])
        try:
            info = self._check(path)
            if name == "read":
                with self._open(path, info) as file:
                    return _page(file, args.get("offset", 1), args.get("limit", MAX_LINES))
            if name == "edit":
                with self._open(path, info) as file:
                    content = _edit(file.read(MAX_FILE + 1), args["edits"])
            elif name == "write":
                content = args["content"].encode("utf-8")
            else:
                raise ValueError("unknown file operation")
            self._replace(path, content, info)
            return f"{name} succeeded: {args['path']} ({len(content)} bytes)"
        except ToolDenied:
            raise
        except FileProblem as exc:
            return f"Error: {exc}"
        except UnicodeError:
            return "Error: expected UTF-8 text"
        except OSError as exc:
            return f"Error: {type(exc).__name__}"

    async def read(self, args: ToolArguments) -> str:
        return await asyncio.to_thread(self._run, "read", args)

    async def mutate(self, name: str, args: ToolArguments) -> str:
        async with self._mutating:
            # Cancelling the awaiter cannot interrupt an OS write. Keep the lease until it ends.
            worker = asyncio.create_task(asyncio.to_thread(self._run, name, args))
            cancelled = None
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError as exc:
                    cancelled = exc
            result = worker.result()
            if cancelled is not None:
                raise cancelled
            return result
