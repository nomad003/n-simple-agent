"""Short-lived, approval-gated local shell. A working directory is not a sandbox."""
from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from agent_runtime import ToolArguments

from .files import MAX_BYTES, MAX_LINES, Workspace

WINDOWS = sys.platform == "win32"
SHELL = "powershell" if WINDOWS else "bash"
# Only these complete, literal commands are safe without a user decision. No prefix
# checks, arguments supplied by the model, shell expressions or command splitting.
_INSPECT = (
    ("Get-Location", "(Get-Location).Path", "$PWD.Path", "pwd", "Get-ChildItem",
     "Get-ChildItem -Name", "Get-ChildItem -Force", "Get-ChildItem -Force -Name", "ls", "dir")
    if WINDOWS else ("pwd", "ls", "ls -a", "ls -l", "ls -la")
)
_INSPECTIONS = {s.lower(): s for s in _INSPECT}


def inspection(command: str) -> str | None:
    command = command.strip()
    return _INSPECTIONS.get(command.lower() if WINDOWS else command)


def _environment() -> dict[str, str]:
    # Do not export host credentials, provider variables, profile hooks or PYTHONPATH.
    names = {
        "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC",
        "PATHEXT", "PROGRAMFILES", "PROGRAMFILES(X86)", "TEMP", "TMP", "TMPDIR", "LANG",
        "LC_ALL", "LC_CTYPE", "APPDATA", "LOCALAPPDATA", "VIRTUAL_ENV",
    }
    return {k: v for k, v in os.environ.items() if k.upper() in names}


def executable() -> Path:
    # Never discover a shell via the project directory or a relative PATH entry.
    if WINDOWS:
        pwsh = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PowerShell/7/pwsh.exe"
        if pwsh.is_absolute() and pwsh.is_file():
            return pwsh
        system = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        if not system.is_absolute():
            raise ValueError("invalid Windows system directory")
        return system / "System32/WindowsPowerShell/v1.0/powershell.exe"
    return Path("/bin/bash")


def _tail(buffer: bytearray, truncated: bool) -> str:
    # The rolling byte window may start in the middle of a UTF-8 code point.
    if truncated:
        start = 0
        while start < len(buffer) and 0x80 <= buffer[start] < 0xC0:
            start += 1
        del buffer[:start]
    text = buffer.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_BYTES:
        text = encoded[-MAX_BYTES:].decode("utf-8", errors="ignore")
        truncated = True
    lines = text.splitlines(keepends=True)
    if truncated or len(lines) > MAX_LINES:
        text = "[Earlier output truncated]\n" + "".join(lines[-MAX_LINES:])
    return text or "(no output)"


async def _drain(stream: asyncio.StreamReader, buffer: bytearray) -> bool:
    truncated = False
    while chunk := await stream.read(16384):
        buffer.extend(chunk)
        if len(buffer) > MAX_BYTES:
            truncated = True
            del buffer[:-MAX_BYTES]
    return truncated


def _cleanup(pid: int) -> Callable[[], None]:
    if sys.platform == "win32":
        from .windows import bind_job

        return bind_job(pid)

    def terminate() -> None:
        with suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)

    return terminate


# Read the script only after the host has attached the process to its cleanup job.
# Sending UTF-8 via stdin avoids command-line quoting issues and leaves child stdin at EOF.
_POWERSHELL = """
$utf8 = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $utf8
[Console]::InputEncoding = $utf8
$OutputEncoding = $utf8
$source = [Console]::In.ReadToEnd()
if ($source) {
    # Check $? inside the block; Windows PowerShell resets it on return from dot-sourcing.
    $status = 'if (-not $?) { if ($LASTEXITCODE) { exit $LASTEXITCODE }; exit 1 }'
    try { . ([scriptblock]::Create($source + "`n;`n" + $status)) }
    catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }
}
"""


async def execute(workspace: Workspace, shell: Path, args: ToolArguments) -> str:
    workspace.check_root()
    command = args["command"]
    trusted = inspection(command)
    timeout = args.get("timeout", 60)
    if not command.strip() or "\0" in command:
        return "Error: empty or invalid shell command"
    env = _environment()
    if WINDOWS:
        argv = [str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _POWERSHELL]
    else:
        argv = [str(shell), "--noprofile", "--norc", "-c", "--", trusted or command]
        if trusted:
            env["PATH"] = os.defpath
    process = None
    terminate = None
    output = bytearray()
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=workspace.root, env=env, start_new_session=not WINDOWS,
            stdin=asyncio.subprocess.PIPE if WINDOWS else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        terminate = _cleanup(process.pid)
        if process.stdout is None:
            raise RuntimeError("missing output pipe")
        async with asyncio.timeout(timeout):
            if process.stdin is not None:
                process.stdin.write((trusted or command).encode("utf-8"))
                await process.stdin.drain()
                process.stdin.close()
            truncated = await _drain(process.stdout, output)
            code = await process.wait()
        result = _tail(output, truncated)
        return result if code == 0 else f"{result}\n[Command exited with code {code}]"
    except TimeoutError:
        return f"{_tail(output, len(output) == MAX_BYTES)}\n[Command timed out after {timeout}s]"
    except OSError as exc:
        return f"Error: {SHELL} unavailable ({type(exc).__name__})"
    finally:
        if terminate is not None:
            terminate()
        if process is not None:
            if process.returncode is None:
                with suppress(ProcessLookupError, PermissionError):
                    process.kill()
            # Keep draining after termination, including on task cancellation; otherwise
            # a full pipe can prevent the asyncio process transport from closing.
            if process.stdin is not None:
                process.stdin.close()
            with suppress(TimeoutError, OSError):
                async with asyncio.timeout(3):
                    if process.stdout is not None and not process.stdout.at_eof():
                        await _drain(process.stdout, output)
                    await process.wait()
