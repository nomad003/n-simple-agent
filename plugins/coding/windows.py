"""Own a Windows shell's entire process tree, including children holding output pipes."""
from __future__ import annotations

import sys
from collections.abc import Callable

if sys.platform == "win32":
    import ctypes
    from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR, LPVOID

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (LPVOID, LPCWSTR)
    kernel.CreateJobObjectW.restype = HANDLE
    kernel.OpenProcess.argtypes = (DWORD, BOOL, DWORD)
    kernel.OpenProcess.restype = HANDLE
    kernel.AssignProcessToJobObject.argtypes = (HANDLE, HANDLE)
    kernel.AssignProcessToJobObject.restype = BOOL
    kernel.TerminateJobObject.argtypes = (HANDLE, DWORD)
    kernel.TerminateJobObject.restype = BOOL
    kernel.CloseHandle.argtypes = (HANDLE,)
    kernel.CloseHandle.restype = BOOL

    def bind_job(pid: int) -> Callable[[], None]:
        """Assign before the PowerShell bootstrap is allowed to read a command."""
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        process = kernel.OpenProcess(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
        try:
            if not process or not kernel.AssignProcessToJobObject(job, process):
                error = ctypes.get_last_error()
                kernel.CloseHandle(job)
                raise ctypes.WinError(error)
        finally:
            if process:
                kernel.CloseHandle(process)

        def terminate() -> None:
            kernel.TerminateJobObject(job, 1)
            kernel.CloseHandle(job)

        return terminate
