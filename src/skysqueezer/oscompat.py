"""What differs between POSIX and Windows: file locks, telling whether a process exists, detaching a process.

POSIX uses ``fcntl.flock`` (advisory, whole file). Windows has no ``fcntl``: ``msvcrt.locking`` takes a mandatory
lock on a byte range, so the lock is put on one byte far past the end of the file, where it never blocks reading
or writing the file's content.
"""

import os
import subprocess
import sys
import time

WINDOWS = sys.platform == "win32"

if WINDOWS:
    import msvcrt
else:
    import fcntl

_LOCK_OFFSET = 1 << 30  # Windows: the locked byte, beyond any file this app locks


def lock(fd: int, blocking: bool = True, shared: bool = False) -> None:
    """Exclusive lock on the open file ``fd`` (released by ``unlock``, closing it, or the holder dying).
    Without ``blocking``, raises ``BlockingIOError`` when another holder has it. ``shared``: compatible with other
    shared locks (not on Windows, where every lock is exclusive)."""
    if not WINDOWS:
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if blocking else fcntl.LOCK_NB))
        return
    while True:
        try:
            _win_lock(fd, msvcrt.LK_NBLCK)
            return
        except OSError:
            if not blocking:
                raise BlockingIOError("file is locked") from None
            time.sleep(0.05)


def unlock(fd: int) -> None:
    if not WINDOWS:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    try:
        _win_lock(fd, msvcrt.LK_UNLCK)
    except OSError:
        pass


def _win_lock(fd: int, mode: int) -> None:
    pos = os.lseek(fd, 0, os.SEEK_CUR)
    os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
    try:
        msvcrt.locking(fd, mode, 1)
    finally:
        os.lseek(fd, pos, os.SEEK_SET)


def pid_exists(pid: int) -> bool:
    """Whether process ``pid`` exists; one of another account exists too."""
    if not pid:
        return False
    if not WINDOWS:
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False
    # os.kill on Windows does not probe: signal 0 is CTRL_C_EVENT, any other value terminates the process
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: exists, not ours
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return True
        return code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def detached_popen_kwargs() -> dict:
    """Popen arguments for a process that outlives its parent, its terminal and its SSH session."""
    if WINDOWS:
        return {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}
