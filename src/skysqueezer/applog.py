"""The app's own log: what happened before something went wrong, kept on disk.

``setup("app")`` (the interface on your computer) or ``setup("agent")`` (the server side of an SSH connection)
writes ``<data dir>/logs/<name>.log``, rotated at 2 MB, three old files kept. It records the start (version,
platform), uncaught exceptions in any thread or in the event loop, backend calls that fail or take long, pages
that connect and go, why the app quit, and event-loop stalls. A hard crash (segfault, abort in a C library)
writes every thread's Python stack to ``<name>.crash.log`` (faulthandler); ``kill -USR1 <pid>`` writes it too,
for an app that hangs. Download jobs keep their own log next to the job.

No API keys, tokens or request arguments are logged: method names, timings and error messages only.
"""

import asyncio
import faulthandler
import logging
import logging.handlers
import os
import platform
import signal
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger("sks")
STALL_S = 2.0  # an event loop busy this long is logged: the page cannot be answered meanwhile
SLOW_CALL_S = 5.0  # backend calls slower than this are logged

_state: dict = {}


def logs_dir() -> Path:
    from .paths import data_dir

    d = data_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path(name: str = "app") -> Path:
    return logs_dir() / f"{name}.log"


def setup(name: str = "app") -> Path | None:
    """Log to ``<data dir>/logs/<name>.log`` from now on (once per process). Returns the file, or None when the
    folder cannot be written (the app then runs without a log)."""
    if "file" in _state:
        return _state["file"]
    try:
        f = path(name)
        h = logging.handlers.RotatingFileHandler(f, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        _state["file"] = None
        return None
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(h)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "asyncssh", "urllib3", "botocore", "aiobotocore", "fsspec", "numcodecs",
                  "watchfiles", "uvicorn.access", "engineio", "socketio", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _state["file"] = f
    _crash_file(name)
    _hooks()
    from . import __version__

    frozen = " (packaged)" if getattr(sys, "frozen", False) else ""
    log.info("---- start %s %s%s: Python %s, %s, pid %d", name, __version__, frozen, platform.python_version(),
             platform.platform(), os.getpid())
    return f


def _crash_file(name: str):
    try:
        fh = open(logs_dir() / f"{name}.crash.log", "a", encoding="utf-8")  # noqa: SIM115 - open for the process
    except OSError:
        return
    fh.write(f"\n---- {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}\n")
    fh.flush()
    _state["crash"] = fh  # faulthandler writes to the file descriptor: it must stay open
    faulthandler.enable(file=fh, all_threads=True)
    if hasattr(signal, "SIGUSR1") and threading.current_thread() is threading.main_thread():
        try:
            faulthandler.register(signal.SIGUSR1, file=fh, all_threads=True, chain=False)
        except (ValueError, OSError, RuntimeError):
            pass


def _hooks():
    prev = sys.excepthook

    def excepthook(tp, val, tb):
        if not issubclass(tp, KeyboardInterrupt):
            log.critical("uncaught exception", exc_info=(tp, val, tb))
        prev(tp, val, tb)

    sys.excepthook = excepthook
    prev_t = threading.excepthook

    def thread_hook(args):
        if args.exc_type is not SystemExit:
            log.error("uncaught exception in thread %s", getattr(args.thread, "name", "?"),
                      exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        prev_t(args)

    threading.excepthook = thread_hook


def loop_exception(loop, context):
    """For ``loop.set_exception_handler``: a task that failed with nobody awaiting it."""
    exc = context.get("exception")
    log.error("event loop: %s", context.get("message", "error"),
              exc_info=(type(exc), exc, exc.__traceback__) if exc else None)
    loop.default_exception_handler(context)


async def watch_loop(interval: float = 0.5):
    """Log event-loop stalls (a busy loop cannot answer the browser; long ones drop the page)."""
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(loop_exception)
    while True:
        t = time.monotonic()
        await asyncio.sleep(interval)
        lag = time.monotonic() - t - interval
        if lag > STALL_S:
            log.warning("event loop stalled for %.1f s", lag)


class timed:
    """``with timed("plan"):`` logs a failure (with traceback) or a call slower than ``SLOW_CALL_S``."""

    def __init__(self, what: str):
        self.what = what

    def __enter__(self):
        self.t = time.monotonic()
        return self

    def __exit__(self, tp, val, tb):
        dt = time.monotonic() - self.t
        if tp is not None and not issubclass(tp, (asyncio.CancelledError, GeneratorExit)):
            log.warning("%s failed after %.1f s: %s", self.what, dt, val, exc_info=(tp, val, tb))
        elif dt > SLOW_CALL_S:
            log.info("%s took %.1f s", self.what, dt)
        return False
