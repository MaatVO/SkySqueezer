"""Max workers: the most CPU cores one job may use, for a computer shared with other work.

A job runs many threads that size themselves by the machine (its own pool, zarr, Icechunk's runtime, Blosc, BLAS), so
limiting the pools one by one leaks: asked for 4 cores, they peaked at 6. Linux can instead bind the whole process to
N cores: every thread, also those a library starts later, shares them, and the number can change while the job runs.
macOS and Windows have no such call here: there the pools are limited through the environment when a run starts, which
is approximate.

The number is ``download.max_workers`` in the job's spec, replaced by ``max_workers`` in ``control.json`` once it is
changed for a job (0: no limit).
"""

import os
import threading
import time
from pathlib import Path

from .util import read_json

POLL_S = 2.0
HARD = hasattr(os, "sched_setaffinity")  # Linux
POOL_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKIO_WORKER_THREADS", "ZARR_THREADING__MAX_WORKERS")


def available() -> int:
    """Cores this process may use at most (a cpuset or ``taskset`` may already give it fewer than the machine has)."""
    return len(os.sched_getaffinity(0)) if HARD else os.cpu_count() or 1


def parse(v) -> int | None:
    """A limit as stored in job files, which people edit: None for "no limit" and for anything unusable."""
    try:
        return int(v) if v and int(v) > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def wanted(job_dir: Path, spec: dict | None = None) -> int | None:
    """The limit a job has now: the one set on the job, else the one it was created with."""
    ctl = read_json(Path(job_dir) / "control.json", {}, dict)
    if "max_workers" in ctl:
        return parse(ctl["max_workers"])
    if spec is None:
        spec = read_json(Path(job_dir) / "job.json", {}, dict).get("spec")
    download = spec.get("download") if isinstance(spec, dict) else None
    return parse(download.get("max_workers")) if isinstance(download, dict) else None


def pool_env(n: int | None) -> dict:
    """Environment for a new worker where the process cannot be bound to cores."""
    return {} if HARD or not n else dict.fromkeys(POOL_VARS, str(n))


def _busy() -> dict[int, tuple[int, int]]:
    """Core -> (busy, total) ticks since boot."""
    out = {}
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            name, *v = line.split()
            if name.startswith("cpu") and name[3:].isdigit():
                t = [int(x) for x in v[:8]]
                out[int(name[3:])] = (sum(t) - t[3] - t[4], sum(t))  # idle and iowait are not busy
    except (OSError, ValueError, IndexError):
        pass
    return out


def choose(allowed: set[int], current: set[int], n: int, sample_s: float = 0.5) -> set[int]:
    """``n`` cores out of ``allowed``: some of the ``current`` ones when the limit goes down, else those plus the
    least busy others, so that two limited jobs, or a colleague's, do not end up on the same cores."""
    n = min(n, len(allowed))
    keep = current & allowed if current != allowed else set()  # not limited so far: nothing to keep
    if len(keep) >= n:
        return set(sorted(keep)[:n])
    a = _busy()
    time.sleep(sample_s)
    b = _busy()

    def load(c):
        if c not in a or c not in b:
            return 0.0
        return (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1])
    return keep | set(sorted(allowed - keep, key=lambda c: (load(c), c))[:n - len(keep)])


def bind(cores: set[int]) -> None:
    """Bind every thread of this process to ``cores``. New threads start with the binding of the thread that makes
    them, so this repeats until it finds none left on other cores."""
    for _ in range(20):
        moved = 0
        for t in os.listdir("/proc/self/task"):
            try:
                if os.sched_getaffinity(int(t)) != cores:
                    os.sched_setaffinity(int(t), cores)
                    moved += 1
            except ProcessLookupError:  # the thread ended meanwhile
                pass
        if not moved:
            return


class CpuLimit:
    """Keeps this process within its job's limit for the length of a ``with`` block, following changes."""

    def __init__(self, job_dir: Path, log):
        self.dir, self.log = Path(job_dir), log
        self.spec = read_json(self.dir / "job.json", {}, dict).get("spec") or {}
        self.limit: int | None = None
        self._stop = threading.Event()

    def __enter__(self):
        if HARD:
            self.allowed = set(os.sched_getaffinity(0))
            self.cores = set(self.allowed)
            self.update()
            self._thread = threading.Thread(target=self._watch, name="cpu-limit", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if HARD:
            self._stop.set()
            self._thread.join()
            if self.cores != self.allowed:
                self._bind(self.allowed)

    def _watch(self):
        while not self._stop.wait(POLL_S):
            self.update()

    def _bind(self, cores: set[int]) -> bool:
        try:
            bind(cores)
        except OSError as e:
            self.log.warning(f"could not limit the CPU cores: {e}")
            return False
        self.cores = cores
        return True

    def update(self) -> None:
        try:
            n = wanted(self.dir, self.spec)
        except OSError:  # the jobs folder is out of reach for a moment (NFS): keep the limit, ask again
            return
        if n == self.limit:
            return
        self.limit = n  # also when it fails below: said once, tried again at the next change
        if n is None or n >= len(self.allowed):
            if self._bind(set(self.allowed)):
                self.log.info(f"max workers: no limit (all {len(self.allowed)} CPU cores)" if n is None else
                              f"max workers: {n} (this computer gives the job {len(self.allowed)} CPU cores)")
            return
        cores = choose(self.allowed, self.cores, n)
        if self._bind(cores):
            self.log.info(f"max workers: {n} of {len(self.allowed)} CPU cores "
                          f"({', '.join(map(str, sorted(cores)))})")
