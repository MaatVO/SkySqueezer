"""Job folders and process control.

Each job lives in ``<data>/jobs/<id>/`` with ``job.json`` (spec), ``state.json`` (progress), ``log.txt`` and
``control.json`` (requests from the UI: connections, max workers, pause/cancel). Detached jobs run in their own session
(``setsid``) with stdin/stdout detached, so they survive the SSH session or the web UI being closed.
"""

import getpass
import os
import re
from contextlib import contextmanager
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import cpulimit, netstore, oscompat
from .job import JobSpec
from .paths import jobs_dir, shared_jobs_dir
from .util import read_json, write_json_atomic

ACTIVE = {"starting", "running", "waiting_quota", "waiting_storage", "exporting"}
FINISHED = {"completed", "cancelled"}
START_GRACE = 30  # seconds a just-launched worker counts as alive before its process can be recognised


@contextmanager
def file_lock(path: Path):
    """Exclusive lock between threads and processes (released when the holder dies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)  # umask applies (group-writable when shared)
    try:
        oscompat.lock(fd)
        try:
            yield
        finally:
            oscompat.unlock(fd)
    finally:
        os.close(fd)


LOCK_WAIT = 1.0  # s


def hold_run_lock(job_dir: Path) -> int | None:
    """Taken by the worker for its whole life: a second worker of the same job cannot start. None if held.
    Asking for a job's status holds the lock for an instant too (``run_lock_held``): only a lock that stays held is
    another worker's."""
    fd = os.open(Path(job_dir) / "run.lock", os.O_RDWR | os.O_CREAT, 0o666)
    end = time.monotonic() + LOCK_WAIT
    while True:
        try:
            oscompat.lock(fd, blocking=False)
            return fd
        except BlockingIOError:
            if time.monotonic() > end:
                os.close(fd)
                return None
            time.sleep(0.01)


def run_lock_held(job_dir: Path) -> bool:
    p = Path(job_dir) / "run.lock"
    if not p.exists():
        return False
    fd = os.open(p, os.O_RDWR)
    try:
        oscompat.lock(fd, blocking=False, shared=True)
        oscompat.unlock(fd)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-")[:40] or "job"


def whoami() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no name for this uid
        return str(os.getuid()) if hasattr(os, "getuid") else "unknown"


def absolute_paths(spec: JobSpec) -> JobSpec:
    """Folders as absolute paths, in place: ``~`` in a shared job would be the home of whoever resumes it."""
    o, dl = spec.output, spec.download
    o.directory = str(Path(o.directory).expanduser().absolute())
    if o.target_store:
        o.target_store = str(Path(o.target_store).expanduser().absolute())
    if dl.spool_dir:
        dl.spool_dir = str(Path(dl.spool_dir).expanduser().absolute())
    return spec


def _folders(spec: JobSpec) -> list[str]:
    """Every folder the job writes to."""
    o = spec.output
    return [p for p in (o.directory, o.target_store, spec.download.spool_dir) if p]


def create_job(spec: JobSpec) -> Path:
    from . import __version__

    absolute_paths(spec)

    jid = f"{datetime.now():%Y%m%d-%H%M%S}-{_slug(spec.output.name)}"
    d = jobs_dir() / jid
    n = 1
    while d.exists():
        n += 1
        d = jobs_dir() / f"{jid}-{n}"
    d.mkdir(parents=True)
    write_json_atomic(d / "job.json", {"id": d.name, "created": datetime.now().isoformat(timespec="seconds"),
                                       "app_version": __version__, "created_by": whoami(), "storage": netstore.needed(_folders(spec)),
                                       "spec": spec.to_dict()})
    write_json_atomic(d / "state.json", {"status": "created", "units_done": []})
    write_json_atomic(d / "control.json", {"connections": spec.download.connections})
    return d


JOB_FILES = ("job.json", "state.json", "control.json", "log.txt", "worker.out", "run.lock", "launch.lock")


def planted_links(job_dir: Path) -> list[str]:
    """Files of a job folder that are symlinks. In a shared jobs folder a group member could point one at a file
    of the account that resumes the job, which would then write into it: such a job is refused."""
    return [n for n in JOB_FILES if (Path(job_dir) / n).is_symlink()]


def open_nofollow(path: Path):
    """Open for appending, refusing a symlink (shared jobs folder: see ``planted_links``)."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o666)
    return os.fdopen(fd, "a", buffering=1)


def resolve(job: str | Path) -> Path:
    p = Path(job)
    if (p / "job.json").exists():
        return p
    d = jobs_dir() / str(job)
    if (d / "job.json").exists():
        return d
    matches = [x for x in jobs_dir().iterdir() if x.name.startswith(str(job)) or x.name.endswith(str(job))]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"job {job} not found" + (f" (ambiguous: {len(matches)} matches)" if matches else ""))


def worker_of(pid: int | None, job_dir: Path) -> bool | None:
    """Whether process ``pid`` is a worker of this job (``... _worker <job folder>``); None when it cannot be told
    (no /proc). The PID comes from state.json, which a member of a shared jobs folder can edit: only a real worker
    of the job may be counted as it, or signalled."""
    if not pid:
        return False
    try:
        args = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="ignore").split("\0")
    except FileNotFoundError:
        return False if Path("/proc/self").exists() else None
    except (OSError, ValueError):
        return None
    if "_worker" not in args:
        return False
    try:
        me = Path(job_dir).resolve()
        return any(a and Path(a).resolve() == me for a in args[args.index("_worker") + 1:])
    except OSError:
        return False


def pid_alive(pid: int | None, job_dir: Path) -> bool:
    if not pid or not _pid_exists(pid):
        return False
    w = worker_of(pid, job_dir)
    return True if w is None else w


def _pid_exists(pid) -> bool:
    """Whether a process exists; one of another account (a shared jobs folder) exists too."""
    return oscompat.pid_exists(pid)


def status(job_dir: Path) -> dict:
    job_dir = Path(job_dir)
    meta = read_json(job_dir / "job.json", {}, dict)
    st = read_json(job_dir / "state.json", {}, dict)
    s = dict(st)
    s.setdefault("status", "interrupted")  # state.json lost or damaged: the job can be resumed
    if not isinstance(s.get("units_done"), list):
        s["units_done"] = []
    s["id"] = job_dir.name
    s["dir"] = str(job_dir)
    s["created"] = meta.get("created")
    s["created_by"] = meta.get("created_by")
    s["storage"] = netstore.recorded(meta)
    s["spec"] = meta.get("spec") if isinstance(meta.get("spec"), dict) else {}
    s["max_workers"] = cpulimit.wanted(job_dir, s["spec"])
    if not s["spec"]:
        s["status"] = "unreadable"
        s["error"] = "job.json is missing or damaged: this job cannot run (delete it)"
    if links := planted_links(job_dir):
        s["status"] = "unreadable"
        s["error"] = f"{', '.join(links)} in the job folder is a symbolic link: refused, as a safety measure"
    since = time.time() - (st.get("launched_at") or 0)
    just_launched = st.get("status") == "starting" and 0 <= since < START_GRACE
    alive = run_lock_held(job_dir) or pid_alive(st.get("pid"), job_dir) or (
        just_launched and _pid_exists(st.get("pid")))
    if st.get("status") in ACTIVE and not alive:
        s["status"] = "interrupted"  # process died without recording a final state
    s["alive"] = alive
    return s


def list_jobs() -> list[dict]:
    out = []
    for d in sorted(jobs_dir().iterdir(), reverse=True):
        if (d / "job.json").exists():
            try:
                out.append(status(d))
            except Exception as e:  # noqa: BLE001 - one broken job folder must not hide the others
                out.append({"id": d.name, "dir": str(d), "status": "unreadable", "spec": {}, "alive": False,
                            "error": f"{type(e).__name__}: {e}"})
    return out


def _self_cmd() -> list[str]:
    if os.environ.get("APPIMAGE"):  # AppImage: relaunch the image file, not its temporary mount
        return [os.environ["APPIMAGE"]]
    if getattr(sys, "frozen", False):  # PyInstaller single-file executable
        return [sys.executable]
    return [sys.executable, "-m", "skysqueezer"]


def launch(job_dir: Path) -> int:
    """Start the job as a detached background process; returns its PID."""
    job_dir = Path(job_dir)
    with file_lock(job_dir / "launch.lock"):  # two clicks on Resume start one worker
        return _launch(job_dir)


def clear_action(job_dir: Path) -> None:
    """Forget the last pause or cancel, which would stop the job again as soon as it resumes."""
    ctl = read_json(Path(job_dir) / "control.json", {}, dict)
    if ctl.pop("action", None) is not None:
        write_json_atomic(Path(job_dir) / "control.json", ctl)


def _launch(job_dir: Path) -> int:
    st = status(job_dir)
    if st.get("status") == "unreadable":
        raise RuntimeError(st["error"])
    if st["alive"]:
        raise RuntimeError(f"job {job_dir.name} is already running (pid {st['pid']})")
    if st.get("status") == "completed":
        raise RuntimeError(f"job {job_dir.name} is already completed")
    clear_action(job_dir)
    out = open_nofollow(job_dir / "worker.out")
    env = dict(os.environ)
    env.update(cpulimit.pool_env(cpulimit.wanted(job_dir)))
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"  # the worker unpacks its own copy; it outlives the parent
    p = subprocess.Popen(_self_cmd() + ["_worker", str(job_dir)], stdin=subprocess.DEVNULL, stdout=out,
                         stderr=subprocess.STDOUT, close_fds=True, cwd=str(job_dir), env=env,
                         **oscompat.detached_popen_kwargs())
    write_json_atomic(job_dir / "state.json", {**read_json(job_dir / "state.json", {}, dict),
                                               "status": "starting", "pid": p.pid, "launched_at": time.time(),
                                               "run_by": whoami()})
    out.close()
    return p.pid


def run_foreground(job_dir: Path, verbose: bool = False) -> str:
    from .engine import setup_logging

    job_dir = Path(job_dir)
    st = status(job_dir)
    if st.get("status") == "completed":
        return "completed"
    # launch() records the PID it spawned; in a PyInstaller binary that is the bootloader, our parent
    if st["alive"] and st.get("pid") not in (os.getpid(), os.getppid()):
        raise RuntimeError(f"job {job_dir.name} is already running (pid {st['pid']})")
    lock = hold_run_lock(job_dir)
    if lock is None:  # another worker of this job is running: leave its state alone
        raise RuntimeError(f"job {job_dir.name} is already running")
    try:
        log = setup_logging(job_dir, to_stdout=verbose)
        with cpulimit.CpuLimit(job_dir, log):
            if (st.get("spec") or {}).get("source") == "cds":
                from .sources.cds.engine import CdsEngine as Engine
            else:
                from .engine import Engine
            return _run_with_storage(lambda: Engine(job_dir, log))
    finally:
        os.close(lock)


STORAGE_TRIES = 10  # runs in a row that a storage error ended without one more unit done


def _run_with_storage(make) -> str:
    """Run the job. When its network storage is lost, wait until it is back, then run it again: it resumes from its
    last committed unit."""
    tries, done = 0, -1
    while True:
        eng = make()
        status = eng.run()
        if status != "waiting_storage":
            return status
        n = len(eng.state["units_done"])
        tries, done = (tries + 1 if n == done else 1), n
        if tries > STORAGE_TRIES:
            eng.save_state(status="failed", pid=None, message="",
                           error=eng.state.get("error") or "the storage keeps disconnecting")
            return "failed"
        status = eng.wait_storage()
        if status:
            return status


def record_key(job_dir: Path, name: str | None, why: str | None = None) -> None:
    """Record in job.json the key (by name; never the secret) the job runs with from now on, who chose it and when.
    ``why``: set when the worker switched by itself (``download.rotate_keys``)."""
    meta = read_json(Path(job_dir) / "job.json", None, dict)
    if not meta or not isinstance(meta.get("spec"), dict):
        raise ValueError(f"job {Path(job_dir).name}: job.json is missing or damaged")
    meta["spec"].setdefault("download", {})["key"] = name
    runs = meta.get("runs") if isinstance(meta.get("runs"), list) else []
    run = {"by": whoami(), "key": name, "at": datetime.now().isoformat(timespec="seconds")}
    if why:
        run["auto"] = why
    runs.append(run)
    meta["runs"] = runs[-50:]
    write_json_atomic(Path(job_dir) / "job.json", meta)


def set_control(job_dir: Path, **kw) -> None:
    ctl = read_json(Path(job_dir) / "control.json", {}, dict)
    ctl.update(kw)
    write_json_atomic(Path(job_dir) / "control.json", ctl)


def stop(job_dir: Path, action: str = "pause", wait: float = 0) -> bool:
    """Ask a running job to stop after the unit it is processing (``action``: pause or cancel)."""
    job_dir = Path(job_dir)
    st = status(job_dir)
    set_control(job_dir, action=action)
    if not st["alive"]:
        if action == "cancel" and st.get("status") != "completed":
            if (st.get("spec") or {}).get("source") == "cds" and (job_dir / "requests.json").exists():
                from .sources.cds.engine import dismiss_waiting

                try:  # no worker to do it: remove the requests still waiting on the CDS here
                    dismiss_waiting(job_dir)
                except Exception:  # noqa: BLE001  (an unreachable CDS must not block the cancel)
                    pass
            write_json_atomic(job_dir / "state.json", {**read_json(job_dir / "state.json", {}, dict),
                                                       "status": "cancelled", "pid": None})
        return False
    # the worker also reads the action from control.json within seconds (the only way to reach a worker of another
    # account); the signal only makes it quicker, and goes only to a process proven to be this job's worker
    # (not on Windows, where os.kill terminates the process at once instead of asking it to stop)
    w = worker_of(st.get("pid"), job_dir)
    if not oscompat.WINDOWS and (w or (w is None and shared_jobs_dir() is None)):
        try:
            os.kill(st["pid"], signal.SIGTERM)
        except (PermissionError, ProcessLookupError):
            pass
    t = time.time()
    while wait and time.time() - t < wait and pid_alive(st["pid"], job_dir):
        time.sleep(0.5)
    return True


def is_store(p: Path) -> bool:
    """Whether ``p`` is a Zarr or Icechunk store, so deleting a job's outputs never removes another folder (in a
    shared jobs folder, job.json can be edited by any group member)."""
    p = Path(p)
    if p.is_symlink() or not p.is_dir():
        return False
    if p.suffix == ".zarr":
        return (p / "zarr.json").is_file()
    if p.suffix == ".icechunk":
        return (p / "refs").is_dir() or (p / "snapshots").is_dir() or (p / "repo").is_file()
    return False


def _store_attrs(p: Path) -> dict:
    """The root attributes of a Zarr or Icechunk store (``{}`` when they cannot be read)."""
    try:
        if p.suffix == ".zarr":
            return read_json(p / "zarr.json", {}, dict).get("attributes") or {}
        import zarr

        from .store import open_repo

        repo = open_repo(p)
        if repo is None:
            return {}
        return dict(zarr.open_group(repo.readonly_session("main").store, mode="r").attrs)
    except Exception:  # noqa: BLE001 - unreadable: not provably the job's
        return {}


def owned_store(p: Path, job_id: str, job_dir: Path | None = None) -> bool:
    """Whether ``p`` is a store this job wrote, so that it may be deleted: a Zarr or Icechunk store (``is_store``)
    whose attributes name the job (it made the store, or extended it) and, with ``job_dir``, owned by the account
    that owns the job folder. job.json and state.json can be edited by any member of a shared jobs folder; without
    this, a job pointed at a colleague's store would delete it under the colleague's account."""
    p = Path(p)
    if not is_store(p):
        return False
    if job_dir is not None and hasattr(os, "getuid"):
        try:
            if p.stat().st_uid != Path(job_dir).stat().st_uid:
                return False
        except OSError:
            return False
    a = _store_attrs(p)
    return a.get("edh_job_id") == job_id or job_id in (a.get("edh_extensions") or {})


def delete(job_dir: Path, outputs: bool = False) -> None:
    job_dir = Path(job_dir)
    st = status(job_dir)
    if st["alive"]:
        raise RuntimeError("stop the job first")
    spec = JobSpec.from_dict(st["spec"]) if st.get("spec") else None
    if spec:  # temporary chunks live outside the job folder
        spec.remove_spool(job_dir.name, job_dir)
    if spec and spec.source == "cds" and st.get("status") != "completed":
        from .sources.cds.engine import dismiss_waiting

        try:  # requests of a paused job are still in the CDS queue
            dismiss_waiting(job_dir)
        except Exception:  # noqa: BLE001 - no network or key: the job must be deletable all the same
            pass
    extends = bool(spec) and spec.output.target_mode == "extend"
    if extends:  # the store is another job's: only what this one left half done is taken back
        from . import applog, store

        try:  # an unreachable store is put right by the next job that extends it (``store.undo_abandoned``)
            repo = store.open_repo(spec.icechunk_path) if spec.icechunk_path.is_dir() else None
            if repo is not None and owned_store(spec.icechunk_path, job_dir.name, job_dir):
                store.undo_extension(repo, job_dir.name)
        except Exception as e:  # noqa: BLE001 - a damaged store: the job must be deletable all the same
            applog.log.warning(f"could not take back the extension of {spec.icechunk_path}: {e}")
    elif spec:
        from . import store

        for s in spec.stores():  # killed while it was creating them
            shutil.rmtree(store.creating(s.icechunk_path, job_dir.name), ignore_errors=True)
    if outputs and spec and not extends:
        for p in (p for s in spec.stores() for p in (s.icechunk_path, s.zarr_path)):
            if p.exists() and owned_store(p, job_dir.name, job_dir):
                shutil.rmtree(p)
    shutil.rmtree(job_dir)
