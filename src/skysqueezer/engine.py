"""Download engine: runs one job (in the foreground or as a detached worker process).

Pipeline (same design as the original ``edh_daily.py``, generalised):

* async downloaders (N connections, adjustable while running) fetch every needed source chunk exactly
  once into a spool directory, a few units ahead of processing (bounded by spool size and free disk);
* a processor thread waits until a unit's chunks are all present, decodes them, cuts the selection,
  aggregates time, writes the unit into the Icechunk repository and commits; then deletes spool chunks
  no later unit needs;
* progress, request usage and completed units are persisted, so a job can be paused, killed or crash and
  resume where it stopped. When every unit is committed the repository is exported to a plain Zarr.
"""

import asyncio
import json
import logging
import os
import shutil
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import zarr

from . import catalog, chunking, keys, netstore, partial, quota, regrid, sources, store
from .aggregate import bitround, reduce_periods
from .http import EDHClient, Fatal, KeyRefused, QuotaReached, QuotaUsedUp
from .job import JobSpec
from .planner import Plan, Unit, VarPlan, combined_summary, store_plans
from .util import human_bytes, read_json, write_json_atomic

MAX_CONNECTIONS = 64
SERVER_RECHECK_S = 3600  # while waiting because the server says the quota is used up: how often to ask it again
ROTATE_RECHECK_S = 60  # while waiting for the quota with rotate_keys: how often to look for a key added since
TAGS = ("", "_regridded")  # ends of the state flags of a job's first and second store (``JobSpec.stores``)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Limiter:
    """A semaphore whose capacity can change while tasks are waiting."""

    def __init__(self, n: int):
        self.capacity = max(1, min(MAX_CONNECTIONS, int(n)))
        self.active = 0
        self.cond = asyncio.Condition()

    async def set(self, n: int):
        async with self.cond:
            self.capacity = max(1, min(MAX_CONNECTIONS, n))
            self.cond.notify_all()

    async def __aenter__(self):
        async with self.cond:
            await self.cond.wait_for(lambda: self.active < self.capacity)
            self.active += 1

    async def __aexit__(self, *exc):
        async with self.cond:
            self.active -= 1
            self.cond.notify_all()


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


@dataclass
class Store:
    """One store a job writes, while it is finished."""
    spec: JobSpec  # its own paths and grid
    plans: list  # one per dataset (several in a combined job)
    repo: object
    tag: str


class Engine:
    copy_repo = None  # the regridded copy's repository, when the job saves both grids

    def __init__(self, job_dir: Path, log: logging.Logger | None = None):
        self.dir = Path(job_dir)
        meta = read_json(self.dir / "job.json", None, dict)
        if meta is None or not isinstance(meta.get("spec"), dict):
            raise FileNotFoundError(self.dir / "job.json")
        self.job_id = self.dir.name  # never from job.json: the id names folders that get deleted
        self.spec = JobSpec.from_dict(meta["spec"])
        o = self.spec.output
        if o.target_mode == "extend":
            o.keep_icechunk = True  # never delete the repository being extended
            o.export_zarr = o.export_zarr or self.spec.zarr_path.exists()  # keep its companion Zarr current
        self.log = log or logging.getLogger("edh")
        self.state_path = self.dir / "state.json"
        self.state = read_json(self.state_path, {}, dict)
        self.state.setdefault("units_done", [])
        self.state.setdefault("requests_job", 0)
        self.state.setdefault("bytes_job", 0)
        self.storage = netstore.recorded(meta)  # the network mounts the job's folders are on
        self.stop_event = threading.Event()
        self.stop_reason = None
        self.errors: list[str] = []
        self._state_lock = threading.Lock()

    # ---------------------------------------------------------------- state
    def save_state(self, **kw):
        with self._state_lock:
            self.state.update(kw)
            self.state["updated_at"] = now_iso()
            write_json_atomic(self.state_path, self.state)

    def activity(self, force: bool = False, **kw):
        """What the job is doing right now (``state["activity"]``: stage, downloads, the unit being processed,
        the export), for the job card. Parts set to None are dropped. Written at most once a second unless
        ``force``: progress callbacks may call it per chunk."""
        if not hasattr(self, "_act_lock"):
            self._act_lock, self._act, self._act_t = threading.Lock(), {}, 0.0
        with self._act_lock:
            for k, v in kw.items():
                if v is None:
                    self._act.pop(k, None)
                else:
                    self._act[k] = v
            now = time.time()
            if not force and now - self._act_t < 1.0:
                return
            self._act_t = now
            snap = json.loads(json.dumps(self._act, default=str))
        self.save_state(activity=snap)

    def control(self) -> dict:
        return read_json(self.dir / "control.json", {}, dict)

    def control_stop(self) -> None:
        """A pause or cancel asked through control.json. A worker of another account (shared jobs folder)
        cannot be signalled, so this is how it learns that it should stop."""
        action = self.control().get("action")
        if action in ("pause", "cancel"):
            self.request_stop(action)
        elif self.storage and netstore.missing(self.storage):
            self.request_stop("storage")

    def request_stop(self, reason: str):
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def stopped_status(self) -> str:
        """The job's status after a stop."""
        return {"cancel": "cancelled", "quota": "paused_quota", "storage": "waiting_storage"}.get(
            self.stop_reason, "paused")

    def failed(self, e: Exception) -> str:
        """Record why the run ended. Losing the network storage is not a failure: the job waits for it (``runner``)."""
        error = f"{type(e).__name__}: {e}"
        if self.storage and (self.stop_reason == "storage" or netstore.is_io_error(e) or netstore.lost(self.storage)):
            self.log.warning(f"lost the output storage ({e})")
            self.save_state(status="waiting_storage", error=error)
            return "waiting_storage"
        self.log.exception(f"job failed: {e}")
        self.save_state(status="failed", pid=None, error=error)
        return "failed"

    def wait_storage(self) -> str | None:
        """Wait for the network storage. None when it is back, else the status of a job stopped meanwhile."""
        self.stop_event.clear()  # from here on it means a signal (pause)
        self.stop_reason = None
        self.log.warning("waiting for the storage: " + ", ".join(m["point"] for m in self.storage))
        self.save_state(status="waiting_storage", pid=os.getpid(), message="", activity={})
        if netstore.wait_back(self.storage, lambda: self.stop_event.is_set() or self.control().get("action")):
            self.log.info("the storage is back; continuing")
            return None
        self.stop_reason = self.control().get("action") or self.stop_reason
        status = self.stopped_status()
        self.withdraw(status)
        self.log.info(f"stopped ({status})")
        self.save_state(status=status, pid=None, error=None, message=f"stopped: {self.stop_reason}")
        return status

    def withdraw(self, status: str) -> None:
        """Called when a job is stopped while it waits for its storage."""

    # ---------------------------------------------------------------- run
    def run(self) -> str:
        spec = self.spec
        self.save_state(status="starting", pid=os.getpid(), started_at=now_iso(), error=None, message="", activity={"stage": "planning"})
        signal.signal(signal.SIGTERM, lambda *_: self.request_stop(self.control().get("action", "pause")))
        signal.signal(signal.SIGINT, lambda *_: self.request_stop("pause"))
        try:
            netstore.require(self.storage)
            if self._done_before():
                return "completed"
            src = sources.require_jobs(spec.source)
            self.key = keys.get_key(spec.download.key, src.id)
            self.counter = keys.counter(self.key, self._limit(self.key))
            if self._rotating() and not self._usable(self.key):  # out of requests before the run starts
                nxt = self._next_key()
                if nxt:
                    self._switch(nxt, self._why_out(self.key))
            if spec.combined:
                return self._run_parts()
            info = catalog.dataset_info(spec)
            url = info["url"]
            ds = catalog.load_dataset(url, self.key.secret, counter=self.counter, info=info)
            self.plan = plan = Plan(spec, ds)
            for w in plan.warnings:
                self.log.warning(w)
            s = plan.summary()
            self.log.info(f"plan: {s['requests']} requests, ~{human_bytes(s['download_bytes_est'])} to download, "
                          f"{len(plan.units)} units, outputs {s['outputs']}, space {s['space']}")
            self.save_state(units_total=len(plan.units), plan=s, requests_total=plan.n_requests,
                            connections=self.control().get("connections", spec.download.connections))
            self._open_repo()
            done = set(self.state["units_done"])
            if len(done) < len(plan.units):
                self.save_state(status="running")
                asyncio.run(self._pipeline())
            if self.errors:
                raise Fatal("; ".join(self.errors[:3]))
            if self.stop_event.is_set() and len(set(self.state["units_done"])) < len(plan.units):
                status = self.stopped_status()
                self.log.info(f"stopped ({status}); {len(self.state['units_done'])}/{len(plan.units)} units done")
                self.save_state(status=status, pid=None, message=f"stopped: {self.stop_reason}")
                return status
            return self._finish()
        except Exception as e:  # noqa: BLE001
            return self.failed(e)
        finally:
            if hasattr(self, "counter"):
                self.counter.flush()

    # ---------------------------------------------------------------- keys (download.rotate_keys)
    def _limit(self, k: keys.ApiKey) -> int | None:
        return None if k.quota is None else int(k.quota * self.spec.download.quota_safety)

    def _rotating(self) -> bool:
        return bool(self.spec.download.rotate_keys) and self.key.quota is not None

    def _refused(self) -> set[str]:
        """Fingerprints of keys Earth Data Hub refused this month (kept in state.json, so a resume skips them)."""
        month = quota.month_key()
        return {fp for fp, m in (self.state.get("keys_refused") or {}).items() if m == month}

    def _usable(self, k: keys.ApiKey) -> bool:
        """Whether a key has requests left this month by this app's count, and was not refused this month."""
        if k.fingerprint in self._refused():
            return False
        limit = self._limit(k)
        return limit is None or quota.used(k.fingerprint) < limit

    def _why_out(self, k: keys.ApiKey) -> str:
        if k.fingerprint in self._refused():
            return f"Earth Data Hub refused key '{k.name}' this month"
        return f"key '{k.name}' reached its limit ({self._limit(k):,} requests this month)"

    def _next_key(self) -> keys.ApiKey | None:
        """The next key (of the account running the job) to continue with: ``rotate_pool`` order, else the Keys
        page order; one with requests left, never one with the same secret as the current key."""
        mine = keys.list_keys(self.key.provider)
        pool = self.spec.download.rotate_pool
        if pool:
            by = {k.name: k for k in mine}
            mine = [by[n] for n in pool if n in by]
        seen = {self.key.fingerprint}
        for k in mine:
            if k.fingerprint in seen:
                continue
            seen.add(k.fingerprint)
            if self._usable(k):
                return k
        return None

    def _switch(self, k: keys.ApiKey, why: str, client: EDHClient | None = None) -> None:
        """Continue with key ``k``: its own request count and limit; recorded in job.json and state.json."""
        from .runner import record_key

        old = self.key
        self.counter.flush()
        self.key, self.counter = k, keys.counter(k, self._limit(k))
        if client is not None:  # no await in between: no request goes out with one key's secret and other's count
            client.secret, client.counter = k.secret, self.counter
        self.spec.download.key = k.name
        try:
            record_key(self.dir, k.name, why)
        except (OSError, ValueError) as e:
            self.log.warning(f"could not record the key in job.json: {e}")
        switches = list(self.state.get("key_switches") or [])
        switches.append({"from": old.name, "to": k.name, "at": now_iso(), "why": why})
        self.save_state(key=k.name, key_switches=switches[-50:])
        self.log.warning(f"{why}: continuing with key '{k.name}'")

    def _run_parts(self) -> str:
        """A combined job: every part (dataset) in turn into the same repository, then one export.

        All parts are planned first and must agree on time axis and grid, so nothing is downloaded for a
        combination that cannot be stored. ``units_done`` holds job-wide unit numbers (part ``i`` starts at the
        sum of the earlier parts' units), so the progress and a resume work as for one dataset."""
        spec = self.spec
        plans = []
        for i in range(len(spec.parts)):
            ps = spec.part_spec(i)
            info = catalog.dataset_info(ps)
            ds = catalog.load_dataset(info["url"], self.key.secret, counter=self.counter, info=info)
            plans.append(Plan(ps, ds))
        why = store.parts_compatible(plans)
        if why:
            raise Fatal(f"cannot combine these datasets: {why}")
        self.plans = plans
        bases = [sum(len(p.units) for p in plans[:i]) for i in range(len(plans))]
        total = sum(len(p.units) for p in plans)
        for i, p in enumerate(plans):
            for w in p.warnings:
                self.log.warning(f"{p.spec.dataset}: {w}")
            s = p.summary()
            self.log.info(f"plan part {i + 1}/{len(plans)} {p.spec.dataset}: {s['requests']} requests, "
                          f"~{human_bytes(s['download_bytes_est'])} to download, {len(p.units)} units, "
                          f"outputs {s['outputs']}, space {s['space']}")
        self.save_state(units_total=total, plan=combined_summary(plans), parts_total=len(plans),
                        requests_total=sum(p.n_requests for p in plans),
                        connections=self.control().get("connections", spec.download.connections))
        self.plan = plans[0]
        self._open_repo()
        extend = spec.output.target_mode == "extend"
        for i, p in enumerate(plans):
            self.part, self.plan, self.unit_base = i, p, bases[i]
            if i and not extend:
                for repo, view in zip(self._repos(), store_plans(p)):
                    store.add_part(repo, view, self.job_id, i)
            done = {u for u in self.state["units_done"] if bases[i] <= u < bases[i] + len(p.units)}
            if len(done) < len(p.units):
                self.log.info(f"part {i + 1}/{len(plans)}: {p.spec.dataset} ({', '.join(spec.parts[i].variables)})")
                self.save_state(status="running", part=i, part_dataset=p.spec.dataset)
                asyncio.run(self._pipeline())
            if self.errors:
                raise Fatal("; ".join(self.errors[:3]))
            if self.stop_event.is_set() and len(set(self.state["units_done"])) < total:
                status = self.stopped_status()
                self.log.info(f"stopped ({status}); {len(self.state['units_done'])}/{total} units done")
                self.save_state(status=status, pid=None, message=f"stopped: {self.stop_reason}")
                return status
        return self._finish()

    def _exported(self, tag: str, spec: JobSpec) -> bool:
        return bool(self.state.get("exported" + tag)) and spec.zarr_path.exists() \
            and spec.output.target_mode != "extend"

    def _done_before(self) -> bool:
        """Finish a job that crashed after its last export (e.g. while removing a repository): nothing is left to
        download. False when there is."""
        stores = self.spec.stores()
        if not all(self._exported(tag, s) for tag, s in zip(TAGS, stores)):
            return False
        for s in stores:
            if not s.output.keep_icechunk:
                self._remove_icechunk(s)
        self._done()
        return True

    def _repos(self) -> list:
        return [r for r in (self.repo, self.copy_repo) if r is not None]

    def _open_repo(self):
        path = self.spec.icechunk_path
        if self.spec.output.target_mode == "extend":
            repo = store.open_repo(path)
            if repo is None:
                raise Fatal(f"cannot extend: {path} is not an Icechunk repository")
            direction = self.spec.output.extend_direction or "forward"
            self.log.info(f"extending {direction} into Icechunk repository {path}")
            owner = zarr.open_group(repo.readonly_session("main").store, mode="r").attrs.get("edh_job_id")
            if self.spec.output.export_zarr and store.foreign_zarr(self.spec.zarr_path, owner):
                raise Fatal(f"cannot extend: {self.spec.zarr_path} is not the Zarr copy of {path.name}, and it would be "
                            "replaced; move it away first")
            done = store.extension_done(repo, self.job_id)  # committed with the resize: never extend twice
            if done is None:
                plans = getattr(self, "plans", None) or self.plan
                if gone := store.undo_abandoned(repo):
                    self.log.warning(f"took back the unfinished extension of {gone}, a job that no longer exists")
                problem = store.check_extension(repo, plans, direction)
                if problem:
                    raise Fatal(f"cannot extend {path.name}: {problem}")
                done = store.extend_repo(repo, plans, direction, self.job_id,
                                         memory_gb=self.spec.download.memory_gb, job_dir=self.dir)
            for p in getattr(self, "plans", None) or [self.plan]:
                if why := store.laid_out_differently(repo, p, whole=False):
                    raise Fatal(why)
            # a store in another layout than the download's: the new period goes to a staging group first
            self.stage_group = store.STAGE if done.get("staged") and not done.get("merged") else None
            self.time_offset = 0 if self.stage_group else done["offset"]
            self.save_state(time_offset=self.time_offset, extend_direction=direction)
            self.repo = repo
            return

        repos = [None if self._exported(tag, p.spec) else self._open_store(p)  # None: finished before a crash
                 for tag, p in zip(TAGS, store_plans(self.plan))]
        self.time_offset = 0
        self.repo, self.copy_repo = (*repos, None)[:2]

    def check_zarr_free(self, spec: JobSpec):
        """Before anything is downloaded: the export must not have to replace someone else's folder."""
        if spec.output.export_zarr and store.foreign_zarr(spec.zarr_path, self.job_id):
            raise Fatal(f"{spec.zarr_path} exists and is not this job's; choose another output name")

    def _open_store(self, plan):
        """The repository of one store: created, or the one this job already writes."""
        path = plan.spec.icechunk_path
        repo = store.open_repo(path)
        if repo is None:
            if path.exists() and any(path.iterdir()):
                raise Fatal(f"{path} exists and is not an Icechunk repository; choose another output name")
            self.check_zarr_free(plan.spec)
            self.log.info(f"creating Icechunk repository {path}")
            repo = store.create_repo(path, plan, self.job_id)
            self.save_state(units_done=[])
        else:
            try:
                g = zarr.open_group(repo.readonly_session("main").store, mode="r")
            except FileNotFoundError:
                raise Fatal(f"{path} is an empty repository, left by a job that was killed while creating it: "
                            "delete that folder, then resume") from None
            if g.attrs.get("edh_job_id") != self.job_id:
                raise Fatal(f"{path} belongs to another job ({g.attrs.get('edh_job_id')}); choose another output name")
            if why := store.laid_out_differently(repo, plan):
                raise Fatal(why)
            self.log.info(f"resuming into {path}")
        return repo

    def _phase(self, title: str, path, message: str, unit: str = "objects"):
        """Show a finishing step on the job card (``status`` exporting); returns its progress callback."""
        self.save_state(status="exporting", message=message)
        self.activity(force=True, stage="exporting", unit=None, downloads=None,
                      export={"done": 0, "total": None, "path": str(path), "since": now_iso(), "title": title,
                              "unit": unit})
        self.log.info(message)

        def progress(d, t):
            self.activity(export={**(self._act.get("export") or {}), "done": d, "total": t})
        return progress

    def _should_stop(self) -> bool:
        self.control_stop()
        return self.stop_event.is_set()

    def _finish(self) -> str:
        views = [store_plans(p) for p in getattr(self, "plans", None) or [self.plan]]
        for k, (tag, spec, repo) in enumerate(zip(TAGS, self.spec.stores(), (self.repo, self.copy_repo))):
            if repo is None:  # finished before a crash, maybe not cleaned up
                if not spec.output.keep_icechunk:
                    self._remove_icechunk(spec)
                continue
            status = self._finish_store(Store(spec, [v[k] for v in views], repo, tag))
            if status:
                return status
        self._done()
        return "completed"

    def _finish_store(self, st: Store) -> str | None:
        """Rechunk and export one store. Returns the job's status when it was asked to stop meanwhile."""
        spec, plan, repo = st.spec, st.plans[0], st.repo
        o = spec.output
        extra = {"edh_requests": self.state["requests_job"], "edh_bytes_downloaded": self.state["bytes_job"],
                 "edh_completed": now_iso()}
        plans = st.plans if spec.combined else None
        keep_layout = False
        if o.target_mode == "extend":
            ext = store.extension_done(repo, self.job_id) or {}
            if ext.get("staged") and not ext.get("merged"):
                n = store.merge_extension(repo, self.job_id, spec.download.memory_gb, progress=self._phase(
                    "Merging the new period", spec.icechunk_path,
                    "merging the new period into the store's layout", unit="blocks"))
                self.log.info(f"merged the new period ({n:,} blocks)")
            g = zarr.open_group(repo.readonly_session("main").store, mode="r")
            keep_layout = "edh_layout" in g.attrs  # rechunked when made: the companion Zarr copies it
            store.update_extended_attrs(repo, plan, self.job_id, extra)
        else:
            if o.keep_icechunk:
                self._room_to_rechunk(st)
                n = store.rechunk_repo(
                    repo, plans or plan, spec.download.memory_gb, stop=self._should_stop,
                    progress=self._phase("Rechunking the Icechunk store", spec.icechunk_path,
                                         f"rechunking {spec.icechunk_path.name} into the {o.chunk_layout} layout"
                                         + (" with shards" if o.sharding else ""), unit="blocks"),
                    verify_progress=lambda d, t: self.activity(export={
                        **(self._act.get("export") or {}), "title": "Checking the rechunked store",
                        "done": d, "total": t}),
                    log=self.log.info)
                if n is None:
                    status = self.stopped_status()
                    self.log.info(f"stopped while rechunking ({status}); it resumes where it stopped")
                    self.save_state(status=status, pid=None, message=f"stopped while rechunking: {self.stop_reason}")
                    return status
                if n:
                    self.log.info(f"rechunked {n} variables; verified identical to the download")
                keep_layout = store.in_job_layout(repo, plans or plan)
                if keep_layout:
                    extra["edh_layout"] = {"chunk_layout": o.chunk_layout, "sharding": o.sharding}
            if plans:
                extra = {**store.combined_attrs(plans, spec), **extra}
            store.set_attrs(repo, store.root_attrs((plans or [plan])[0], self.job_id, "complete", extra),
                            "job complete")
            rewritten = chunking.units_rewrite_chunks(plans or plan)  # old chunk versions left in the history
            if (keep_layout or rewritten) and o.prune_history and not self.state.get("pruned" + st.tag):
                self._phase("Freeing the download copy", spec.icechunk_path,
                            "removing the download-layout copy and the per-unit history")
                freed = store.prune_history(repo)
                self.save_state(**{"pruned" + st.tag: True})
                self.log.info(f"freed {human_bytes(freed)} (download-layout copy and history)")
        if o.export_zarr:
            self._room_to_export(st, keep_layout)
            progress = self._phase("Exporting to Zarr", spec.zarr_path, f"exporting to {spec.zarr_path}")
            n = store.export_zarr(repo, spec.zarr_path, consolidated=o.consolidated, plan=plans or plan,
                                  memory_gb=spec.download.memory_gb, progress=progress, keep_layout=keep_layout)
            self.log.info(f"exported {n} objects ({human_bytes(dir_bytes(spec.zarr_path))}); "
                          f"verified identical to the Icechunk repository")
            self.save_state(**{"exported" + st.tag: True})  # from here on, a crash only has to finish the cleanup
            if not o.keep_icechunk:
                self._remove_icechunk(spec)
        return None

    def _check_room(self, need: float, where: Path, what: str, freed: float = 0.0) -> None:
        """Stop with a clear message, before writing, when ``where`` has less than ``need`` bytes free (plus the
        reserve ``min_free_gb``). ``freed``: bytes the step deletes before it writes (a stale partial copy)."""
        p = Path(where)
        while not p.exists() and p != p.parent:
            p = p.parent
        free = shutil.disk_usage(p).free + freed
        reserve = self.spec.download.min_free_gb * 1e9
        self.log.info(f"{what}: needs about {human_bytes(need)}, {human_bytes(free)} free on {p}")
        if free < need + reserve:
            raise Fatal(f"not enough free disk space to {what}: it needs about {human_bytes(need)} more "
                        f"(plus the {human_bytes(reserve)} kept free), and {p} has {human_bytes(free)} free")

    def _room_to_rechunk(self, st: Store) -> None:
        """The rechunk writes a second copy of the data variables beside the download's: about the repository's
        size when it started (recorded, so a resumed rechunk counts only what is left)."""
        if not store.layout_changes(st.repo, st.plans):
            return
        path = st.spec.icechunk_path
        now = dir_bytes(path)
        start = self.state.get("rechunk_from_bytes" + st.tag)
        if store.RECHUNK_BRANCH not in st.repo.list_branches() or not start:
            start = now
            self.save_state(**{"rechunk_from_bytes" + st.tag: start})
        self._check_room(max(0, 2 * start - now), path, "rechunk the Icechunk store")

    def _room_to_export(self, st: Store, keep_layout: bool) -> None:
        """The export writes one copy of the data: the repository's size, or about half of it while the repository
        still holds the download copy beside the rechunked one (history kept)."""
        spec = st.spec
        repo = dir_bytes(spec.icechunk_path)
        both = keep_layout and spec.output.target_mode != "extend" and not self.state.get("pruned" + st.tag)
        partial = spec.zarr_path.with_name(spec.zarr_path.name + ".partial")
        self._check_room(repo / 2 if both else repo, spec.zarr_path, "export to Zarr",
                         freed=dir_bytes(partial) if partial.exists() else 0)

    def _remove_icechunk(self, spec: JobSpec):
        from .runner import owned_store

        path = spec.icechunk_path
        if not path.exists():
            return
        if not owned_store(path, self.job_id, self.dir):  # job files may be edited: never delete another store
            self.log.warning(f"kept {path}: it is not a store this job made, so it is not deleted")
            return
        shutil.rmtree(path)
        self.log.info("removed the Icechunk repository (keep_icechunk is off)")

    def _done(self):
        spec = self.spec
        spec.remove_spool(self.job_id, self.dir)
        if hasattr(self, "_act_lock"):
            with self._act_lock:
                self._act = {"stage": "done"}
        outputs = [str(p) for s in spec.stores() for p in (s.icechunk_path, s.zarr_path) if p.exists()]
        self.save_state(status="completed", pid=None, finished_at=now_iso(), message="done", outputs=outputs,
                        output_bytes=sum(dir_bytes(Path(p)) for p in outputs), eta_s=0, activity={"stage": "done"})
        self.log.info(f"completed: {outputs}")

    # ---------------------------------------------------------------- spool
    def spool_dir(self) -> Path:
        base = self.spec.spool_path(self.job_id, self.dir)
        # combined jobs: one folder per part (two datasets can both have a ``z``)
        return base / f"part{self.part}" if self.spec.combined else base

    def chunk_path(self, c) -> Path:
        return self.spool_dir().joinpath(*self._chunk_rel(c).split("/"))

    def chunk_present(self, c, listing: set[str] | None = None) -> bool:
        """Downloaded (or known absent) already. ``listing`` (from ``spool_listing``) avoids two stats per chunk."""
        if listing is not None:
            rel = self._chunk_rel(c)
            return rel in listing or rel + ".miss" in listing
        p = self.chunk_path(c)
        return p.exists() or p.with_suffix(p.suffix + ".miss").exists()

    def _chunk_rel(self, c) -> str:
        var, _, t, li, ty, tx = c
        return "/".join([var] + ([str(li)] if li is not None else []) + [f"{'s' if t is None else t}.{ty}.{tx}"])

    def spool_listing(self) -> set[str]:
        """Every file in the spool, relative and '/'-joined: a few directory listings instead of a stat per chunk.
        On NFS a job of 720k requests spent ~50 min stat-ing its empty spool before the first download."""
        root, out = self.spool_dir(), set()
        for d, _, files in os.walk(root):
            rel = Path(d).relative_to(root).as_posix()
            out.update(files if rel == "." else (f"{rel}/{f}" for f in files))
        return out

    @staticmethod
    def _check_absent(c, p: Path) -> None:
        """A chunk the source does not have (all missing values) leaves a ``.miss`` file. Without it the chunk was
        downloaded and has disappeared since: an error, never missing values."""
        if not p.with_suffix(p.suffix + ".miss").exists():
            raise RuntimeError(f"downloaded chunk {p.name} of {c[0]} has disappeared from the temporary folder "
                               f"{p.parent}: was it cleaned up, or its disk disconnected? Resume the job to download "
                               "it again")

    def _guard(self, task: asyncio.Task, what: str) -> asyncio.Task:
        """Stop the job with an error when one of its background tasks dies, instead of waiting for it forever."""
        def ended(t):
            err = None if t.cancelled() else t.exception()
            if err is not None:
                self.log.error(f"{what} failed: {type(err).__name__}: {err}")
                self.errors.append(f"{what}: {type(err).__name__}: {err}")
                self.request_stop("error")

        task.add_done_callback(ended)
        return task

    def load_chunk(self, c, vp: VarPlan) -> np.ndarray:
        p = self.chunk_path(c)
        dec = vp.var.decoder()
        if p.exists():
            try:
                a = dec.decode(p.read_bytes())
            except Exception as e:  # noqa: BLE001 - truncated/garbage download: drop it so a resume fetches it again
                p.unlink(missing_ok=True)
                raise RuntimeError(f"downloaded chunk {p.name} of {c[0]} is corrupt ({e}); it was discarded, "
                                   f"resume the job to download it again") from e
        else:
            self._check_absent(c, p)
            a = dec.empty()
        if vp.var.kind == "level":
            a = a.reshape(a.shape[0], a.shape[2], a.shape[3])
        return a

    def load_rows(self, c, vp: VarPlan, li: int | None, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Chunk ``c``, one level: (values, where ``rows`` of the chunk are in them). ARCO-ERA5 chunks hold far more
        than that, maybe downloaded in part: only the blocks with these rows are read and decoded."""
        if not self.plan.ds.arco or vp.tc != 1 or not (dec := vp.var.decoder()).sliceable:
            return self.load_chunk(c, vp), rows
        uniq, at = np.unique(rows, return_inverse=True)
        shape, p = (1, len(uniq), vp.cx), self.chunk_path(c)
        if not p.exists():
            self._check_absent(c, p)
            return np.full(shape, dec.fill, dtype=dec.dtype), at
        runs = np.split(uniq, np.where(np.diff(uniq) > 1)[0] + 1)
        try:
            with open(p, "rb") as f:
                raw = partial.take(f, [vp.byte_range(li, int(r[0]), int(r[-1]) + 1, dec.dtype.itemsize) for r in runs])
            return np.frombuffer(raw, dtype=dec.dtype).reshape(shape), at
        except OSError:
            raise
        except Exception as e:  # noqa: BLE001 - as in load_chunk
            p.unlink(missing_ok=True)
            raise RuntimeError(f"downloaded chunk {p.name} of {c[0]} is corrupt ({e}); it was discarded, "
                               f"resume the job to download it again") from e

    def _adopt_sampled(self, todo, listing: set[str]) -> int:
        """Move chunks the sample already downloaded (recently) into the spool: no request is spent twice.
        ``listing`` (the spool's files) gains what is moved in."""
        from .sample import RAW_TTL, raw_name, raw_path

        plan, n, now = self.plan, 0, time.time()
        raw_dir = raw_path("").parent
        fresh = set()  # names in the sample cache young enough to reuse: one listing, not two stats per chunk
        try:
            with os.scandir(raw_dir) as it:
                for e in it:
                    try:
                        if now - e.stat().st_mtime <= RAW_TTL:
                            fresh.add(e.name)
                    except OSError:
                        continue
        except OSError:
            return 0
        if not fresh:
            return 0
        for u in todo:
            if self.stop_event.is_set():
                break
            for c in plan.unit_needs[u.index]:
                if self.chunk_present(c, listing):
                    continue
                name = raw_name(plan.chunk_name(c))  # no disk access per chunk
                for q, miss in ((raw_dir / name, False), (raw_dir / (name + ".miss"), True)):
                    if q.name not in fresh:
                        continue
                    try:
                        p = self.chunk_path(c)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(q), str(p.with_suffix(p.suffix + ".miss") if miss else p))
                    except OSError:
                        continue
                    listing.add(self._chunk_rel(c) + (".miss" if miss else ""))
                    n += 1
                    break
        return n

    # ---------------------------------------------------------------- pipeline
    async def _pipeline(self):
        plan, spec = self.plan, self.spec
        loop = asyncio.get_running_loop()
        spool = self.spool_dir()
        self.spec.make_spool(self.job_id, self.dir)  # marked: only this folder is deleted as the spool
        spool.mkdir(parents=True, exist_ok=True)
        base = getattr(self, "unit_base", 0)  # combined jobs: where this part's units start job-wide
        done = {i - base for i in self.state["units_done"] if base <= i < base + len(plan.units)}
        todo = [u for u in plan.units if u.index not in done]
        lock = threading.Lock()
        need: dict[tuple, list[int]] = {}
        remaining = {}
        # a pause or cancel during these startup scans must not wait for them to finish (it once waited ~50 min)
        listing = self.spool_listing()
        self.control_stop()
        if self.stop_event.is_set():
            return
        adopted = self._adopt_sampled(todo, listing)
        if adopted:
            self.log.info(f"reusing {adopted} chunks downloaded by the sample")
        self.control_stop()
        for u in todo:
            if self.stop_event.is_set():
                return
            missing = 0
            for c in plan.unit_needs[u.index]:
                if not self.chunk_present(c, listing):
                    need.setdefault(c, []).append(u.index)
                    missing += 1
            remaining[u.index] = missing
        ready = {u.index: threading.Event() for u in todo}
        for u in todo:
            if remaining[u.index] == 0:
                ready[u.index].set()
        n_needed = len(need)
        self.log.info(f"{len(todo)} units to do, {n_needed} chunks to download "
                      f"({plan.n_requests - n_needed} already downloaded)")
        done_before = len(done)
        processed = {"n": done_before, "current": None}
        stop_async = asyncio.Event()
        quota_ok = asyncio.Event()
        quota_ok.set()
        conn = int(self.control().get("connections") or spec.download.connections)
        limiter = Limiter(conn)
        rot_lock = asyncio.Lock()
        server_out: dict = {}  # "url": a request the server answered with "quota used up" (HTTP 429)
        told = set()  # keys already reported as having no successor
        work_q: asyncio.Queue = asyncio.Queue()
        stats = {"bytes": 0, "req": 0}
        history = deque(maxlen=60)  # (time, bytes, requests) samples for rates

        # ---------- processor thread
        def processor():
            pool = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2))
            try:
                for u in todo:
                    while not ready[u.index].wait(1):
                        if self.stop_event.is_set():
                            return
                    if self.stop_event.is_set():
                        return
                    processed["current"] = u.index
                    t0 = time.time()
                    self._process_unit(u, pool)
                    with self._state_lock:
                        self.state["units_done"].append(base + u.index)
                    processed["n"] += 1
                    self.save_state()  # before the spool is cleared: a crash in between never downloads it again
                    for c in plan.unit_needs[u.index]:
                        if plan.chunk_last_unit[c] <= u.index:
                            p = self.chunk_path(c)
                            for q in (p, p.with_suffix(p.suffix + ".miss")):
                                if q.exists():
                                    q.unlink()
                    self.log.info(self._part_prefix() + f"unit {u.index + 1}/{len(plan.units)} committed ({self._unit_label(u)}) "
                                  f"in {time.time() - t0:.1f}s")
            except Exception as e:
                self.log.exception(f"processing failed: {e}")
                self.errors.append(f"processing: {type(e).__name__}: {e}")
                self.request_stop("error")
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                loop.call_soon_threadsafe(stop_async.set)

        proc = threading.Thread(target=processor, name="processor", daemon=True)
        proc.start()

        def chunk_done(c):
            with lock:
                for ui in need.get(c, []):
                    remaining[ui] -= 1
                    if remaining[ui] == 0:
                        ready[ui].set()

        # ---------- workers
        async def worker(client: EDHClient):
            while True:
                c = await work_q.get()
                if c is None:
                    return
                if self.stop_event.is_set():
                    continue
                await quota_ok.wait()
                try:
                    async with limiter:
                        data = await plan.fetch(client, c)
                except QuotaReached as e:
                    if not await rotate(e.fp):
                        quota_ok.clear()
                    await work_q.put(c)
                    continue
                except QuotaUsedUp as e:  # wait for it like for the local limit: the job is fine
                    if not await rotate(keys.fingerprint(e.secret), e):
                        if quota_ok.is_set():
                            self.log.warning(str(e))
                        server_out["url"] = plan.chunk_name(c).partition("#")[0]
                        quota_ok.clear()
                    await work_q.put(c)
                    continue
                except KeyRefused as e:
                    if await rotate(keys.fingerprint(e.secret), e):
                        await work_q.put(c)
                        continue
                    self.errors.append(str(e))
                    self.log.error(str(e))
                    self.request_stop("error")
                    continue
                except Fatal as e:
                    self.errors.append(str(e))
                    self.log.error(str(e))
                    self.request_stop("error")
                    continue
                except Exception as e:  # noqa: BLE001 - a worker must never die silently (the job would wait forever)
                    self.errors.append(f"download: {type(e).__name__}: {e}")
                    self.log.exception(f"download failed: {e}")
                    self.request_stop("error")
                    continue
                p = self.chunk_path(c)
                try:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    if data is None:
                        p.with_suffix(p.suffix + ".miss").touch()
                    else:
                        tmp = p.with_suffix(".part")
                        tmp.write_bytes(data)
                        os.replace(tmp, p)
                        stats["bytes"] += len(data)
                except OSError as e:
                    self.errors.append(f"cannot write {p}: {e}")
                    self.log.error(f"cannot write {p}: {e}")
                    self.request_stop("error")
                    continue
                stats["req"] += 1
                chunk_done(c)

        async def rotate(fp: str | None, refused: KeyRefused | None = None) -> bool:
            """The key ``fp`` ran out (QuotaReached) or was refused: True when the request can be retried (another
            worker switched already, or this switches to the next key), False when nothing is left to switch to."""
            async with rot_lock:
                if fp != self.key.fingerprint:
                    return True
                if not self._rotating():
                    return False
                if refused is not None:
                    self.save_state(keys_refused={**(self.state.get("keys_refused") or {}), fp: quota.month_key()})
                why = (f"Earth Data Hub refused key '{self.key.name}' (HTTP {refused.status})" if refused is not None
                       else self._why_out(self.key))
                nxt = self._next_key()
                if nxt is None:
                    if fp not in told:
                        told.add(fp)
                        self.log.warning(f"{why}; no other key has requests left")
                    return False
                self._switch(nxt, why, client)
                return True

        # ---------- producer with backpressure
        async def producer():
            max_ahead = 2
            for n, u in enumerate(todo):
                while not self.stop_event.is_set():
                    # everything before this unit is finished: the processor waits for it, so the spool cannot shrink
                    # (what is left in it is needed by this unit or later ones) and waiting would never end
                    alone = processed["n"] - done_before >= n
                    ahead = u.index - (processed["current"] if processed["current"] is not None else todo[0].index)
                    spool_b = self._spool_bytes
                    if not spool.is_dir():
                        raise RuntimeError(f"the temporary folder {spool} has disappeared: was it cleaned up, or its "
                                           "disk disconnected? Resume the job to download what is missing again")
                    free_gb = shutil.disk_usage(spool).free / 1e9
                    out_free = shutil.disk_usage(spec.output_dir).free / 1e9
                    if ahead <= max_ahead and (alone or spool_b < spec.download.max_spool_gb * 1e9) \
                            and free_gb > spec.download.min_free_gb and out_free > spec.download.min_free_gb:
                        break
                    if (free_gb <= spec.download.min_free_gb or out_free <= spec.download.min_free_gb) and alone:
                        self.errors.append(f"less than {spec.download.min_free_gb} GB free on disk")
                        self.request_stop("error")
                        break
                    await asyncio.sleep(1)
                if self.stop_event.is_set():
                    break
                for c in plan.unit_needs[u.index]:
                    if c in need and need[c][0] == u.index:  # enqueue at the first unit needing it
                        await work_q.put(c)

        # ---------- monitor: state, rates, control, quota
        self._spool_bytes = dir_bytes(spool)

        async def monitor():
            nonlocal conn
            last_spool = 0.0
            while not stop_async.is_set():
                await asyncio.sleep(2)
                ctl = self.control()
                want = int(ctl.get("connections") or conn)
                if want != conn:
                    conn = want
                    await limiter.set(conn)
                    self.log.info(f"connections set to {conn}")
                if self.stop_event.is_set():
                    break
                if not quota_ok.is_set():
                    await handle_quota()
                    continue
                t = time.time()
                history.append((t, stats["bytes"], stats["req"]))
                if t - last_spool > 15:
                    self._spool_bytes = dir_bytes(spool)
                    last_spool = t
                self._update_progress(history, stats, n_needed, conn, processed)

        async def handle_quota():
            reset = quota.next_reset()
            by_server = server_out.pop("url", None)
            msg = ("Earth Data Hub says this month's requests are used up" if by_server else
                   f"local quota limit reached ({self.counter.month_used}/{self.counter.limit} requests this month)")
            if not spec.download.wait_for_quota:
                self.log.warning(msg + "; pausing (resume after the monthly reset)")
                self.request_stop("quota")
                return
            self.log.warning(msg + f"; waiting for the reset at {reset:%Y-%m-%d %H:%M} UTC")
            self.save_state(status="waiting_quota", message=f"waiting for quota reset {reset:%Y-%m-%d %H:%M} UTC")
            looked = asked = time.monotonic()
            while datetime.now(timezone.utc) < reset + _grace() and not self.stop_event.is_set():
                await asyncio.sleep(5)
                self.control_stop()  # e.g. a colleague takes the job over with their key
                if self._rotating() and time.monotonic() - looked >= ROTATE_RECHECK_S:
                    looked = time.monotonic()  # a key added while the job waits
                    async with rot_lock:
                        nxt = self._next_key()
                        if nxt:
                            self._switch(nxt, self._why_out(self.key), client)
                    if nxt:
                        self.save_state(status="running", message=f"continuing with key '{nxt.name}'")
                        quota_ok.set()
                        return
                if by_server and time.monotonic() - asked >= SERVER_RECHECK_S:
                    asked = time.monotonic()  # the quota may have been raised, or the answer was temporary
                    if await server_answers(by_server):
                        self.save_state(status="running", message="Earth Data Hub answers again; continuing")
                        self.log.info("Earth Data Hub answers again; continuing")
                        quota_ok.set()
                        return
            if self.stop_event.is_set():
                return
            self.counter.flush()
            self.counter.month_used = quota.used(self.counter.fp)
            self.save_state(status="running", message="quota reset; continuing")
            self.log.info("monthly quota reset; continuing")
            quota_ok.set()

        async def server_answers(url: str) -> bool:
            """Whether Earth Data Hub serves ``url`` again (one chunk, fetched again later by a worker)."""
            try:
                await client.get(url)
                return True
            except Exception as e:  # noqa: BLE001 - any failure means: keep waiting
                self.log.info(f"still waiting: {e}")
                return False

        async def watch_stop():
            n = 0
            while not self.stop_event.is_set() and not stop_async.is_set():
                await asyncio.sleep(0.5)
                n += 1
                if n % 4 == 0:
                    self.control_stop()
            stop_async.set()

        client = EDHClient(self.key.secret, counter=self.counter, connections=MAX_CONNECTIONS)
        client.on_retry = self.log.warning
        async with client:
            workers = [self._guard(asyncio.create_task(worker(client)), "download") for _ in range(MAX_CONNECTIONS)]
            mon = self._guard(asyncio.create_task(monitor()), "progress")
            ws = self._guard(asyncio.create_task(watch_stop()), "job control")
            prod = self._guard(asyncio.create_task(producer()), "download queue")
            await stop_async.wait()  # processor finished (all done, stop or error)
            prod.cancel()
            while not work_q.empty():
                work_q.get_nowait()
            for _ in workers:
                work_q.put_nowait(None)
            quota_ok.set()
            await asyncio.wait(workers, timeout=30)
            for w in workers:
                w.cancel()
            mon.cancel()
            ws.cancel()
        await asyncio.get_running_loop().run_in_executor(None, proc.join)
        self.state["requests_job"] += stats["req"]
        self.state["bytes_job"] += stats["bytes"]
        self.save_state()

    def _update_progress(self, history, stats, n_needed, conn, processed):
        rate = req_rate = None
        if len(history) >= 2:
            (t0, b0, r0), (t1, b1, r1) = history[0], history[-1]
            if t1 > t0:
                rate, req_rate = (b1 - b0) / (t1 - t0), (r1 - r0) / (t1 - t0)
        left = n_needed - stats["req"]
        eta = left / req_rate if req_rate else None
        self.save_state(
            status="running", connections=conn, rate_bps=rate, req_rate=req_rate, eta_s=eta,
            requests_run=stats["req"], requests_left=left, bytes_run=stats["bytes"],
            spool_bytes=self._spool_bytes, month_used=self.counter.month_used, month_limit=self.counter.limit,
            units_processed=processed["n"],
            message=self._part_prefix() + f"{processed['n']}/{len(self.plan.units)} units committed",
        )

    def _part_prefix(self) -> str:
        if not self.spec.combined:
            return ""
        return f"{self.plan.spec.dataset} ({self.part + 1}/{len(self.spec.parts)}): "

    def _unit_label(self, u: Unit) -> str:
        if u.static or not self.plan.n_periods:
            return "static fields"
        a, b = self.plan.labels[u.k0], self.plan.labels[u.k1 - 1]
        return f"{a} .. {b}"

    # ---------------------------------------------------------------- processing
    def _process_unit(self, u: Unit, pool: ThreadPoolExecutor):
        plan = self.plan
        keepbits = self.spec.output.keepbits
        sessions = [r.writable_session("main") for r in self._repos()]
        roots = [zarr.open_group(s.store, mode="r+") for s in sessions]
        save = plan.spec.regrid.save
        original = None if save == "regridded" else roots[0]  # the store of each grid, when it is saved
        regridded = None if save == "original" else roots[-1]
        new_plan = store_plans(plan)[-1]
        stage = getattr(self, "stage_group", None)
        starts = (plan.p_start[u.k0:u.k1] - u.s) if not u.static else None
        for vp in plan.vars:
            static = vp.var.kind == "static"
            if static and u.index != 0:
                continue
            if u.static and not static:
                continue
            g, new = (r[stage] if r is not None and stage and not static else r for r in (original, regridded))
            for li in (vp.level_idx or [None]):
                lpos = () if li is None else (plan.level_pos[li],)
                offset = getattr(self, "time_offset", 0) + plan.axis_offset  # combined: the part's place
                tsl = () if static else (slice(offset + u.k0, offset + u.k1),)
                if plan.points is not None:
                    arr = self._assemble_points(u, vp, li)
                    for stat, name in zip(vp.stats, vp.out_names):
                        out = arr if static else reduce_periods(arr, starts, stat)
                        g[name][(*tsl, *lpos, slice(None))] = self._encode(out, keepbits)
                    continue
                acc = None
                if new is not None:  # the new cells are complete once every group they touch is in
                    acc = regrid.Accumulator(plan.regrid, [plan.lat_idx[self._group_pos(vp, grp)[0]] for grp in vp.groups],
                                             new_plan.out_chunks(vp)[-2], () if static else (u.span,))

                def write(k, result, g=g, new=new, acc=acc, vp=vp, tsl=tsl, lpos=lpos, static=static):
                    *group, part = result
                    if g is not None and len(group[0]) and len(group[1]):
                        self._write_group(g, vp, group, tsl, lpos, keepbits)
                    for rows, values in acc.add(k, part) if acc else ():
                        for stat, name in zip(vp.stats, vp.out_names):
                            out = values if static else reduce_periods(values, starts, stat)
                            new[name][(*tsl, *lpos, rows, slice(None))] = self._encode(out, keepbits)

                futures = deque()
                window = (pool._max_workers or 2) + 1
                for k, grp in enumerate(vp.groups):
                    futures.append((k, pool.submit(self._compute_group, u, vp, li, grp, starts)))
                    if len(futures) >= window:
                        k0, f = futures.popleft()
                        write(k0, f.result())
                while futures:
                    k0, f = futures.popleft()
                    write(k0, f.result())
        for session in sessions:  # a crash in between repeats the unit, which writes the same values again
            session.commit(f"unit {u.index}: {self._unit_label(u)}", metadata={"unit": u.index})

    def _time_chunks(self, u: Unit, vp: VarPlan):
        for t in range(u.s // vp.tc, (u.e - 1) // vp.tc + 1):
            t0 = t * vp.tc
            a0, a1 = max(u.s, t0), min(u.e, t0 + vp.tc)
            yield t, a0 - t0, a1 - t0, a0 - u.s, a1 - u.s

    def _assemble_points(self, u: Unit, vp: VarPlan, li) -> np.ndarray:
        plan = self.plan
        n = len(plan.points)
        static = vp.var.kind == "static"
        arr = np.full((n,) if static else (u.span, n), np.nan, dtype=np.float32)
        ti, tj = plan.point_i // vp.cy, plan.point_j // vp.cx
        n_idx, lc = plan.vars.index(vp), None if li is None else li // vp.lc
        for ty, tx in vp.tiles:
            sel = np.where((ti == ty) & (tj == tx))[0]
            rl, cl = plan.point_i[sel] - ty * vp.cy, plan.point_j[sel] - tx * vp.cx
            if static:
                arr[sel] = self.load_chunk((vp.var.name, n_idx, None, None, ty, tx), vp)[rl, cl]
                continue
            for t, c0, c1, o0, o1 in self._time_chunks(u, vp):
                ch, r = self.load_rows((vp.var.name, n_idx, t, lc, ty, tx), vp, li, rl)
                arr[o0:o1, sel] = ch[c0:c1][:, r, cl]
        return arr

    def _group_pos(self, vp: VarPlan, grp) -> tuple[np.ndarray, np.ndarray]:
        """Which of the rows and columns read are in a group of tiles."""
        rows_t = sorted({ty for ty, _ in grp})
        cols_t = sorted({tx for _, tx in grp})
        return (np.where(np.isin(vp.group_rows(self.plan.lat_idx), rows_t))[0],
                np.where(np.isin(self.plan.lon_idx // vp.cx, cols_t))[0])

    def _compute_group(self, u: Unit, vp: VarPlan, li, grp, starts):
        """One group of tiles: (rows, columns, values per statistic) for the original grid's store, and what it adds
        to the regridded one."""
        plan = self.plan
        static = vp.var.kind == "static"
        rpos, cpos = self._group_pos(vp, grp)
        shape = (len(rpos), len(cpos)) if static else (u.span, len(rpos), len(cpos))
        arr = np.full(shape, np.nan, dtype=np.float32)
        src_r, src_c = plan.lat_idx[rpos], plan.lon_idx[cpos]
        n_idx, lc = plan.vars.index(vp), None if li is None else li // vp.lc
        for ty, tx in grp:
            rsub = np.where(vp.group_rows(src_r) == ty)[0]
            csub = np.where(src_c // vp.cx == tx)[0]
            if not len(rsub) or not len(csub):
                continue
            if vp.band is not None:
                ty = 0  # a band of the one tile
            rl, cl = src_r[rsub] - ty * vp.cy, src_c[csub] - tx * vp.cx
            if static:
                ch = self.load_chunk((vp.var.name, n_idx, None, None, ty, tx), vp)
                arr[np.ix_(rsub, csub)] = ch[np.ix_(rl, cl)]
                continue
            for t, c0, c1, o0, o1 in self._time_chunks(u, vp):
                ch, r = self.load_rows((vp.var.name, n_idx, t, lc, ty, tx), vp, li, rl)
                arr[o0:o1, rsub[:, None], csub[None, :]] = ch[c0:c1][:, r[:, None], cl[None, :]]
        part = None
        if plan.regrid is not None:
            part = plan.regrid.part(arr, src_r, src_c, regrid.averages(vp.var.name, vp.var.attrs))
            if plan.spec.regrid.save == "regridded":
                return rpos, cpos, [], part
        if plan.inside is not None:  # cells read only for the new grid
            rows, cols = plan.inside
            arr = arr[..., rows[rpos], :][..., cols[cpos]]
            rpos, cpos = ((np.cumsum(m) - 1)[pos[m[pos]]] for m, pos in ((rows, rpos), (cols, cpos)))
        outs = [arr if static else reduce_periods(arr, starts, s) for s in vp.stats]
        return rpos, cpos, outs, part

    def _encode(self, out, keepbits):
        if self.spec.output.dtype == "float64":
            return np.asarray(out, dtype=np.float64)
        return bitround(np.asarray(out, dtype=np.float32), keepbits)

    def _write_group(self, g, vp: VarPlan, result, tsl, lpos, keepbits):
        rpos, cpos, outs = result
        rs = slice(int(rpos[0]), int(rpos[-1]) + 1)
        # output columns can wrap (global with -180..180, or boxes across the seam): write contiguous runs
        breaks = np.where(np.diff(cpos) != 1)[0] + 1
        runs = np.split(np.arange(len(cpos)), breaks)
        for name, out in zip(vp.out_names, outs):
            out = self._encode(out, keepbits)
            for run in runs:
                cs = slice(int(cpos[run[0]]), int(cpos[run[-1]]) + 1)
                g[name][(*tsl, *lpos, rs, cs)] = out[..., run[0]:run[-1] + 1]


def _grace():
    from datetime import timedelta

    return timedelta(minutes=5)


def setup_logging(job_dir: Path, to_stdout: bool) -> logging.Logger:
    log = logging.getLogger("edh")
    log.setLevel(logging.INFO)
    for h in log.handlers:  # a previous run in this process (tests): close its file
        h.close()
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    from .runner import open_nofollow

    fh = logging.StreamHandler(open_nofollow(Path(job_dir) / "log.txt"))  # a symlink planted there is refused
    fh.setFormatter(fmt)
    log.addHandler(fh)
    if to_stdout:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        log.addHandler(sh)
    return log
