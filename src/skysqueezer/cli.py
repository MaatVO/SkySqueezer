"""Command line: ``sks-dl serve`` for the web UI, plus headless commands for scripting and servers."""

import argparse
import asyncio
import getpass
import json
import os
import sys

from .util import human_bytes, human_duration


def _p(obj):
    print(json.dumps(obj, indent=2, default=str))


def _port(text: str) -> int:
    n = int(text)
    if not 0 <= n <= 65535:
        raise argparse.ArgumentTypeError("a port is a number from 0 to 65535")
    return n


def _confirm(question: str) -> bool:
    try:
        return input(question).strip().lower() == "y"
    except EOFError:  # no terminal to answer from
        print("no answer; use --yes to skip this question", file=sys.stderr)
        return False


def cmd_worker(a):
    from .runner import run_foreground

    sys.exit(0 if run_foreground(a.job) in ("completed", "paused", "paused_quota", "cancelled") else 1)


def _set_workers(job, n: int):
    from . import runner

    if n < 0:
        sys.exit("max workers must be 1 or more, or 0 for no limit")
    runner.set_control(job, max_workers=n)
    print(f"max workers: {n or 'no limit'}" + (" (applies within seconds)" if runner.status(job)["alive"] else
                                               " (applies when the job is resumed)"))


def main(argv=None):
    """Run a command. What a user can cause (a wrong name, a missing file, no network) ends in one line, not in a
    traceback; ``SKS_DL_DEBUG=1`` shows it all."""
    import aiohttp

    from .http import Fatal
    from .sources.cds.client import CDSError

    try:
        _main(argv)
        sys.stdout.flush()
    except BrokenPipeError:  # sks-dl log … | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, KeyError, OSError, RuntimeError, Fatal, CDSError, asyncio.TimeoutError, aiohttp.ClientError) as e:
        if os.environ.get("SKS_DL_DEBUG"):
            raise
        text = e.args[0] if isinstance(e, KeyError) and e.args else e
        sys.exit(f"sks-dl: {text or type(e).__name__}")


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="sks-dl", description="SkySqueezer: weather and climate dataset downloader")
    from . import __version__
    from .paths import share_files

    share_files()  # a shared jobs folder: what this process writes there stays writable for the group

    ap.add_argument("--version", action="version", version=f"sks-dl {__version__}")
    ap.add_argument("--no-update", action="store_true", help="do not check for a newer release at start")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("update", help="check for a newer release and install it (packaged executable only)")
    x = sub.add_parser("app", help="on your computer: connect to a server over SSH and use it from here "
                                   "(the default when run without a command)")
    x.add_argument("--port", type=_port, default=0); x.add_argument("--no-browser", action="store_true")

    s = sub.add_parser("serve", help="start the web UI (opens the browser; over SSH see `connect`)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=_port, default=8765)
    s.add_argument("--no-token", action="store_true", help="disable the access token (not recommended)")
    s.add_argument("--no-browser", action="store_true", help="do not open a browser (when run on your own computer)")
    s.add_argument("--stdio", action="store_true", help=argparse.SUPPRESS)  # used by the launcher
    x = sub.add_parser("connect", help="from your computer: open the UI of sks-dl on a server (SSH tunnel + browser)")
    x.add_argument("host", help="user@server, as for ssh"); x.add_argument("--cmd", dest="cmd_", default="sks-dl",
                                                                       help="path of sks-dl on the server")
    x = sub.add_parser("launcher", help="print a launcher script for your computer (needs only ssh)")
    x.add_argument("kind", choices=["sh", "ps1"], help="sh: macOS/Linux, ps1: Windows")
    x.add_argument("--host", help="user@server (default: as seen from this SSH session)")

    k = sub.add_parser("keys", help="manage API keys")
    ks = k.add_subparsers(dest="kcmd", required=True)
    ks.add_parser("list")
    x = ks.add_parser("add"); x.add_argument("name"); x.add_argument("--quota", type=int, default=500_000)
    x.add_argument("--source", choices=["edh", "cds"], default="edh",
                   help="data source: edh = Earth Data Hub (default), cds = Copernicus Climate Data Store")
    x.add_argument("--default", action="store_true"); x.add_argument("--no-check", action="store_true")
    x = ks.add_parser("remove"); x.add_argument("name")
    x = ks.add_parser("default"); x.add_argument("name")
    x = ks.add_parser("quota", help="set the monthly request quota of a key"); x.add_argument("name"); x.add_argument("quota", type=int)
    x = ks.add_parser("calibrate", help="set this month's usage as shown on the EDH quota page")
    x.add_argument("name"); x.add_argument("used", type=int)
    x = ks.add_parser("test", help="check a key (Earth Data Hub: 1 request; CDS: free)"); x.add_argument("name", nargs="?")

    x = sub.add_parser("datasets", help="list datasets of a collection"); x.add_argument("--collection")
    x.add_argument("--source", choices=["edh", "cds", "arco"], default="edh",
                   help="cds: the Climate Data Store (--collection is then a product type, e.g. Reanalysis); "
                        "arco: ARCO-ERA5 on Google Cloud (no key)")
    x = sub.add_parser("variables", help="list variables of a dataset (a few requests, cached)")
    x.add_argument("dataset"); x.add_argument("--collection", default="era5")
    x.add_argument("--source", choices=["edh", "arco"], default="edh", help="arco: ARCO-ERA5 on Google Cloud (no key)")
    x = sub.add_parser("plan", help="show what a job file would download"); x.add_argument("job_file")
    x.add_argument("--sample", type=int, nargs="?", const=40, metavar="N",
                   help="measure sizes and speed on N real chunks of the job (USES N REQUESTS of your quota)")
    x.add_argument("--yes", action="store_true", help="do not ask before using quota")
    x = sub.add_parser("run", help="create a job from a job file and run it")
    x.add_argument("job_file"); x.add_argument("--detach", action="store_true", help="run in the background")
    sub.add_parser("jobs", help="list jobs")
    for name in ("status", "pause", "resume", "cancel", "log"):
        x = sub.add_parser(name); x.add_argument("job")
        if name == "resume":
            x.add_argument("--foreground", action="store_true")
            x.add_argument("--connections", type=int)
            x.add_argument("--max-workers", type=int, metavar="N",
                           help="most CPU cores the whole job may use from now on (0: no limit)")
            x.add_argument("--key", help="continue with this API key (by name), e.g. when the job's key is out of "
                                         "requests; the job keeps using it from then on")
    x = sub.add_parser("workers", help="limit the CPU cores a job may use, also while it runs"); x.add_argument("job")
    x.add_argument("n", type=int, help="most CPU cores the whole job may use (0: no limit)")
    x = sub.add_parser("export", help="export a job's Icechunk repository to plain Zarr"); x.add_argument("job")
    x = sub.add_parser("_worker"); x.add_argument("job")
    sub.add_parser("agent", help=argparse.SUPPRESS)  # used by the app over SSH
    a = ap.parse_args(argv)

    if a.cmd == "update":
        from . import update

        if not update.can_self_update():
            sys.exit("self-update works only in the packaged executable (from source: git pull / reinstall)")
        if update.check_and_update(force_notice=True):
            print("updated; run sks-dl again")
        return
    if a.cmd in (None, "app", "serve", "agent"):
        from . import applog

        applog.setup({"agent": "agent", "serve": "serve"}.get(a.cmd, "app"))
    if a.cmd in (None, "app"):
        if not a.no_update:
            from . import update

            update.auto_update()
        from .gui.connect import serve_local

        return serve_local(getattr(a, "port", 0), open_browser=not getattr(a, "no_browser", False))
    if a.cmd == "_worker":
        return cmd_worker(a)
    if a.cmd == "agent":
        from .agent import main as agent_main

        return agent_main()
    if a.cmd == "serve":
        from .gui.app import serve

        return serve(a.host, a.port, token=not a.no_token, stdio=a.stdio, open_browser=not a.no_browser)
    if a.cmd == "connect":
        from .launcher import connect

        sys.exit(connect(a.host, a.cmd_))
    if a.cmd == "launcher":
        from .launcher import script

        sys.stdout.write(script(a.kind, a.host))
        return
    if a.cmd == "keys":
        from . import keys, quota, sources

        if a.kcmd == "list":
            defaults = {p: keys.default_name(p) for p in sources.SOURCES}
            for key in keys.list_keys():
                star = "*" if defaults.get(key.provider) == key.name else " "
                use = ""
                if sources.get(key.provider).has_quota:
                    q = quota.info(key.fingerprint)
                    use = f"  used {q['used']}/{key.quota} this month"
                print(f"{star} {key.name:<16} {key.provider:<4} {key.source:<8} id {key.fingerprint}{use}")
        elif a.kcmd == "add":
            src = sources.get(a.source)
            print(f"Get a {src.title} API key at: {src.key_url}")
            try:
                secret = getpass.getpass("API key: ")
            except EOFError:
                sys.exit("sks-dl: no key given")
            if not a.no_check:
                ok, msg = asyncio.run(keys.validate(secret, src.id))
                print(msg)
                if not ok:
                    sys.exit(1)
            keys.add_key(a.name, secret, a.quota, a.default, provider=src.id)
            if not a.no_check and src.has_quota:
                quota.add(keys.fingerprint(secret.strip()), 1)
            print(f"saved {src.short} key {a.name}")
        elif a.kcmd == "remove":
            keys.remove_key(a.name)
        elif a.kcmd == "default":
            keys.set_default(a.name)
        elif a.kcmd == "quota":
            keys.set_quota(a.name, a.quota)
        elif a.kcmd == "calibrate":
            quota.calibrate(keys.get_key(a.name).fingerprint, a.used)
        elif a.kcmd == "test":
            key = keys.find_key(a.name) if a.name else keys.get_key()
            ok, msg = asyncio.run(keys.validate(key.secret, key.provider))
            if sources.get(key.provider).has_quota:
                quota.add(key.fingerprint, 1)
            print(msg)
            sys.exit(0 if ok else 1)
        return
    if a.cmd == "datasets":
        if a.source == "cds":
            from .sources.cds import catalog as cds_catalog

            for d in cds_catalog.datasets():
                if a.collection in (None, d["category"]):
                    print(f"{d['id']:<56} {d['category']:<26} {d['title']}")
            return
        from . import catalog
        from .sources import arco

        for d in arco.DATASETS if a.source == "arco" else catalog.datasets(a.collection or "era5"):
            print(f"{d['id']:<48} {d['size']:>9}  {d['title']}")
        return
    if a.cmd == "variables":
        from . import catalog, keys
        from .sources import arco

        key = keys.get_key(provider=a.source)
        info = arco.find(a.dataset) if a.source == "arco" else catalog.find_dataset(a.dataset, a.collection)
        ds = catalog.load_dataset(info["url"], key.secret, counter=keys.counter(key), info=info)
        _p(ds.summary())
        w = min(48, max((len(n) for n in ds.variables), default=10))
        for v in ds.variables.values():
            print(f"{v.name:<{max(10, w)}} {v.kind:<11} {v.units:<14} {v.long_name}")
        return
    if a.cmd == "plan":
        from . import catalog, keys
        from .job import JobSpec
        from .planner import Plan

        from . import sources

        spec = JobSpec.load(a.job_file)
        if spec.source == sources.CDS:
            from . import service

            r = service.cds_plan(spec.to_dict())
            if not r["ok"]:
                sys.exit(f"cannot plan: {r['error']}")
            _p({k: v for k, v in r.items() if k != "requests"})
            for q in r["requests"]:
                print(f"{q['index']:>4}  {q['start'][:10]} .. {q['end'][:10]}  {q['fields']:>7} fields"
                      + (f"  cost {q['cost']:g}" if q["cost"] is not None else "")
                      + (f"  ~{q['bytes_est'] / 1e9:.2f} GB" if q["bytes_est"] else ""))
            return
        if spec.parts:  # several datasets into one store
            from . import service

            r = service.plan(spec.to_dict(), spec.download.connections, follow=False)
            if not r["ok"]:
                sys.exit(f"cannot plan: {r['error']}")
            s = {k: v for k, v in r["summary"].items()
                 if k not in ("download_bytes_est", "output_bytes_uncompressed", "raw_bytes", "eta_s", "parts")}
            est = r["est"]
            s["download"] = human_bytes(est["download"]) + (f" (±{max(1, round(200 * est['download_err']))}%)" if est.get("download_err") else "" if est["download_measured"] else " (estimate)")
            s["zarr_size"] = human_bytes(est["zarr"]) + (f" (±{max(1, round(200 * est['zarr_err']))}%)" if est.get("zarr_err") else "" if est["zarr_measured"] else " (estimate)")
            s["uncompressed"] = human_bytes(est["raw"])
            _p(s)
            for part in r["parts"]:
                print(f"  {part['dataset']}: {', '.join(part['outputs'])} ({part['requests']:,} requests)")
            return
        key = keys.get_key(spec.download.key, sources.require_jobs(spec.source).id)
        info = catalog.dataset_info(spec)
        ds = catalog.load_dataset(info["url"], key.secret, counter=keys.counter(key), info=info)
        plan = Plan(spec, ds)
        s = plan.summary()
        s.pop("download_bytes_est"); s.pop("output_bytes_uncompressed"); s.pop("raw_bytes"); s.pop("eta_s")
        from . import chunking, sample

        if a.sample:
            n = min(a.sample, plan.n_requests)
            if ds.arco:  # no quota to spare, but chunks of up to 100 MB
                n = min(n, sample.default_requests(plan))
            elif not a.yes and not _confirm(f"This uses {n} requests of your quota (key '{key.name}'). Continue? [y/N] "):
                return
            r = asyncio.run(sample.run(plan, key.secret, keys.counter(key), n=n))
            print(f"suggested connections: {r['suggested']}")
        est = sample.estimate(plan, sample.last_result(ds.url), spec.download.connections, chunking.compression_ratio(plan))
        s["download"] = human_bytes(est["download"]) + (f" (±{max(1, round(200 * est['download_err']))}%)" if est.get("download_err") else "" if est["download_measured"] else " (estimate)")
        s["zarr_size"] = human_bytes(est["zarr"]) + (f" (±{max(1, round(200 * est['zarr_err']))}%)" if est.get("zarr_err") else "" if est["zarr_measured"] else " (estimate)")
        s["uncompressed"] = human_bytes(est["raw"])
        if est["eta_s"]:
            s["time"] = human_duration(est["eta_s"])
        _p(s)
        return

    from . import runner

    if a.cmd == "run":
        from .job import JobSpec

        from . import sources

        spec = JobSpec.load(a.job_file)
        sources.require_jobs(spec.source)
        if spec.parts:  # name clashes resolved and the datasets checked before anything is downloaded
            from . import service, store

            service._combined(spec)
            if spec.parts:
                why = store.parts_compatible(service._part_plans(spec))
                if why:
                    sys.exit(f"these datasets cannot share one store: {why}")
        job = runner.create_job(spec)
        print(f"job {job.name}")
        if a.detach:
            print(f"started in the background (pid {runner.launch(job)}); follow with: sks-dl log {job.name}")
        else:
            sys.exit(0 if runner.run_foreground(job, verbose=True) == "completed" else 1)
    elif a.cmd == "jobs":
        for s in runner.list_jobs():
            u = f"{len(s.get('units_done', []))}/{s.get('units_total', '?')}"
            print(f"{s['id']:<40} {s['status']:<13} units {u:<10} eta {human_duration(s.get('eta_s'))}")
    elif a.cmd == "status":
        s = runner.status(runner.resolve(a.job))
        s.pop("units_done", None)
        _p(s)
    elif a.cmd == "pause":
        print("stopping after the current unit" if runner.stop(runner.resolve(a.job), "pause") else "not running")
    elif a.cmd == "cancel":
        job = runner.resolve(a.job)
        if (now := runner.status(job)["status"]) in ("completed", "cancelled"):
            sys.exit(f"job {job.name} is already {now}")
        runner.stop(job, "cancel")
        print("cancelled")
    elif a.cmd == "resume":
        job = runner.resolve(a.job)
        if a.connections:
            runner.set_control(job, connections=a.connections)
        if a.max_workers is not None:
            _set_workers(job, a.max_workers)
        if a.key:
            from . import service

            st = runner.status(job)
            if st.get("alive"):
                sys.exit(f"job {job.name} is running: pause it first (sks-dl pause {job.name}), then resume it "
                         f"with --key")
            try:
                k = service._resume_key(st.get("spec") or {}, a.key)
            except ValueError as e:
                sys.exit(str(e))
            service._set_job_key(job, k)
            print(f"continuing with key '{k.name}'" if k.name else "this job's source needs no key")
        if a.foreground:
            if not runner.status(job)["alive"]:
                runner.clear_action(job)
            sys.exit(0 if runner.run_foreground(job, verbose=True) == "completed" else 1)
        print(f"resumed in the background (pid {runner.launch(job)})")
    elif a.cmd == "workers":
        _set_workers(runner.resolve(a.job), a.n)
    elif a.cmd == "log":
        print((runner.resolve(a.job) / "log.txt").read_text())
    elif a.cmd == "export":
        from . import store
        from .job import JobSpec

        s = runner.status(runner.resolve(a.job))
        if s["status"] != "completed":  # the parts not downloaded yet would be missing values, without a sign of it
            sys.exit(f"job {s['id']} is not finished ({s['status']}): resume it, it exports when it is done "
                     f"(sks-dl resume {s['id']})")
        spec = JobSpec.from_dict(s["spec"])
        for x in spec.stores():  # two when both the original and the regridded grid are kept
            repo = store.open_repo(x.icechunk_path)
            if repo is None:
                sys.exit(f"no Icechunk repository at {x.icechunk_path}")
            store.undo_abandoned(repo)
            other = store.unfinished_extension(repo)
            if other:
                sys.exit(f"{x.icechunk_path} is being extended by job {other}, which is not finished: resume or "
                         "delete that job first")
            print(f"exported {store.export_zarr(repo, x.zarr_path)} objects to {x.zarr_path}")


if __name__ == "__main__":
    main()
