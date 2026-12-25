"""Everything the UI needs from the machine that holds the data, as plain functions with JSON in and out.

The UI never touches keys, quota, datasets, plans, jobs or output stores directly: it calls these functions,
either in process ("This computer") or over SSH through ``agent`` (a server). That is what lets the interface
run on your computer while the work and the files stay on the server.
"""

import asyncio
import copy
import json
import math
import os
import platform
import threading
import time
from collections import OrderedDict
from pathlib import Path

import aiohttp

from . import (__version__, catalog, chunking, cpulimit, keys, netstore, projection, quota, runner, sample, sources,
               sshconfig, store)
from .gui import structure
from .http import RequestCounter
from .job import JobSpec, resolve_names
from .planner import Plan, PlanError, combined_summary, store_plans
from .sources import arco

NETWORK_ERRORS = (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError)
_DATASETS: dict[str, catalog.Dataset] = {}
_STORE_CACHE: dict = {}
_LOCK = threading.Lock()


def _key(name, provider: str = sources.EDH):
    try:
        return keys.get_key(name, provider)
    except KeyError:
        return None


def hello() -> dict:
    return {"version": __version__, "default_dir": str(Path("~/sks-data").expanduser()),
            "platform": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
            "cpus": cpulimit.available()}


# ------------------------------------------------------------------ keys and quota

def _key_row(k: keys.ApiKey) -> dict:
    """A key as the UI sees it (never the secret). ``source``: where the key comes from (stored, netrc, cdsapirc);
    ``provider``: the data source it opens. Only sources with a monthly quota have ``usage``."""
    counted = sources.get(k.provider).has_quota
    return {"name": k.name, "quota": k.quota, "source": k.source, "provider": k.provider,
            "fingerprint": k.fingerprint, "usage": quota.info(k.fingerprint) if counted else None}


def sources_list() -> list[dict]:
    return [s.to_dict() for s in sources.SOURCES.values()]


def keys_list() -> dict:
    """Every key; ``default`` is the Earth Data Hub default, ``defaults`` the default of each source."""
    return {"default": keys.default_name(), "defaults": {p: keys.default_name(p) for p, s in sources.SOURCES.items() if s.needs_key},
            "keys": [_key_row(k) for k in keys.list_keys()]}


def key_status(name=None, provider: str = sources.EDH) -> dict | None:
    k = _key(name, provider)
    return _key_row(k) if k else None


def key_add(name: str, secret: str, quota_: int | None = None, check: bool = True,
            provider: str = sources.EDH) -> dict:
    try:
        src = sources.get(provider)
    except ValueError as e:
        return {"ok": False, "msg": str(e)}
    if check:
        ok, msg = asyncio.run(keys.validate(secret, provider))
        if not ok:
            return {"ok": False, "msg": msg}
    try:
        k = keys.add_key(name, secret, None if quota_ is None else int(quota_), provider=provider)
    except ValueError as e:
        return {"ok": False, "msg": str(e)}
    if check and src.has_quota:
        quota.add(k.fingerprint, 1)
    return {"ok": True, "name": k.name}


def key_test(name: str) -> dict:
    k = keys.find_key(name)
    ok, msg = asyncio.run(keys.validate(k.secret, k.provider))
    if sources.get(k.provider).has_quota:
        quota.add(k.fingerprint, 1)
    return {"ok": ok, "msg": msg}


def key_remove(name: str) -> dict:
    keys.remove_key(name)
    return {"ok": True}


def key_default(name: str) -> dict:
    keys.set_default(name)
    return {"ok": True}


def key_set_quota(name: str, quota_: int) -> dict:
    keys.set_quota(name, int(quota_))
    return {"ok": True}


def key_calibrate(name: str, used: int) -> dict:
    quota.calibrate(keys.get_key(name, sources.EDH).fingerprint, int(used))
    return {"ok": True}


# ------------------------------------------------------------------ catalogue and datasets

def collections(source: str = sources.EDH) -> list[dict]:
    """The dataset groups of a source: Earth Data Hub collections, or Climate Data Store product types."""
    if source == sources.ARCO:
        return arco.COLLECTIONS
    if sources.get(source).id == sources.CDS:
        from .sources.cds import catalog as cds_catalog

        return cds_catalog.categories()
    return catalog.collections()


def datasets(collection: str, source: str = sources.EDH) -> list[dict]:
    if source == sources.ARCO:
        return arco.DATASETS
    if sources.get(source).id == sources.CDS:
        from .sources.cds import catalog as cds_catalog

        return [dict(d, collection=d["category"], deprecated=bool(d["disabled"]), size="")
                for d in cds_catalog.datasets() if d["category"] == collection]
    return catalog.datasets(collection)


def cds_describe(dataset: str, key: str | None = None, refresh: bool = False) -> dict:
    """A CDS dataset's form as the app uses it; with a key, also which of its licences are not accepted yet
    (one free call)."""
    from .sources.cds import catalog as cds_catalog
    from .sources.cds.client import CDSClient

    from .sources.cds.output import dataset_projection

    if refresh:  # reloaded, e.g. after accepting a licence: the checks are made again
        with _CDS_CHECKED_LOCK:
            for k_ in [k_ for k_ in _CDS_CHECKED if k_.startswith(json.dumps(dataset) + "|")]:
                del _CDS_CHECKED[k_]
    d = cds_catalog.describe(dataset, refresh)
    d["projection"] = dataset_projection(dataset)
    d["licences_missing"] = None
    k = _key(key, sources.CDS)
    if k is not None and d["licences"]:
        async def accepted():
            async with CDSClient(k.secret, retries=2) as c:
                return await c.licences()
        try:
            have = asyncio.run(accepted())
            d["licences_missing"] = [l for l in d["licences"] if (l["id"], l["revision"]) not in have]
        except Exception:  # noqa: BLE001  (unknown: the form still works)
            pass
    return d


def cds_check(dataset: str, request: dict) -> dict:
    """Free, local check of a CDS request against the dataset's constraints: ``{field: [values]}`` that cannot
    be delivered (empty: fine), and the values still possible for each field."""
    from .sources.cds import catalog as cds_catalog

    table = cds_catalog.constraints(dataset)
    return {"invalid": cds_catalog.invalid(table, request), "allowed": cds_catalog.allowed(table, request)}


def cds_options(dataset: str, selection: dict) -> dict:
    """The dataset options that apply to a selection, with their possible values (local, free): what the form
    shows. ``selection``: the request fields chosen so far (variable, levels, options)."""
    from .sources.cds import catalog as cds_catalog

    return cds_catalog.option_state(cds_catalog.describe(dataset), cds_catalog.constraints(dataset), selection)


def dataset_load(info: dict, key: str | None, refresh: bool = False) -> dict:
    k = keys.get_key(key, info.get("source") or sources.EDH)
    url = info["url"]
    with _LOCK:
        ds = _DATASETS.get(url)
    if ds is None or refresh:
        ds = catalog.load_dataset(url, k.secret, counter=keys.counter(k), refresh=refresh, info=info)
        with _LOCK:
            _DATASETS[url] = ds
    return {"summary": ds.summary(),
            "variables": [{"name": v.name, "long_name": v.long_name, "units": v.units, "kind": v.kind,
                           "default_stat": v.default_stat(), **_grib(v.attrs)}
                          for v in ds.variables.values() if v.kind != "unsupported"],
            "levels": None if ds.levels is None else ds.levels.tolist(), "level_dim": ds.meta.level_dim,
            "projection": projection.latlon(projection.regional_extent(ds.lat, ds.lon))}


def _combined(s: JobSpec) -> JobSpec:
    """Check and tidy a combined job (several datasets into one store), in place: parts without variables are
    dropped, two parts of the same dataset become one, clashing output names get the dataset's tag, and the
    job's own dataset fields mirror the first part. A single remaining part makes it a plain job."""
    if not s.parts:
        return s
    if s.source != sources.EDH:
        raise ValueError("combining datasets into one store is available for Earth Data Hub datasets only")
    merged: dict[tuple, object] = {}
    for p in s.parts:
        if not p.variables:
            continue
        k = (p.collection, p.dataset)
        if k in merged:
            m = merged[k]
            m.variables += [v for v in p.variables if v not in m.variables]
            m.stats.update(p.stats)
            m.rename.update(p.rename)
            if m.levels is not None and p.levels is not None:
                m.levels = sorted({*m.levels, *p.levels}, reverse=True)
            else:
                m.levels = None
        else:
            merged[k] = p
    parts = resolve_names(list(merged.values()))
    if not parts:
        raise PlanError("select at least one variable")
    s.parts = parts
    first = s.part_spec(0)
    s.dataset, s.collection, s.dataset_url = first.dataset, first.collection, first.dataset_url
    s.variables, s.levels, s.rename = first.variables, first.levels, first.rename
    if len(parts) == 1:  # a plain job, with the dataset's own period and statistics
        s.time, s.parts = first.time, []
    return s


def _part_plans(s: JobSpec) -> list[Plan]:
    """The plan of every part of a combined job; datasets not described yet are loaded (cached on disk)."""
    plans = []
    for i in range(len(s.parts)):
        ps = s.part_spec(i)
        with _LOCK:
            ds = _DATASETS.get(ps.dataset_url or "")
        if ds is None:
            info = catalog.dataset_info(ps)
            k = keys.get_key(s.download.key)
            ds = catalog.load_dataset(info["url"], k.secret, counter=RequestCounter(k.fingerprint), info=info)
            with _LOCK:
                _DATASETS[info["url"]] = ds
            s.parts[i].dataset_url = info["url"]
        plans.append(_cached_plan(ps, ds))
    return plans


def _grib(a: dict) -> dict:
    """What a variable's GRIB attributes say about it (for the variable's info pop-up)."""
    std = a.get("standard_name")
    return {"param_id": a.get("GRIB_paramId"), "short_name": a.get("GRIB_shortName") or a.get("GRIB_cfVarName"),
            "standard_name": std if std and std != "unknown" else None,
            "step_type": a.get("GRIB_stepType"), "level_type": a.get("GRIB_typeOfLevel")}


def param_info(param_id: int) -> dict:
    """A GRIB parameter from the ECMWF Parameter Database (public, cached): name, units, description."""
    from . import params

    try:
        return {"ok": True, **params.info(int(param_id))}
    except Exception as e:  # noqa: BLE001 - the pop-up says it could not be read
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "url": params.PAGE.format(id=int(param_id))}


PLAN_CACHE_SIZE = 6  # plans kept in memory
PLAN_CACHE_CHUNKS = 3_000_000  # and their chunk entries at most (about 160 bytes each); the newest is always kept
_PLAN_CACHE: "OrderedDict[str, Plan]" = OrderedDict()
_PLAN_BUSY: dict[str, threading.Lock] = {}  # one build per selection: a second caller waits and reuses it


def _without_output(s: JobSpec) -> dict:
    """What a plan is built from: the spec without the output's layout, encoding and place, which only the views
    computed from the plan use (``chunking``, ``structure``, estimates). The memory limit groups the tiles."""
    d = s.to_dict()
    d.pop("output", None)
    d["regrid"].pop("min_valid")  # changes values, not the plan
    d["download"] = {"memory_gb": s.download.memory_gb}
    return d


def _cached_plan(s: JobSpec, ds) -> Plan:
    """``Plan(s, ds)``, built once for a selection: choosing a chunk layout, an encoding or a format, or coming
    back to an earlier selection, reuses it (a long global selection takes tens of seconds to plan). Each caller
    gets its own shallow copy carrying its own spec; the chunk tables are shared and only read."""
    key = json.dumps([id(ds), _without_output(s)], sort_keys=True, default=str)
    with _LOCK:
        busy = _PLAN_BUSY.setdefault(key, threading.Lock())
    with busy:
        with _LOCK:
            p = _PLAN_CACHE.get(key)
            if p is not None:
                _PLAN_CACHE.move_to_end(key)
        if p is None:
            p = Plan(s, ds)
            with _LOCK:
                _PLAN_CACHE[key] = p
                while len(_PLAN_CACHE) > 1 and (len(_PLAN_CACHE) > PLAN_CACHE_SIZE or sum(
                        x.n_requests for x in _PLAN_CACHE.values()) > PLAN_CACHE_CHUNKS):
                    old, _ = _PLAN_CACHE.popitem(last=False)
                    _PLAN_BUSY.pop(old, None)
    q = copy.copy(p)
    q.spec = s
    q.warnings = list(p.warnings)
    return q


def _plan(spec: dict) -> Plan:
    s = JobSpec.from_dict(spec)
    ds = _DATASETS.get(s.dataset_url or "")
    if ds is None:
        raise PlanError("the dataset is not loaded: reload it")
    return _cached_plan(s, ds)


# ------------------------------------------------------------------ plan, sample

CDS_SHAPES_CHECKED = 12  # costing calls per plan at most (one per distinct request size)
_CDS_COSTS_LOCK = threading.Lock()  # plans run in worker threads
CDS_CHECKED_TTL = 600  # s: a plan's costing and licence check is reused this long while the output is changed
_CDS_CHECKED_LOCK = threading.Lock()
_CDS_CHECKED: "OrderedDict[str, tuple]" = OrderedDict()  # dataset|selection|key -> (time, plan and its checks)
_CDS_COSTS: dict[tuple[str, str], dict] = {}  # (dataset, request hash) -> costing answer: the form plans often


def cds_plan(spec: dict, follow: bool = False) -> dict:
    """The CDS requests a spec needs, checked for free: the dataset's real cost limit and the cost of each
    distinct request size (costing), the constraints (local), the licences (one call). Needs no queue."""
    from .sources.cds import catalog as cds_catalog
    from .sources.cds.client import AuthError, CDSClient, CDSError
    from .sources.cds.planner import CdsPlan, default_limit, fit_costs
    from .util import read_json, write_json_atomic
    from .paths import cache_dir

    try:
        s = JobSpec.from_dict(spec)
        desc = cds_catalog.describe(s.dataset)
        table = cds_catalog.constraints(s.dataset)
        limits_path = cache_dir() / "cds_limits.json"
        limits = read_json(limits_path, {}, dict)
        p = CdsPlan(s, desc, table, limit=default_limit(s.dataset, limits))
    except (PlanError, ValueError, KeyError) as e:
        return {"ok": False, "error": str(e.args[0] if isinstance(e, KeyError) and e.args else e)}
    except NETWORK_ERRORS as e:
        return {"ok": False, "error": f"the Climate Data Store cannot be reached: {e or type(e).__name__}"}
    ck = f"{json.dumps(s.dataset)}|{json.dumps(_without_output(s), sort_keys=True, default=str)}|{s.download.key}"
    with _CDS_CHECKED_LOCK:
        hit = _CDS_CHECKED.get(ck)
    if hit and time.monotonic() - hit[0] < CDS_CHECKED_TTL:  # only the output changed: no CDS calls
        p0, res = hit[1]
        q = copy.copy(p0)
        q.spec = s
        return {**res, **_cds_layout(q, follow)}
    k = _key(s.download.key, sources.CDS)
    checked, missing, note, key_refused = False, None, None, False

    async def check(p):
        async with CDSClient(k.secret, retries=2) as c:
            async def costing(r):
                key = (s.dataset, r.hash)
                with _CDS_COSTS_LOCK:
                    hit = _CDS_COSTS.get(key)
                if hit is None:
                    hit = await c.costing(s.dataset, r.inputs)
                    with _CDS_COSTS_LOCK:
                        _CDS_COSTS[key] = hit
                        while len(_CDS_COSTS) > 5000:
                            _CDS_COSTS.pop(next(iter(_CDS_COSTS)), None)
                return hit

            have = await c.licences() if desc["licences"] else set()
            p = await fit_costs(p, lambda lim: CdsPlan(s, desc, table, limit=lim), costing, CDS_SHAPES_CHECKED)
            if p.limit != limits.get(s.dataset):  # the dataset's own limit, for the next plans
                limits[s.dataset] = p.limit
                write_json_atomic(limits_path, limits)
            return p, [l for l in desc["licences"] if (l["id"], l["revision"]) not in have]

    if k is None:
        note = "add a Climate Data Store key to check the costs and licences"
    else:
        try:
            p, missing = asyncio.run(check(p))
            checked = True
        except AuthError as e:
            note, key_refused = f"the Climate Data Store refused the key: {e}", True
        except (CDSError, *NETWORK_ERRORS) as e:
            note = f"costs not checked: {e or type(e).__name__}"
    alt = None
    if s.area.mode == "points" and desc["tier"] == "grib":
        ts = f"{s.dataset}-timeseries"
        if any(d["id"] == ts for d in cds_catalog.datasets()):
            alt = {"dataset": ts, "requests": len(s.area.points),
                   "note": "time series for points come from a faster archive: one request per point"}
    res = {"ok": True, "summary": p.summary(), "requests": [r.to_dict() for r in p.requests[:500]],
           "invalid": p.invalid(), "licences_missing": missing, "checked": checked, "note": note,
           "key_refused": key_refused, "alternative": alt}
    if (checked and not missing) or k is None:  # a refusal, a missing licence or an error is asked again
        with _CDS_CHECKED_LOCK:
            _CDS_CHECKED[ck] = (time.monotonic(), (p, res))
            while len(_CDS_CHECKED) > 32:
                _CDS_CHECKED.popitem(last=False)
    return {**res, **_cds_layout(p, follow)}


def _copy(plans, disk: dict) -> dict:
    """What a plan shows about the regridded copy, when both grids are saved: its size and place. The copy's disk
    is added to ``disk``, which is for the original alone."""
    plans = plans if isinstance(plans, list) else [plans]
    if plans[0].spec.regrid.save != "both":
        return {"disk": disk}
    copies = [store_plans(p)[1] for p in plans]
    st = _merge_struct([structure.describe(p, chunking.compression_ratio(p)) for p in copies])
    s, own = copies[0].spec, _disk(copies, st["disk"], 0)
    return {"copy": {"name": s.output.name, "space": list(copies[0].shape_space), "step": s.regrid.step,
                     "disk": own["final"], "paths": _paths(s)},
            # finished one after the other: at the highest, one store's work beside the other's data
            "disk": {**disk, "final": disk["final"] + own["final"],
                     "peak": max(disk["peak"] + st["disk"], disk["final"] + own["peak"])}}


def _paths(s: JobSpec) -> dict:
    return {"zarr": str(s.zarr_path) if s.output.export_zarr else None,
            "icechunk": str(s.icechunk_path) if s.output.keep_icechunk else None}


def _disk(plans, final: float, download: float) -> dict:
    """Disk the outputs take in the output folder, at the end and at the highest (``chunking.disk_need``)."""
    plans = plans if isinstance(plans, list) else [plans]
    s = plans[0].spec
    spool = 0.0 if s.download.spool_dir else min(s.download.max_spool_gb * 1e9, download or 0.0)
    return chunking.disk_need(s.output, final, any(chunking.export_needs_rechunk(p) for p in plans), spool,
                              rewrite=chunking.units_rewrite_chunks(plans))


def _shards(p) -> dict | None:
    """Chunk files per variable, and shard files when sharding: for the first time-dependent variable."""
    vp = next((v for v in p.vars if v.var.kind != "static"), p.vars[0]) if p.vars else None
    if vp is None:
        return None
    ch, dims, sh = p.export_chunks(vp), p.out_dims(vp), p.export_shards(vp)
    size = dict(zip(dims, p.out_shape(vp)))
    return {"chunks": math.prod(math.ceil(size[d] / c) for d, c in zip(dims, ch)),
            "files": math.prod(math.ceil(size[d] / c) for d, c in zip(dims, sh)) if sh else None}


def _cds_layout(p, follow: bool) -> dict:
    """The Zarr store a CDS plan will most likely produce (see ``CdsOutput.preview``): chunk layouts, shards and
    structure, as for Earth Data Hub. Empty when the output is not a store or cannot be told yet."""
    from .sources.cds.output import CdsOutput

    if p.desc.get("tier") not in ("grib", "netcdf") or not p.convert or not p.variables:
        return {}
    try:
        out = CdsOutput.preview(p)
    except (PlanError, ValueError) as e:
        return {"struct_error": str(e)}
    if out is None or not out.vars:
        return {}
    rec = chunking.recommend(out)
    if follow:
        out.spec.output.chunk_layout = rec[0]
    ratio = chunking.compression_ratio(out)
    struct = structure.describe(out, ratio)
    struct["notes"] = out.preview_notes
    return {"rec": list(rec), "layout": out.spec.output.chunk_layout, "rows": chunking.analyze(out),
            "shards": _shards(out), "struct": struct,
            **_copy(out, _disk(out, struct["disk"], p.summary().get("download_bytes_est") or 0))}


def _merge_struct(structs: list[dict]) -> dict:
    """One store description for the parts of a combined job: shared coordinates once, every part's variables."""
    out = dict(structs[0])
    names = {c["name"] for c in out["coords"]}
    out["coords"] = list(out["coords"]) + [c for d in structs[1:] for c in d["coords"] if c["name"] not in names]
    out["data"] = [x for d in structs for x in d["data"]]
    for k in ("raw", "disk", "files"):
        out[k] = sum(d[k] for d in structs)
    return out


def _merge_est(ests: list[dict]) -> dict:
    out = dict(ests[0])
    for k in ("download", "raw", "zarr"):
        out[k] = sum(e[k] for e in ests)
    for k in ("download_measured", "zarr_measured"):
        out[k] = all(e[k] for e in ests)
    for k in ("download", "zarr"):  # relative errors: the parts' absolute errors add in quadrature
        errs = [e.get(f"{k}_err") for e in ests]
        out[f"{k}_err"] = (math.sqrt(sum((r * e[k]) ** 2 for r, e in zip(errs, ests))) / out[k]
                           if out[k] and all(r is not None for r in errs) else None)
    out["ratios"] = {n: r for e in ests for n, r in e["ratios"].items()}
    out["eta_s"] = sum(e["eta_s"] for e in ests) if all(e["eta_s"] for e in ests) else None
    return out


def _combined_plan(spec: dict, connections: int, follow: bool) -> dict:
    try:
        s = _combined(JobSpec.from_dict(spec))
        if not s.parts:
            return plan(s.to_dict(), connections, follow)
        plans = _part_plans(s)
    except (PlanError, ValueError, KeyError) as e:
        return {"ok": False, "error": str(e.args[0] if isinstance(e, KeyError) and e.args else e)}
    except NETWORK_ERRORS as e:
        return {"ok": False, "error": f"the data source cannot be reached: {e or type(e).__name__}"}
    why = store.parts_compatible(plans)
    if why:
        return {"ok": False, "error": f"these datasets cannot share one store: {why}"}
    why, warnings = _extension_check(plans)
    if why:
        return {"ok": False, "error": why}
    rec = chunking.recommend(plans[0])
    if follow:
        for p in plans:
            p.spec.output.chunk_layout = rec[0]
    ests, structs = [], []
    for p in plans:
        smp = sample.last_result(p.ds.url)
        smp = smp if smp and smp.get("dataset") == p.ds.url else None
        e = sample.estimate(p, smp, connections, chunking.compression_ratio(p))
        ests.append(e)
        structs.append(structure.describe(p, chunking.compression_ratio(p), e.get("ratios")))
    p0, o = plans[0], plans[0].spec.output
    smp0 = sample.last_result(p0.ds.url)
    smp0 = smp0 if smp0 and smp0.get("dataset") == p0.ds.url else None
    k = _key(s.download.key)
    n_requests = sum(p.n_requests for p in plans)
    summary = combined_summary(plans)
    return {"ok": True, "summary": {**summary, "warnings": [*summary["warnings"], *warnings]}, "rec": list(rec), "layout": o.chunk_layout,
            "rows": chunking.analyze(p0), "est": _merge_est(ests), "shards": _shards(p0),
            "struct": _merge_struct(structs),
            **_copy(plans, _disk(plans, sum(e["zarr"] for e in ests), sum(e["download"] for e in ests))),
            "paths": _paths(s.stores()[0]),
            "n_requests": n_requests, "sample": smp0,
            "sample_n": min(sample.DEFAULT_REQUESTS, n_requests),
            "sample_requests": sample.DEFAULT_REQUESTS,
            "key": _key_row(k) if k else None,
            "parts": [{"dataset": p.spec.dataset, "variables": list(p.spec.variables),
                       "rename": dict(p.spec.rename), "requests": p.n_requests,
                       "outputs": [n for vp in p.vars for n in vp.out_names],
                       "first": str(p.labels[0]) if p.n_periods else None,
                       "last": str(p.labels[-1]) if p.n_periods else None} for p in plans]}


def _extension_check(plans: list) -> tuple[str | None, list[str]]:
    """Why the plans of a job cannot extend its store, before it is launched, and warnings (a gap they leave)."""
    o = plans[0].spec.output
    if o.target_mode != "extend" or not o.target_store:
        return None, []
    path = plans[0].spec.icechunk_path
    repo = store.open_repo(path) if path.is_dir() else None
    if repo is None:
        return f"{path} is not an Icechunk repository", []
    why = store.check_extension(repo, plans, o.extend_direction)
    gap = None if why else store.extension_gap(repo, plans[0], o.extend_direction)
    return why, [gap] if gap else []


def plan(spec: dict, connections: int, follow: bool) -> dict:
    """Everything the form shows about a spec: summary, chunk layouts, size estimates, dataset structure."""
    if spec.get("source") == sources.CDS:
        if spec.get("parts"):
            return {"ok": False, "error": "combining datasets into one store is available for Earth Data Hub "
                                          "datasets only"}
        return cds_plan(spec, follow)
    if spec.get("parts"):
        return _combined_plan(spec, connections, follow)
    try:
        p = _plan(spec)
    except (PlanError, ValueError) as e:
        return {"ok": False, "error": str(e)}
    except NETWORK_ERRORS as e:
        return {"ok": False, "error": f"the data source cannot be reached: {e or type(e).__name__}"}
    why, warnings = _extension_check([p])
    if why:
        return {"ok": False, "error": why}
    rec = chunking.recommend(p)
    if follow:
        p.spec.output.chunk_layout = rec[0]
    smp = sample.last_result(p.ds.url)
    if not (smp and smp.get("dataset") == p.ds.url):
        smp = None
    est = sample.estimate(p, smp, connections, chunking.compression_ratio(p))
    o = p.spec.output
    shards = _shards(p)
    k = None if p.ds.arco else _key((spec.get("download") or {}).get("key"))
    summary = p.summary()
    return {"ok": True, "summary": {**summary, "warnings": [*summary["warnings"], *warnings]}, "rec": list(rec), "layout": o.chunk_layout,
            "rows": chunking.analyze(p), "est": est, "shards": shards,
            "struct": structure.describe(p, chunking.compression_ratio(p), est.get("ratios")),
            **_copy(p, _disk(p, est["zarr"], est["download"])),
            "paths": _paths(p.spec.stores()[0]),
            "n_requests": p.n_requests, "sample": smp,
            "sample_n": sample.default_requests(p),
            "sample_requests": sample.DEFAULT_REQUESTS,
            "key": _key_row(k) if k else None}


def sample_run(spec: dict, key: str | None, n: int, emit=None) -> dict:
    """Download ``n`` of the job's own chunks. A combined job shares them out over its datasets, each sampled
    with its own plan (each dataset keeps its own sample)."""
    s = JobSpec.from_dict(spec)
    if s.parts:
        _combined(s)  # in place; a single remaining part makes it a plain job
    plans = _part_plans(s) if s.parts else [_plan(s.to_dict())]
    k = keys.get_key(key, s.source)
    counter = keys.counter(k)
    shares = [n // len(plans) + (i < n % len(plans)) for i in range(len(plans))]
    done = 0
    for p, m in zip(plans, shares):
        if m < 1:
            continue
        prog = (lambda i, t, base=done: emit({"i": base + i, "total": n})) if emit else None
        asyncio.run(sample.run(p, k.secret, counter, n=m, progress=prog))
        done += m
    return {"n": done}


# ------------------------------------------------------------------ jobs and stores

def _store_paths(s: JobSpec) -> set[Path]:
    """Every path a job may write a store to."""
    return {p.resolve() for x in s.stores() for p in (x.icechunk_path, x.zarr_path)}


def job_start(spec: dict) -> dict:
    s = JobSpec.from_dict(spec)
    if s.regrid.save == "both" and s.output.target_mode == "extend":
        raise ValueError("only one store can be extended at a time: save the original grid or the regridded one")
    src = sources.require_jobs(s.source)
    try:
        keys.get_key(s.download.key, src.id)
    except KeyError as e:
        raise ValueError(e.args[0] if e.args else f"add a {src.title} API key first") from None
    if s.parts:  # several datasets into one store: all must fit before anything is downloaded
        _combined(s)
        if s.parts:
            why = store.parts_compatible(_part_plans(s))
            if why:
                raise ValueError(f"these datasets cannot share one store: {why}")
    name = s.output.name
    s.output.check()
    out = Path(s.output.directory).expanduser()
    if (file := next((p for p in (out, *out.parents) if p.exists() and not p.is_dir()), None)) is not None:
        raise ValueError(f"{s.output.directory} cannot be the output directory: {file} is a file")
    for path in filter(None, (s.output.directory, s.output.target_store, s.download.spool_dir)):
        gone = netstore.not_connected(path)
        if gone:
            raise ValueError(f"the storage {gone['host']} is not connected: connect it again in the output step")
    if not 1 <= int(s.download.connections) <= 64:
        raise ValueError("connections must be between 1 and 64")
    _check_workers(s.download.max_workers)
    if src.id == sources.CDS:
        if s.output.target_mode == "extend":
            raise ValueError("extending an existing store is not available for Climate Data Store jobs yet")
        if not 1 <= int(s.cds.max_inflight) <= 32:
            raise ValueError("requests waiting on the CDS must be between 1 and 32")
        files = Path(s.output.directory).expanduser() / f"{name}.files"
        if files.exists():
            raise ValueError(f"output {name} already exists in {s.output.directory}; choose another name")
    with runner.file_lock(runner.jobs_dir() / "start.lock"):  # a double click starts one job
        if s.output.target_mode == "extend":
            if not s.icechunk_path.exists():
                raise ValueError(f"target Icechunk repository {s.icechunk_path} does not exist")
        else:
            for x in s.stores():
                if x.icechunk_path.exists() or x.zarr_path.exists():
                    raise ValueError(f"output {x.output.name} already exists in {x.output.directory}; "
                                     f"choose another name")
        mine = _store_paths(s)
        for j in runner.list_jobs():
            if j.get("status") in runner.FINISHED or not j.get("spec"):
                continue
            try:
                theirs = _store_paths(JobSpec.from_dict(j["spec"]))
            except Exception:  # noqa: BLE001
                continue
            if mine & theirs:
                raise ValueError(f"job {j['id']} ({j.get('status')}) already writes this output: resume or "
                                 f"delete it, or choose another name")
        Path(s.output.directory).expanduser().mkdir(parents=True, exist_ok=True)
        d = runner.create_job(s)
    return {"id": d.name, "pid": runner.launch(d)}


def jobs_list() -> list[dict]:
    out = runner.list_jobs()
    me = runner.whoami()
    with _LOCK:
        takeovers = {k: dict(v) for k, v in _TAKEOVERS.items()}
    for j in out:
        # os.path: Path.exists raises for a store on a network mount that died
        j["outputs_exist"] = [o for o in j.get("outputs") or [] if os.path.exists(o)]
        j["mine"] = (j.get("run_by") or j.get("created_by") or me) == me
        if j["id"] in takeovers:
            j["takeover"] = takeovers[j["id"]]
    return out


def jobs_folder() -> dict:
    """Where jobs are kept, and whether the folder is shared with other accounts."""
    from .paths import jobs_dir, shared_jobs_dir

    return {"path": str(jobs_dir()), "shared": shared_jobs_dir() is not None, "user": runner.whoami()}


def _resume_key(spec: dict, key: str | None) -> keys.ApiKey:
    """The key a resume runs with: the one asked for, else the job's own (when this account has it), else this
    account's default. In a shared jobs folder the job may have been started by a colleague, whose key names
    mean nothing here."""
    src = sources.require_jobs(spec.get("source") or sources.EDH)
    if key:
        try:
            return keys.get_key(key, src.id)
        except KeyError as e:
            raise ValueError(e.args[0] if e.args else f"no {src.title} key {key!r}") from None
    try:
        return keys.get_key((spec.get("download") or {}).get("key"), src.id)
    except KeyError:
        try:
            return keys.get_key(None, src.id)
        except KeyError as e:
            raise ValueError(e.args[0] if e.args else f"add a {src.title} API key first") from None


def _set_job_key(d: Path, k: keys.ApiKey) -> None:
    """Record the key (by name; never the secret) the next run uses, and who resumed with it."""
    runner.record_key(d, k.name or None)


def job_resume(jid: str, key: str | None = None) -> dict:
    """Start a stopped job again, with ``key`` (a name in this account) or the job's own key when this account
    has it, else this account's default key."""
    d = runner.resolve(jid)
    st = runner.status(d)
    if st.get("alive"):
        raise ValueError(f"job {d.name} is running" + (f" (by {st['run_by']})" if st.get("run_by") else "")
                         + ": take it over to continue it with your key")
    k = _resume_key(st.get("spec") or {}, key)
    _set_job_key(d, k)
    return {"pid": runner.launch(d), "key": k.name}


_TAKEOVERS: dict[str, dict] = {}  # job id -> {"key", "since", "error"}: running jobs this agent waits to resume
TAKEOVER_WAIT = 30 * 60  # seconds: a pause waits for the unit being processed, which can take a while


def job_takeover(jid: str, key: str | None = None) -> dict:
    """Continue a running job (e.g. one waiting for its key's quota) with ``key``: ask its worker to pause, then
    resume it here as soon as it has stopped. The worker may belong to another account: it reads the pause from
    control.json. The resume happens in this agent, so it needs the app to stay open until then."""
    import time

    d = runner.resolve(jid)
    st = runner.status(d)
    k = _resume_key(st.get("spec") or {}, key)
    if not st.get("alive"):
        return {**job_resume(jid, k.name), "waited": False}
    with _LOCK:
        if d.name in _TAKEOVERS and not _TAKEOVERS[d.name].get("error"):
            return {"waiting": True}
        _TAKEOVERS[d.name] = {"key": k.name, "since": time.time(), "error": None}
    runner.stop(d, "pause")

    def wait():
        t0 = time.time()
        while time.time() - t0 < TAKEOVER_WAIT:
            time.sleep(2)
            if not runner.status(d).get("alive"):
                break
        try:
            if runner.status(d).get("alive"):
                raise RuntimeError("the job did not stop within 30 minutes")
            job_resume(d.name, k.name)
            with _LOCK:
                _TAKEOVERS.pop(d.name, None)
        except Exception as e:  # noqa: BLE001 - the job card shows it
            with _LOCK:
                _TAKEOVERS[d.name] = {**_TAKEOVERS.get(d.name, {}), "error": f"{type(e).__name__}: {e}"}

    threading.Thread(target=wait, daemon=True, name=f"takeover-{d.name}").start()
    return {"waiting": True}


def job_stop(jid: str, action: str) -> dict:
    runner.stop(runner.resolve(jid), action)
    return {"ok": True}


def job_connections(jid: str, n: int) -> dict:
    runner.set_control(runner.resolve(jid), connections=int(n))
    return {"ok": True}


def _check_workers(n) -> None:
    if n is not None and int(n) < 1:
        raise ValueError("max workers must be at least 1 (leave it empty for no limit)")


def job_max_workers(jid: str, n: int | None = None) -> dict:
    """The most CPU cores the job may use (None: no limit). A running job follows within seconds; a stopped one
    starts with it when it is resumed."""
    _check_workers(n)
    runner.set_control(runner.resolve(jid), max_workers=int(n or 0))
    return {"ok": True}


def job_inflight(jid: str, n: int) -> dict:
    """CDS jobs: how many requests may wait on the CDS at once (applies at the next queue pass)."""
    if not 1 <= int(n) <= 32:
        raise ValueError("between 1 and 32")
    runner.set_control(runner.resolve(jid), max_inflight=int(n))
    return {"ok": True}


def job_requests(jid: str) -> dict:
    """The ledger of a CDS job: every request with its state (without the request bodies)."""
    from .util import read_json

    d = read_json(runner.resolve(jid) / "requests.json", {}, dict)
    keep = ("index", "state", "status", "start", "end", "fields", "variables", "levels", "size", "bytes_est",
            "submitted_at", "started", "finished", "attempts", "error", "job_id")
    return {"dataset": d.get("dataset"), "requests": [{k: e.get(k) for k in keep} for e in d.get("requests", [])]}


def job_delete(jid: str) -> dict:
    runner.delete(runner.resolve(jid))
    return {"ok": True}


LOG_TAIL = 2000  # lines shown when the log opens (what the viewer keeps)


def job_log(jid: str, offset: int = 0) -> dict:
    """New log lines from byte ``offset`` (0: the last LOG_TAIL lines); ``next`` is the offset to ask next."""
    p = runner.resolve(jid) / "log.txt"
    if not p.exists():
        return {"lines": [], "next": offset}
    with open(p, "rb") as f:
        size = f.seek(0, 2)
        if offset > size:  # log replaced
            offset = 0
        start = offset if offset else max(0, size - LOG_TAIL * 400)
        f.seek(start)
        data = f.read()
    cut = data.rfind(b"\n") + 1  # only whole lines; the rest comes next time
    lines = data[:cut].decode(errors="replace").splitlines()
    if not offset and start:
        lines = lines[1:]  # first line was cut in the middle
    return {"lines": lines[-LOG_TAIL:] if not offset else lines, "next": start + cut}


def store_structure(path: str) -> dict:
    p = Path(path)
    key = (str(p), (p / "zarr.json").stat().st_mtime if (p / "zarr.json").exists() else p.stat().st_mtime)
    with _LOCK:
        hit = _STORE_CACHE.pop(key, None)
    if hit is None:
        hit = structure.from_store(p)
    with _LOCK:
        _STORE_CACHE[key] = hit  # most recent last
        for k in [k for k in _STORE_CACHE if k[0] == key[0] and k != key]:  # store changed: drop the old view
            del _STORE_CACHE[k]
        while len(_STORE_CACHE) > 16:
            del _STORE_CACHE[next(iter(_STORE_CACHE))]
    return hit


def store_inspect(path: str) -> dict:
    return store.inspect_icechunk_for_extend(path)


def list_dirs(path: str = "") -> dict:
    """Sub-folders of ``path`` on this machine, for the output-folder picker. A path that does not exist (yet) shows its
    nearest existing parent, so a typed new folder still opens somewhere useful. ``recent``: folders earlier jobs wrote to."""
    p = Path(path or "~").expanduser()
    while not p.is_dir() and p.parent != p:
        p = p.parent
    try:
        names = sorted((d.name for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")), key=str.casefold)
    except OSError:
        names = []
    recent: list[str] = []
    try:
        for j in runner.list_jobs():
            for o in j.get("outputs") or []:
                d = str(Path(o).parent)
                if d not in recent:
                    recent.append(d)
    except OSError:
        pass
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": names[:500],
            "truncated": len(names) > 500, "home": str(Path.home()), "recent": recent[:5]}


def jobs_folder_set(path: str | None) -> dict:
    """Use ``path`` as this account's jobs folder (a folder shared with colleagues), or the private default when
    empty. Saved in this account's config.json; the server-wide /etc/sks-dl/config.json is the admin's."""
    from .paths import user_config
    from .util import read_json, write_json_atomic

    cfg = read_json(user_config(), {}, dict)
    path = (path or "").strip()
    if path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            raise ValueError("give an absolute path, e.g. /srv/sks-dl/jobs")
        p.mkdir(parents=True, exist_ok=True)
        if not os.access(p, os.W_OK):
            raise ValueError(f"{p} is not writable for {runner.whoami()}")
        cfg["jobs_dir"] = str(p)
    else:
        cfg.pop("jobs_dir", None)
    write_json_atomic(user_config(), cfg)
    from .paths import share_files

    share_files()
    return jobs_folder()


def storage_info(mount: dict | None = None) -> dict:
    """What the "Connect storage" dialog needs: why it cannot work here (or None), the storages connected before, the
    hosts of this account's SSH configuration, a local place for temporary chunks and, for a job's lost ``mount``,
    the login to connect it again."""
    return {"unsupported": netstore.unsupported(), "storages": netstore.listing(),
            "hosts": [h.alias for h in sshconfig.hosts()], "tmp": netstore.local_tmp(),
            "target": netstore.target_of(mount) if mount else None}


def storage_connect(host: str, user: str = "", port: int = 0, folder: str = "/", password: str = "",
                    point: str | None = None, accept: str | None = None) -> dict:
    """Mount an SFTP storage: {point}. {fingerprint} when the server is not known yet: call again with it as
    ``accept`` once the user trusts it."""
    netstore.check_login(host.strip(), user.strip(), port, folder)
    fp = netstore.check_host(host.strip(), user.strip(), int(port or 0), accept)
    if fp:
        return {"fingerprint": fp}
    return netstore.connect(host, user, port, folder, password, point)


def storage_disconnect(point: str) -> dict:
    for j in runner.list_jobs():
        if j.get("alive") and any(m.get("point") == point for m in j.get("storage") or []):
            raise ValueError(f"job {j['id']} is writing to this storage: pause it first")
    netstore.disconnect(point)
    return {"ok": True}


def folder_check(path: str) -> dict:
    """Can jobs write their output (and temporary chunks) to ``path``? Writes, reads back and deletes a tiny
    Icechunk repository there, so a network folder (an SMB or NFS mount of a NAS) is tried for real. Also says
    the free space, the filesystem, and whether colleagues could write there (shared jobs)."""
    import shutil as sh
    import tempfile
    import time

    import icechunk as ic
    import numpy as np
    import zarr

    p = Path(path).expanduser()
    out = {"path": str(p), "ok": False, "checks": []}

    def check(name, ok, detail=""):
        out["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        return ok

    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        check("folder", False, f"cannot create it: {e.strerror or e}")
        return out
    m = netstore.mount_of(p)
    out["fs"], out["mount"], out["source"] = m["fs"], m["point"], m["source"]
    out["network"] = netstore.is_network(m["fs"])
    try:
        u = sh.disk_usage(p)
        out["free_gb"], out["total_gb"] = u.free / 1e9, u.total / 1e9
        check("free space", u.free > 1e9, f"{u.free / 1e9:,.0f} GB free of {u.total / 1e9:,.0f} GB")
    except OSError as e:
        check("free space", False, str(e))
    if not check("writable", os.access(p, os.W_OK | os.X_OK), "" if os.access(p, os.W_OK) else
                 f"{runner.whoami()} cannot write here"):
        return out
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix=".sks-check-", dir=p))
    try:
        repo = ic.Repository.create(ic.local_filesystem_storage(str(tmp / "t.icechunk")))
        ses = repo.writable_session("main")
        g = zarr.open_group(ses.store, mode="w", zarr_format=3)
        a = g.create_array("x", shape=(64, 64), chunks=(32, 32), dtype="float32")
        a[:] = np.arange(64 * 64, dtype="float32").reshape(64, 64)
        ses.commit("check")
        repo2 = ic.Repository.open(ic.local_filesystem_storage(str(tmp / "t.icechunk")))
        back = zarr.open_group(repo2.readonly_session("main").store, mode="r")["x"][:]
        ok = bool(np.array_equal(back, np.arange(64 * 64, dtype="float32").reshape(64, 64)))
        check("Icechunk write, commit and read back", ok, f"{time.time() - t0:.1f} s")
    except Exception as e:  # noqa: BLE001 - shown in the UI
        check("Icechunk write, commit and read back", False, f"{type(e).__name__}: {e}")
    finally:
        sh.rmtree(tmp, ignore_errors=True)
    from .paths import shared_jobs_dir

    if shared_jobs_dir():
        st = p.stat()
        group_ok = bool(st.st_mode & 0o020)
        check("colleagues can write (shared jobs)", group_ok,
              "group-writable" if group_ok else "not group-writable: a colleague could not resume jobs writing "
              "here (for an SMB mount: file_mode=0660,dir_mode=2770 and the group in gid=)")
    out["ok"] = all(c["ok"] for c in out["checks"])
    return out


METHODS = {f.__name__: f for f in (
    hello, sources_list, keys_list, key_status, key_add, key_test, key_remove, key_default, key_set_quota, key_calibrate,
    collections, datasets, cds_describe, cds_check, cds_options, cds_plan, dataset_load, plan, sample_run, job_start, jobs_list, job_resume, job_stop,
    job_connections, job_max_workers, job_inflight, job_requests, job_delete, job_log, store_structure, store_inspect, list_dirs,
    param_info, job_takeover, jobs_folder, jobs_folder_set, folder_check, storage_info, storage_connect,
    storage_disconnect)}
