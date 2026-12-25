"""Icechunk output repository: layout, per-unit commits and export to a plain Zarr v3 store."""

import os

os.environ.setdefault("ICECHUNK_LOG", "error")

import asyncio
import itertools
import math
import shutil
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import icechunk as ic
import numpy as np
import pandas as pd
import zarr
from zarr.codecs import BloscCodec

from . import __version__, regrid
from .http import Fatal
from .planner import Plan
from .util import read_json



def compressors(o) -> list:
    from zarr.codecs import GzipCodec, ZstdCodec

    if o.compressor == "none":
        return []
    if o.compressor.startswith("blosc-"):
        return [BloscCodec(cname=o.compressor.split("-", 1)[1], clevel=int(_clip(o.clevel, 0, 9)), shuffle=o.shuffle)]
    if o.compressor == "zstd":
        return [ZstdCodec(level=int(_clip(o.clevel, 1, 22)))]
    if o.compressor == "gzip":
        return [GzipCodec(level=int(_clip(o.clevel, 1, 9)))]
    raise ValueError(f"unknown compressor {o.compressor}")


def _clip(v, lo, hi):
    return max(lo, min(hi, v))
KEEP_ATTRS = ("long_name", "units", "standard_name", "GRIB_paramId", "GRIB_shortName", "GRIB_cfVarName",
              "GRIB_stepType", "GRIB_typeOfLevel", "GRIB_name", "cds_variable")
CELL = {"hours": "{h} hours", "day": "1 day", "month": "1 month", "year": "1 year"}


def open_repo(path: Path) -> ic.Repository | None:
    st = ic.local_filesystem_storage(str(path))
    return ic.Repository.open(st) if ic.Repository.exists(st) else None


def job_of(path: Path) -> str | None:
    """The job whose layout a repository holds; None when there is no repository or its layout was never committed."""
    try:
        repo = open_repo(path) if path.is_dir() else None
        return zarr.open_group(repo.readonly_session("main").store, mode="r").attrs.get("edh_job_id") if repo else None
    except (FileNotFoundError, KeyError, ic.IcechunkError):
        return None


def foreign_zarr(path: Path, job_id: str | None) -> bool:
    """Whether ``path`` holds anything that is not the exported Zarr store of job ``job_id``: never replaced."""
    path = Path(path)
    if not os.path.lexists(path):
        return False
    if path.is_symlink() or not path.is_dir():
        return True
    if not any(path.iterdir()):
        return False
    meta = read_json(path / "zarr.json", {}, dict)
    attrs = meta.get("attributes") if isinstance(meta.get("attributes"), dict) else {}
    return not job_id or attrs.get("edh_job_id") != job_id


def creating(path: Path, job_id: str) -> Path:
    """Where the repository ``path`` is made before it gets its name."""
    return path.with_name(f".{path.name}.{job_id}.creating")


def create_repo(path: Path, plan: Plan, job_id: str) -> ic.Repository:
    """A new repository with the job's empty layout. It is made under another name and renamed once complete: a job
    stopped here (killed, disk full) finds no half-made repository when it resumes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = creating(path, job_id)
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        _create_repo(tmp, plan, job_id)
        try:
            if path.is_dir():
                path.rmdir()  # empty, checked by the caller: Windows does not rename onto a folder
            tmp.rename(path)
        except OSError as e:
            if job_of(path) not in (None, job_id):  # two jobs with one name, started together
                raise RuntimeError(f"{path} belongs to another job ({job_of(path)}); choose another output name") from e
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return open_repo(path)


def _create_repo(path: Path, plan: Plan, job_id: str) -> ic.Repository:
    repo = ic.Repository.create(ic.local_filesystem_storage(str(path)))
    s = repo.writable_session("main")
    g = zarr.open_group(s.store, mode="w", zarr_format=3, attributes=root_attrs(plan, job_id))
    _write_layout(g, plan)
    s.commit("initialize layout")
    return repo


def parts_compatible(plans: list[Plan]) -> str | None:
    """Why the parts of a combined job cannot share one store (None when they can): every part must give the same
    time axis and grid, levels of one vertical coordinate must agree, and no two outputs may share a name."""
    if not plans:
        return "no datasets selected"
    from .planner import align_parts

    why = align_parts(plans)
    if why:
        return why
    first = plans[0]
    seen: dict[str, str] = {}
    levels: dict[str, tuple[list, str]] = {}
    for p in plans:
        name = p.spec.dataset
        if p is not first:
            if (p.points is None) != (first.points is None) or (
                    p.points is not None and len(p.points) != len(first.points)):
                return f"{name}: the area differs from {first.spec.dataset}"
            for coord in ("out_lat", "out_lon"):
                a, b = np.asarray(getattr(p, coord), "f8"), np.asarray(getattr(first, coord), "f8")
                if a.shape != b.shape or not np.allclose(a, b, equal_nan=True):
                    return (f"{name} is on a different grid than {first.spec.dataset} ({a.size} vs {b.size} "
                            f"{coord[4:]}itudes): only datasets on the same grid can be combined (ERA5 single "
                            f"and pressure levels can; ERA5-Land cannot be combined with ERA5)")
        if p.has_levels:
            dim = p.ds.meta.level_dim
            have = levels.get(dim)
            if have is None:
                levels[dim] = (list(p.level_values), name)
            elif [float(x) for x in have[0]] != [float(x) for x in p.level_values]:
                return (f"{name} and {have[1]} both have {dim} but with different levels: select the same "
                        f"levels in both")
        for vp in p.vars:
            for n in vp.out_names:
                if n in seen:
                    return f"output {n!r} comes from both {seen[n]} and {name}"
                seen[n] = name
    return None


def parts_added(repo: ic.Repository, job_id: str) -> list[int]:
    """The parts of a combined job whose arrays are already in the repository."""
    g = zarr.open_group(repo.readonly_session("main").store, mode="r")
    return list((g.attrs.get("edh_parts_added") or {}).get(job_id) or [])


def add_part(repo: ic.Repository, plan: Plan, job_id: str, index: int) -> None:
    """Create the arrays of part ``index`` of a combined job in its repository (the first part made the
    coordinates). Recorded in the same commit, so a resumed job adds a part once."""
    if index in parts_added(repo, job_id):
        return
    s = repo.writable_session("main")
    g = zarr.open_group(s.store, mode="r+")
    if plan.has_levels:
        name = plan.ds.meta.level_dim
        if name not in g:
            _write_level_coord(g, plan)
        elif not np.array_equal(np.asarray(g[name][:], "f8"), np.asarray(plan.level_values, "f8")):
            raise Fatal(f"{plan.spec.dataset}: its {name} levels differ from those already in the store")
    clash = [n for vp in plan.vars for n in vp.out_names if n in g]
    if clash:
        raise Fatal(f"{plan.spec.dataset}: the store already has {', '.join(clash)}")
    _write_vars(g, plan)
    done = dict(g.attrs.get("edh_parts_added") or {})
    done[job_id] = sorted({*done.get(job_id, []), index})
    g.attrs["edh_parts_added"] = done
    s.commit(f"add {plan.spec.dataset} ({', '.join(n for vp in plan.vars for n in vp.out_names)})")


def combined_attrs(plans: list[Plan], spec) -> dict:
    """Global attributes that name every dataset of a combined store."""
    titles = [p.ds.info.get("title", p.spec.dataset) for p in plans]
    return {
        "title": " + ".join(titles) + " - subset",
        "source": " ".join(p.ds.url for p in plans),
        "source_dataset": " ".join(p.spec.dataset for p in plans),
        "source_datasets": [{"dataset": p.spec.dataset, "url": p.ds.url, "title": t,
                             "updated": p.ds.info.get("updated", ""),
                             "variables": [n for vp in p.vars for n in vp.out_names]}
                            for p, t in zip(plans, titles)],
        "edh_job": spec.to_dict(),
        "edh_plan": {"parts": [{k: v for k, v in p.summary().items() if k != "eta_s"} for p in plans]},
    }


def root_attrs(plan: Plan, job_id: str, status: str = "incomplete", extra: dict | None = None) -> dict:
    spec, ds = plan.spec, plan.ds
    a = {
        "title": f"{ds.info.get('title', spec.dataset)} - subset",
        "source": ds.url,
        "source_dataset": spec.dataset,
        "source_collection": spec.collection if spec.source == "edh" else spec.source,
        "source_updated": ds.info.get("updated", ""),
        "source_institution": ds.meta.attrs.get("institution", ""),
        "provider": getattr(plan, "provider", "Earth Data Hub (https://earthdatahub.destine.eu)"),
        "license": getattr(plan, "license", "CC-BY-4.0 (Copernicus ERA5; see the source dataset)"),
        "Conventions": "CF-1.8",
        "edh_job_id": job_id,
        "edh_status": status,
        "skysqueezer_version": __version__,
        "edh_job": spec.to_dict(),
        "edh_plan": {k: v for k, v in plan.summary().items() if k != "eta_s"},
        "history": f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} created by skysqueezer {__version__}",
    }
    if getattr(plan, "regridded", False):
        a["regridding"] = (f"first-order conservative (Jones 1999, doi:10.1175/1520-0493(1999)127<2204:FASOCR>2.0.CO;2) "
                           f"to {plan.regrid.step:g} degrees, before any time statistic; codes and directions: "
                           f"nearest source cell; missing where less than {100 * plan.regrid.min_valid:g}% of a cell's area has data")
    for k, v in (spec.output.extra_attrs or {}).items():
        if not k.startswith("edh_"):
            a[k] = v
    if extra:
        a.update(extra)
    return a


def _time_encoding(plan: Plan, base_units: str | None = None):
    units = base_units or plan.ds.time_units
    _, _, origin = units.partition(" since ")
    origin = pd.Timestamp(origin)
    labels = getattr(plan, "out_labels", plan.labels)
    hours = (labels - origin) / pd.Timedelta(hours=1)
    if "minutes" in units:
        minutes = (labels - origin) / pd.Timedelta(minutes=1)
        return np.round(minutes).astype("i8"), f"minutes since {origin:%Y-%m-%d %H:%M:%S}"
    if np.allclose(hours, np.round(hours)):
        return np.round(hours).astype("i8"), f"hours since {origin:%Y-%m-%d %H:%M:%S}"
    minutes = (labels - origin) / pd.Timedelta(minutes=1)
    return np.round(minutes).astype("i8"), f"minutes since {origin:%Y-%m-%d %H:%M:%S}"


def _write_layout(g: zarr.Group, plan: Plan) -> None:
    spec = plan.spec
    t = spec.time
    if getattr(plan, "out_periods", plan.n_periods):
        vals, units = _time_encoding(plan)
        attrs = {"units": units, "calendar": "proleptic_gregorian", "standard_name": "time",
                 "axis": "T"}
        if t.freq == "none" and t.tz_offset:
            attrs["long_name"] = f"local time (UTC{t.tz_offset:+d})"
            attrs["comment"] = f"local time, not UTC: subtract {t.tz_offset} h to get UTC"
        if t.freq != "none":
            attrs["long_name"] = "start of the aggregation period"
            if t.tz_offset:
                attrs["comment"] = (f"periods are cut in UTC{t.tz_offset:+d}; values are period starts in that "
                                    f"local time")
        a = g.create_array("valid_time", shape=vals.shape, dtype="i8", chunks=(len(vals),),
                           dimension_names=["valid_time"], attributes=attrs, fill_value=0)
        a[:] = vals
    if plan.has_levels:
        _write_level_coord(g, plan)
    lat_attrs = {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"}
    lon_attrs = {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"}
    if plan.points is not None:
        n = len(plan.points)
        a = g.create_array("point", shape=(n,), dtype="i4", chunks=(n,), dimension_names=["point"],
                           fill_value=0)
        a[:] = np.arange(n)
        names = np.array([p.name for p in plan.points], dtype=str)
        a = g.create_array("point_name", shape=(n,), dtype=str, chunks=(n,), dimension_names=["point"])
        a[:] = names
        for nm, vals, at in (("latitude", plan.out_lat, lat_attrs), ("longitude", plan.out_lon, lon_attrs),
                             ("requested_latitude", [p.lat for p in plan.points], lat_attrs),
                             ("requested_longitude", [p.lon for p in plan.points], lon_attrs)):
            a = g.create_array(nm, shape=(n,), dtype="f8", chunks=(n,), dimension_names=["point"],
                               attributes=dict(at, comment="nearest grid cell" if nm in ("latitude", "longitude") else "as requested"),
                               fill_value=np.nan)
            a[:] = np.asarray(vals, dtype="f8")
    elif getattr(plan, "curvilinear", False):  # projected grid (CERRA, CARRA): 2-D coordinates over (y, x)
        ny, nx = plan.shape_space
        for nm, n in (("y", ny), ("x", nx)):
            a = g.create_array(nm, shape=(n,), dtype="i4", chunks=(n,), dimension_names=[nm], fill_value=0,
                               attributes={"long_name": f"{nm} index of the source grid"})
            a[:] = np.arange(n)
        grid_attrs = {f"grid_{k}": v for k, v in (getattr(plan.grid, "attrs", None) or {}).items()}
        for nm, vals, at in (("latitude", plan.out_lat, lat_attrs), ("longitude", plan.out_lon, lon_attrs)):
            a = g.create_array(nm, shape=vals.shape, dtype="f8", chunks=vals.shape, dimension_names=["y", "x"],
                               attributes=dict(at, **grid_attrs), fill_value=np.nan)
            a[:] = vals
    else:
        for nm, vals, at in (("latitude", plan.out_lat, lat_attrs), ("longitude", plan.out_lon, lon_attrs)):
            a = g.create_array(nm, shape=vals.shape, dtype="f8", chunks=vals.shape, dimension_names=[nm],
                               attributes=at, fill_value=np.nan)
            a[:] = vals
    _write_vars(g, plan)


def _coords_attr(plan: Plan) -> str | None:
    """The CF ``coordinates`` attribute of data variables (points and projected grids have 2-D or extra ones)."""
    if plan.points is not None:
        return "latitude longitude point_name requested_latitude requested_longitude"
    if getattr(plan, "curvilinear", False):
        return "latitude longitude"
    return None


def _write_level_coord(g: zarr.Group, plan: Plan) -> None:
    lv = np.asarray(plan.level_values)
    name = plan.ds.meta.level_dim
    level_attrs = getattr(plan, "level_attrs", None) or (
        {"units": "hPa", "long_name": "pressure level", "positive": "down"} if name == "isobaricInhPa"
        else {"long_name": name})
    a = g.create_array(name, shape=lv.shape, dtype=lv.dtype, chunks=lv.shape, dimension_names=[name],
                       attributes=level_attrs, fill_value=0)
    a[:] = lv


def _cell_methods(plan: Plan, vp, stat: str) -> str | None:
    """The CF ``cell_methods`` of one output: its statistic in time, and in space for a regridded store."""
    out = []
    if getattr(plan, "regridded", False):
        out.append(f"area: {'mean' if regrid.averages(vp.var.name, vp.var.attrs) else 'point'}")
    if stat != "none":
        t = plan.spec.time
        method = {"first": "point", "min": "minimum", "max": "maximum"}.get(stat, stat)
        out.append(f"valid_time: {method} (interval: {CELL[t.freq].format(h=t.hours)})")
    if out:
        return " ".join(out)
    return vp.var.attrs.get("cell_methods") if "cell_methods" in KEEP_ATTRS else None


def laid_out_differently(repo: ic.Repository, plan: Plan, whole: bool = True) -> str | None:
    """Why a job cannot go on writing into the store it began: a version of the app that lays it out in another way
    (cells, times, default statistics) made it. ``whole`` False: an extended store, longer than the job's period."""
    g = zarr.open_group(repo.readonly_session("main").store, mode="r")
    what = None
    for vp in plan.vars:
        for stat, name in zip(vp.stats, vp.out_names):
            if name not in g:
                continue
            want, skip = tuple(plan.out_shape(vp)), 0 if whole or vp.var.kind == "static" else 1
            if tuple(g[name].shape)[skip:] != want[skip:]:
                what = "other cells or times"
            elif stat != "none" and g[name].attrs.get("cell_methods") != _cell_methods(plan, vp, stat):
                what = f"another statistic of {name} ({g[name].attrs.get('cell_methods')})"
    return what and (f"this job was begun by another version of SkySqueezer, which stored {what}: it cannot be "
                     "continued without mixing the two. Clone it and start it again under another name")


def _write_vars(g: zarr.Group, plan: Plan) -> None:
    spec = plan.spec
    t = spec.time
    coords = _coords_attr(plan)
    for vp in plan.vars:
        src = vp.var.attrs
        base = {k: src[k] for k in KEEP_ATTRS if k in src}
        for stat, name in zip(vp.stats, vp.out_names):
            attrs = dict(base, source_variable=vp.var.name, source_dataset=spec.dataset)
            if stat not in ("none", "first"):
                attrs["long_name"] = (f"{base.get('long_name', vp.var.name)}, {stat} over "
                                      f"{CELL[t.freq].format(h=t.hours)}")
            cells = _cell_methods(plan, vp, stat)
            if cells:
                attrs["cell_methods"] = cells
            if coords:
                attrs["coordinates"] = coords
            g.create_array(name, shape=plan.out_shape(vp), chunks=plan.out_chunks(vp),
                           dtype="f8" if spec.output.dtype == "float64" else "f4", fill_value=np.nan,
                           compressors=compressors(spec.output), dimension_names=list(plan.out_dims(vp)),
                           attributes=attrs)


def _block_shape(src_chunks, dst_unit, shape, budget_bytes, itemsize) -> list[int]:
    """Read/write block: aligned to the destination's write unit (shard or chunk) so no destination chunk is
    written twice, and to the source chunks where affordable so no source chunk is decoded twice."""
    blk = []
    for s, d, n in zip(src_chunks, dst_unit, shape):
        b = s * d // math.gcd(s, d)
        blk.append(min(n, b))
    # shrink along the dimension with most bytes, in multiples of the destination unit
    while math.prod(blk) * itemsize > budget_bytes:
        i = max(range(len(blk)), key=lambda k: blk[k] / dst_unit[k])
        if blk[i] <= dst_unit[i]:
            break
        blk[i] = max(dst_unit[i], (blk[i] // dst_unit[i] // 2) * dst_unit[i])
    return blk


def _rechunk_export(src_store, out: str, plan: "Plan | list[Plan]", memory_gb: float, progress=None) -> int:
    import itertools

    plans = plan if isinstance(plan, list) else [plan]
    src = zarr.open_group(src_store, mode="r")
    dst = zarr.open_group(out, mode="w", zarr_format=3, attributes=dict(src.attrs))
    o = plans[0].spec.output
    data_vars = {n: (p, vp) for p in plans for vp in p.vars for n in vp.out_names}
    # coordinates: small, copied whole
    for name, arr in src.arrays():
        if name in data_vars:
            continue
        a = dst.create_array(name, shape=arr.shape, dtype=arr.dtype, chunks=arr.shape or (1,),
                             fill_value=arr.fill_value, dimension_names=arr.metadata.dimension_names,
                             attributes=dict(arr.attrs))
        a[...] = arr[...]
    budget = memory_gb * 1e9 / 3
    blocks_all = []
    for name, (p, vp) in data_vars.items():
        arr = src[name]
        chunks, shards = p.export_chunks(vp), p.export_shards(vp)
        d = dst.create_array(name, shape=arr.shape, dtype=arr.dtype, chunks=chunks, shards=shards,
                             fill_value=arr.fill_value, compressors=compressors(o),
                             dimension_names=arr.metadata.dimension_names, attributes=dict(arr.attrs))
        blk = _block_shape(arr.chunks, shards or chunks, arr.shape, budget, arr.dtype.itemsize)
        ranges = [range(0, n, b) for n, b in zip(arr.shape, blk)]
        blocks_all.append((arr, d, blk, list(itertools.product(*ranges))))
    n_blocks = sum(len(b[3]) for b in blocks_all)
    done = 0
    for arr, d, blk, starts in blocks_all:
        for st in starts:
            sl = tuple(slice(s, min(s + b, n)) for s, b, n in zip(st, blk, arr.shape))
            d[sl] = arr[sl]
            done += 1
            if progress:
                progress(done, n_blocks)
    return n_blocks


# ---------------------------------------------------------------- the job's layout inside the repository
RECHUNK_BRANCH = "sks-rechunk"
STAGE = "_sks_extend"  # the new period of an extension, in the download layout, until it is merged
COMMIT_EVERY_S = 60


def _layout(arr) -> tuple:
    return tuple(arr.chunks), (tuple(arr.shards) if arr.shards else None)


def _region_blocks(src_chunks, dst_unit, shape, budget, itemsize, t0: int = 0, t1: int | None = None) -> list:
    """Slices covering ``shape`` (first dimension limited to ``[t0, t1)``), in memory-bounded blocks aligned to
    the destination's write unit (shard or chunk): every destination unit is written by one block only."""
    t1 = shape[0] if t1 is None else t1
    span = (t1 - t0, *shape[1:])
    blk = _block_shape(src_chunks, dst_unit, span, budget, itemsize)
    d0 = dst_unit[0]
    bt = max(d0, blk[0] // d0 * d0)
    edges = sorted({t0, t1, *range((t0 // bt + 1) * bt, t1, bt)})
    first = [slice(a, b) for a, b in itertools.pairwise(edges)]
    rest = [[slice(s, min(s + b, n)) for s in range(0, n, b)] for b, n in zip(blk[1:], shape[1:])]
    return [tuple(x) for x in itertools.product(first, *rest)]


def layout_changes(repo: ic.Repository, plan: "Plan | list[Plan]") -> dict:
    """The data variables of ``main`` whose chunks or shards differ from the job's layout: name -> (chunks,
    shards) wanted."""
    plans = plan if isinstance(plan, list) else [plan]
    g = zarr.open_group(repo.readonly_session("main").store, mode="r")
    out = {}
    for p in plans:
        for vp in p.vars:
            sh = p.export_shards(vp)
            want = (tuple(p.export_chunks(vp)), tuple(sh) if sh else None)
            for n in vp.out_names:
                if n in g and _layout(g[n]) != want:
                    out[n] = want
    return out


def in_job_layout(repo: ic.Repository, plan: "Plan | list[Plan]") -> bool:
    """Whether ``main`` is in the job's chunk layout and shards, and that layout is not the download's: the store
    was rechunked in place (its bytes can be copied as they are). Read from the store, so a crash between the
    rechunk and the job's state file cannot lose it."""
    plans = plan if isinstance(plan, list) else [plan]
    if layout_changes(repo, plans):
        return False
    return any(p.export_shards(vp) or tuple(p.export_chunks(vp)) != tuple(p.out_chunks(vp))
               for p in plans for vp in p.vars)


def rechunk_repo(repo: ic.Repository, plan: "Plan | list[Plan]", memory_gb: float = 16.0, progress=None,
                 stop=None, verify_progress=None, log=None) -> int | None:
    """Rewrite the data variables of ``main`` in the job's chunk layout and shards (the download writes the
    download layout: one chunk per unit, each written once).

    The work happens on a side branch, committed about every minute so a paused or crashed job resumes where
    it stopped; ``main`` keeps the download layout, readable, until the copy is verified identical, then
    moves to it. Returns the number of variables rewritten, or None when ``stop()`` asked to stop."""
    plans = plan if isinstance(plan, list) else [plan]
    o = plans[0].spec.output
    main = repo.lookup_branch("main")
    meta = {}
    if RECHUNK_BRANCH in repo.list_branches():
        tip = repo.lookup_branch(RECHUNK_BRANCH)
        meta = next(repo.ancestry(branch=RECHUNK_BRANCH)).metadata or {}
        if tip == main or meta.get("sks_rechunk_from") != main:  # done earlier, or made from another state
            repo.delete_branch(RECHUNK_BRANCH)
            meta = {}
    todo = layout_changes(repo, plans)
    if not todo:
        return 0
    src = zarr.open_group(repo.readonly_session(snapshot_id=main).store, mode="r")
    if not meta:
        repo.create_branch(RECHUNK_BRANCH, main)
        s = repo.writable_session(RECHUNK_BRANCH)
        g = zarr.open_group(s.store, mode="r+")
        for name, (chunks, shards) in todo.items():
            a = src[name]
            g.create_array(name, shape=a.shape, dtype=a.dtype, chunks=chunks, shards=shards,
                           fill_value=a.fill_value, compressors=compressors(o),
                           dimension_names=a.metadata.dimension_names, attributes=dict(a.attrs), overwrite=True)
        meta = {"sks_rechunk_from": main, "done": {}}
        s.commit("rechunk: the job's layout", metadata=meta)
    done = dict(meta.get("done") or {})
    budget = memory_gb * 1e9 / 3
    work = []
    for name, (chunks, shards) in todo.items():
        a = src[name]
        work.append((name, a, _region_blocks(a.chunks, shards or chunks, a.shape, budget, a.dtype.itemsize)))
    total = sum(len(b) for _, _, b in work)
    n = sum(min(done.get(name, 0), len(b)) for name, _, b in work)
    if log and n:
        log(f"rechunking resumes at block {n:,}/{total:,}")

    s = repo.writable_session(RECHUNK_BRANCH)
    g = zarr.open_group(s.store, mode="r+")
    last = time.monotonic()

    def commit(msg):
        nonlocal s, g, last
        if s.has_uncommitted_changes:
            s.commit(msg, metadata={"sks_rechunk_from": main, "done": done})
        s = repo.writable_session(RECHUNK_BRANCH)
        g = zarr.open_group(s.store, mode="r+")
        last = time.monotonic()

    for name, a, blocks in work:
        d = g[name]
        for k in range(done.get(name, 0), len(blocks)):
            if stop and stop():
                commit(f"rechunk: {n:,}/{total:,} blocks (paused)")
                return None
            d[blocks[k]] = a[blocks[k]]
            done[name] = k + 1
            n += 1
            if progress:
                progress(n, total)
            if time.monotonic() - last > COMMIT_EVERY_S:
                commit(f"rechunk: {n:,}/{total:,} blocks")
                d = g[name]
    commit("rechunk: all blocks")
    tip = repo.lookup_branch(RECHUNK_BRANCH)
    try:  # a wrong copy must never replace the data
        verify_export(src.store, repo.readonly_session(snapshot_id=tip).store, memory_gb=memory_gb,
                      progress=verify_progress)
    except ExportVerificationError as e:
        repo.delete_branch(RECHUNK_BRANCH)
        raise ExportVerificationError(str(e).replace("export verification", "rechunk verification")) from e
    repo.reset_branch("main", tip, from_snapshot_id=main)
    repo.delete_branch(RECHUNK_BRANCH)
    return len(todo)


def prune_history(repo: ic.Repository) -> int:
    """Drop every snapshot but the branch tips, then the data only they used (after a rechunk: the download
    layout copy). Returns the bytes freed."""
    now = datetime.now(timezone.utc)
    repo.expire_snapshots(now)
    return int(repo.garbage_collect(now).bytes_deleted)


def merge_extension(repo: ic.Repository, job_id: str, memory_gb: float = 16.0, progress=None) -> int:
    """Copy an extension's new period from its staging group into the store's arrays at its place in time,
    one block per destination shard or chunk, then drop the group: one commit. Returns the blocks copied."""
    s = repo.writable_session("main")
    g = zarr.open_group(s.store, mode="r+")
    ext = dict(g.attrs.get("edh_extensions") or {})
    rec = dict(ext.get(job_id) or {})
    if rec.get("merged") or STAGE not in g:
        return 0
    off = int(rec["offset"])
    sub = g[STAGE]
    budget = memory_gb * 1e9 / 3
    work = []
    for name, a in sub.arrays():
        d = g[name]
        blocks = _region_blocks(a.chunks, d.shards or d.chunks, d.shape, budget, a.dtype.itemsize,
                                t0=off, t1=off + a.shape[0])
        work.append((a, d, blocks))
    total = sum(len(b) for *_, b in work)
    n = 0
    for a, d, blocks in work:
        for sl in blocks:
            d[sl] = a[(slice(sl[0].start - off, sl[0].stop - off), *sl[1:])]
            n += 1
            if progress:
                progress(n, total)
    del g[STAGE]
    ext[job_id] = {**rec, "merged": True}  # "finished" comes with the attributes, ``update_extended_attrs``
    g.attrs["edh_extensions"] = ext
    s.commit(f"merge the extension of job {job_id}")
    return total


def set_attrs(repo: ic.Repository, attrs: dict, message: str) -> None:
    s = repo.writable_session("main")
    g = zarr.open_group(s.store, mode="r+")
    g.attrs.update(attrs)
    s.commit(message, allow_empty=True)  # a finish repeated after a crash may have nothing new to say


def update_extended_attrs(repo: ic.Repository, plan: Plan, job_id: str, extra: dict | None = None) -> None:
    s = repo.writable_session("main")
    g = zarr.open_group(s.store, mode="r+")
    hist = g.attrs.get("history", "")
    direction = plan.spec.output.extend_direction or "forward"
    entry = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} extended ({direction}) by skysqueezer {__version__}"
    attrs = {
        "edh_last_job_id": job_id,
        "edh_status": "complete",
        "history": f"{hist}\n{entry}" if hist else entry,
    }
    if extra:
        attrs.update(extra)
    ext = g.attrs.get("edh_extensions") or {}
    if job_id in ext:
        rec = {k: v for k, v in ext[job_id].items() if k not in ("host", "job_dir")}
        attrs["edh_extensions"] = {**ext, job_id: {**rec, "finished": True}}
    g.attrs.update(attrs)
    s.commit("job extension complete")


def unfinished_extension(repo: ic.Repository) -> str | None:
    """The job whose extension of this store stopped halfway: its periods are there, not all with data."""
    return _unfinished(zarr.open_group(repo.readonly_session("main").store, mode="r"))


def _unfinished(g: zarr.Group) -> str | None:
    for job, rec in (g.attrs.get("edh_extensions") or {}).items():
        # stores extended before "finished" was recorded: only a staged one tells
        if rec.get("finished") is False or ("finished" not in rec and rec.get("staged") and not rec.get("merged")):
            return job
    return None


def undo_extension(repo: ic.Repository, job_id: str) -> bool:
    """Put a store back as it was before an extension that never finished. False when there is nothing to undo.
    No other job can have written to it since (``check_extension`` refuses while an extension is unfinished)."""
    now = zarr.open_group(repo.readonly_session("main").store, mode="r").attrs.get("edh_extensions") or {}
    rec = now.get(job_id) or {}
    if rec.get("finished") is not False or not rec.get("base"):
        return False
    before = zarr.open_group(repo.readonly_session(snapshot_id=rec["base"]).store, mode="r")
    if set(before.attrs.get("edh_extensions") or {}) != set(now) - {job_id}:
        return False
    repo.reset_branch("main", rec["base"])
    return True


def undo_abandoned(repo: ic.Repository) -> str | None:
    """Take back an unfinished extension nobody can resume: its job folder was on this machine and is gone (deleted
    while the store's disk was away, or by hand). Returns that job."""
    g = zarr.open_group(repo.readonly_session("main").store, mode="r")
    job = _unfinished(g)
    rec = g.attrs["edh_extensions"][job] if job else {}
    if not rec.get("job_dir") or rec.get("host") != socket.gethostname():
        return None
    folder = Path(rec["job_dir"])
    if folder.exists() or not folder.parent.is_dir():  # the whole jobs folder away: a disk not connected
        return None
    return job if undo_extension(repo, job) else None


def inspect_icechunk_for_extend(target_path: Path | str) -> dict:
    p = Path(target_path).expanduser()
    if not p.exists():
        return {"ok": False, "error": f"path does not exist: {p}"}
    ic_path = p
    if p.suffix == ".zarr":
        comp = p.with_suffix(".icechunk")
        if comp.exists() and open_repo(comp):
            ic_path = comp
        else:
            return {
                "ok": False,
                "error": f"Only plain Zarr store found at {p}. Time extension is supported only for Icechunk "
                         f"repositories (or Zarr with companion .icechunk). Plain Zarr has no transaction "
                         f"manifests and would require remaking the dataset from scratch.",
            }
    repo = open_repo(ic_path)
    if repo is None:
        return {"ok": False, "error": f"{ic_path} is not an Icechunk repository"}
    try:
        s = repo.readonly_session("main")
        g = zarr.open_group(s.store, mode="r")
        job_meta = g.attrs.get("edh_job") or {}
        if not isinstance(job_meta, dict):
            job_meta = {}
        if "valid_time" not in g:
            return {"ok": False, "error": f"{ic_path} does not contain a 'valid_time' coordinate array"}
        vt = g["valid_time"]
        vt_units = vt.attrs.get("units", "")
        _, _, origin_str = vt_units.partition(" since ")
        origin = pd.Timestamp(origin_str) if origin_str else pd.Timestamp("1970-01-01")
        is_minutes = "minutes" in vt_units
        unit_delta = pd.Timedelta(minutes=1) if is_minutes else pd.Timedelta(hours=1)
        v0 = int(vt[0])
        v1 = int(vt[-1])
        t_start = origin + (v0 * unit_delta)
        t_end = origin + (v1 * unit_delta)
        time_len = int(vt.shape[0])
        step_delta = unit_delta
        if time_len > 1:
            step_delta = (int(vt[1]) - v0) * unit_delta

        vars_info = {}
        for name, a in g.arrays():
            dims = list(a.metadata.dimension_names or ())
            if "valid_time" in dims:
                vars_info[name] = {"shape": list(a.shape), "chunks": list(a.chunks), "dims": dims}

        return {
            "ok": True,
            "path": str(p),
            "icechunk_path": str(ic_path),
            "job": job_meta,
            "time_start": t_start.isoformat(),
            "time_end": t_end.isoformat(),
            "time_len": time_len,
            "time_units": vt_units,
            "step_seconds": int(step_delta.total_seconds()),
            **_next_periods(t_start, t_end, step_delta, job_meta.get("time")),
            "variables": list(vars_info.keys()),
            "vars_info": vars_info,
        }
    except Exception as e:
        return {"ok": False, "error": f"failed to read {ic_path}: {e}"}


def _next_periods(first: pd.Timestamp, last: pd.Timestamp, step: pd.Timedelta, time) -> dict:
    """Where an extension goes on: the start of the period after the last one, and the last hour before the first.
    Months and years have different lengths, so the spacing of the stored times is not enough."""
    freq = time.get("freq") if isinstance(time, dict) else None
    n = {"month": pd.DateOffset(months=1), "year": pd.DateOffset(years=1), "day": pd.Timedelta(days=1)}.get(freq)
    if n is None:
        n = pd.Timedelta(hours=int(time.get("hours") or 6)) if freq == "hours" else step
    before = first - (step if freq in (None, "none") else pd.Timedelta(hours=1))
    return {"next_start": (last + n).isoformat(), "prev_end": before.isoformat()}


def check_extension(repo: ic.Repository, plan: "Plan | list[Plan]", direction: str) -> str | None:
    """Why ``plan`` cannot be appended to ``repo`` (None when it can). Checked before anything is resized.
    A combined job passes the plans of all its parts: each must fit."""
    g = zarr.open_group(repo.readonly_session("main").store, mode="r")
    other = _unfinished(g)
    if other:
        return (f"the extension by job {other} is not finished, and its period is still partly empty: resume that job, "
                "or delete it to put the store back as it was before")
    if not isinstance(plan, list) or len(plan) == 1:
        return _check_extension(g, plan[0] if isinstance(plan, list) else plan, direction) or _left_behind(
            g, plan if isinstance(plan, list) else [plan])
    for p in plan:
        why = _check_extension(g, p, direction)
        if why:
            return f"{p.spec.dataset}: {why}"
    return _left_behind(g, plan)


def extension_gap(repo: ic.Repository, plan: Plan, direction: str) -> str | None:
    """What to say when periods are missing between the store and the new ones."""
    vt = zarr.open_group(repo.readonly_session("main").store, mode="r")["valid_time"]
    unit, _, origin = vt.attrs.get("units", "").partition(" since ")
    old = pd.Timestamp(origin) + pd.to_timedelta(vt[:], unit="min" if unit == "minutes" else "h")
    a, b = (old, plan.labels) if direction == "forward" else (plan.labels, old)
    axis = a if len(a) > 1 else b
    step = axis[1] - axis[0] if len(axis) > 1 else pd.Timedelta(hours=1)
    t = plan.spec.time
    follows = pd.Timestamp(_next_periods(a[0], a[-1], step, {"freq": t.freq, "hours": t.hours})["next_start"])
    if b[0] <= follows:
        return None
    return (f"the store will have a gap: nothing between {str(a[-1])[:16]} and {str(b[0])[:16]} (these times are left "
            "out, not filled with missing values)")


def _left_behind(g: zarr.Group, plans: "list[Plan]") -> str | None:
    """Every variable along time must grow together: one left out would no longer fit the time axis."""
    new = {n for p in plans for vp in p.vars for n in vp.out_names}
    old = [n for n, a in g.arrays() if n != "valid_time" and "valid_time" in (a.metadata.dimension_names or ())
           and n not in new]
    if old:
        return (f"the store also holds {', '.join(sorted(old))}, which this job does not download: every variable of "
                "a store must be extended together, with the same statistics")
    return None


def _same_periods(g: zarr.Group, plan: Plan) -> str | None:
    """Why the time step or statistics of ``plan`` do not continue the store's (hourly values after daily means, a
    maximum after a mean ... under one name)."""
    t = plan.spec.time
    job = g.attrs.get("edh_job")
    old = job.get("time") if isinstance(job, dict) else None
    if isinstance(old, dict):
        def says(freq, hours, tz):
            step = "as stored" if freq == "none" else f"every {hours} hours" if freq == "hours" else f"one per {freq}"
            return step + (f", UTC{tz:+d}" if tz else "")

        have = (old.get("freq", "none"), old.get("hours", 6), old.get("tz_offset") or 0)
        want = (t.freq, t.hours, t.tz_offset)
        if have[0] != want[0] or have[2] != want[2] or (want[0] == "hours" and have[1] != want[1]):
            return f"the store's time step is {says(*have)}, this job's {says(*want)}: they must be the same"
    for vp in plan.vars:
        for stat, name in zip(vp.stats, vp.out_names):
            source = g[name].attrs.get("source_dataset")
            if source and source != plan.spec.dataset:
                return f"{name} in the store comes from another dataset ({source}, not {plan.spec.dataset})"
            a, b = g[name].attrs.get("cell_methods"), _cell_methods(plan, vp, stat)
            if a != b:
                return (f"{name} holds other values in the store ({a or 'instants, as stored'}) than in this job "
                        f"({b or 'instants, as stored'}): use the same statistics")
    return None


def _check_extension(g: zarr.Group, plan: Plan, direction: str) -> str | None:
    if direction not in ("forward", "backward"):
        return f"unknown extension direction {direction!r}"
    if "valid_time" not in g:
        return "the target has no 'valid_time' coordinate"
    missing = [n for vp in plan.vars for n in vp.out_names if n not in g]
    if missing:
        return (f"the target store has no variable {', '.join(missing)}: extend with the variables it already "
                f"holds")
    if plan.out_periods == 0:
        return "the new period is empty"
    why = _same_periods(g, plan)
    if why:
        return why
    if plan.points is not None:
        n = len(plan.points)
        if "point" not in g or g["point"].shape[0] != n:
            return "the target store was not made with the same list of points"
    for name, want in (("latitude", plan.out_lat), ("longitude", plan.out_lon)):
        if name not in g:
            return f"the target store has no '{name}' coordinate"
        have = np.asarray(g[name][:], dtype="f8")
        want = np.asarray(want, dtype="f8")
        if name == "longitude" and have.shape == want.shape:  # -180 and 180 are one meridian
            want = have + (want - have + 180) % 360 - 180
        if have.shape != want.shape or not np.allclose(have, want, equal_nan=True):
            return (f"the area differs from the target store ({name}: {have.size} values in the store, "
                    f"{want.size} in this job): use the same area and grid as the store")
    if plan.has_levels:
        name = plan.ds.meta.level_dim
        if name not in g or not np.array_equal(np.asarray(g[name][:], dtype="f8"),
                                               np.asarray(plan.level_values, dtype="f8")):
            return "the pressure levels differ from the target store"
    vt = g["valid_time"]
    vals, _ = _time_encoding(plan, base_units=vt.attrs.get("units"))
    old = vt[:]
    if len(old):
        if direction == "forward" and vals[0] <= old[-1]:
            return "the new period starts before the end of the store (it would repeat times): pick later dates"
        if direction == "backward" and vals[-1] >= old[0]:
            return "the new period ends after the start of the store (it would repeat times): pick earlier dates"
    return None


def extension_done(repo: ic.Repository, job_id: str) -> dict | None:
    """The extension a job already applied to this repository (so a resumed job never extends it twice)."""
    g = zarr.open_group(repo.readonly_session("main").store, mode="r")
    return (g.attrs.get("edh_extensions") or {}).get(job_id)


def _copy_blocks(shape, chunks, budget_bytes, itemsize) -> list[int]:
    """A block shape for copying an array region within ``budget_bytes``: cut along chunk boundaries while a
    dimension spans more than one chunk, and inside chunks only when one chunk (or shard) is itself too big."""
    blk = list(shape)
    while math.prod(blk) * itemsize > budget_bytes:
        above = [i for i in range(len(blk)) if blk[i] > chunks[i]]
        if above:
            i = max(above, key=lambda k: blk[k] / chunks[k])
            blk[i] = max(chunks[i], (blk[i] // chunks[i] // 2) * chunks[i])
        else:
            i = max(range(len(blk)), key=lambda k: blk[k])
            if blk[i] <= 1:
                break
            blk[i] = (blk[i] + 1) // 2
    return blk


def _shift_later(arr, old_len: int, by: int, budget_bytes: float) -> None:
    """Move ``arr[:old_len]`` to ``arr[by:by + old_len]`` (the array is already long enough), from the end
    backwards so that nothing is overwritten before it is read, in blocks that fit ``budget_bytes``."""
    unit = arr.shards or arr.chunks
    blk = _copy_blocks((old_len, *arr.shape[1:]), unit, budget_bytes, arr.dtype.itemsize)
    rest = [[slice(a, min(a + b, n)) for a in range(0, n, b)] for b, n in zip(blk[1:], arr.shape[1:])]
    for end in range(old_len, 0, -blk[0]):
        start = max(0, end - blk[0])
        for tile in itertools.product(*rest):
            arr[(slice(start + by, end + by), *tile)] = arr[(slice(start, end), *tile)]


def extend_repo(repo: ic.Repository, plan: "Plan | list[Plan]", direction: str, job_id: str | None = None,
                memory_gb: float = 16.0, job_dir: Path | None = None) -> dict:
    """Make room for the new periods in every array of ``plan`` (all the parts' plans for a combined job), in
    one commit. A backward extension moves the old data later in time within ``memory_gb``."""
    plans = plan if isinstance(plan, list) else [plan]
    plan = plans[0]
    base = repo.lookup_branch("main")
    s = repo.writable_session("main")
    g = zarr.open_group(s.store, mode="r+")
    vt = g["valid_time"]
    old_len = vt.shape[0]
    new_len = plan.out_periods
    total_len = old_len + new_len

    vals, _ = _time_encoding(plan, base_units=vt.attrs.get("units"))
    # only arrays along time grow: static fields (land-sea mask, orography) keep their shape
    names = [n for p in plans for vp in p.vars for n in vp.out_names
             if n in g and (g[n].metadata.dimension_names or ("",))[0] == "valid_time"]

    vt.resize((total_len,))
    if direction == "forward":
        vt[old_len:total_len] = vals
        offset = old_len
        for name in names:
            if name in g:
                arr = g[name]
                arr.resize((total_len, *arr.shape[1:]))
    elif direction == "backward":
        old_vals = vt[:old_len]
        vt[:new_len] = vals
        vt[new_len:total_len] = old_vals
        offset = 0
        for name in names:
            if name in g:
                arr = g[name]
                arr.resize((total_len, *arr.shape[1:]))
                ct = (arr.shards or arr.chunks)[0]  # Icechunk stores a sharded array shard by shard
                if new_len % ct == 0:
                    chunks_to_shift = new_len // ct
                    shift = [chunks_to_shift] + [0] * (arr.ndim - 1)
                    s.shift_array(f"/{name}", shift)
                else:  # a rechunked store's chunk can be the whole period: never read it all at once
                    _shift_later(arr, old_len, new_len, memory_gb * 1e9 / 3)
    else:
        raise ValueError(f"unknown extension direction {direction!r}")

    # a store in another layout than the download's (rechunked, sharded): the units write the new period to a
    # staging group in the download layout, merged once at the end, instead of rewriting each chunk many times
    by_name = {n: (p, vp) for p in plans for vp in p.vars for n in vp.out_names if n in names}
    staged = any(_layout(g[n]) != (tuple(p.out_chunks(vp)), None) for n, (p, vp) in by_name.items())
    if staged:
        if STAGE in g:
            del g[STAGE]
        sub = g.create_group(STAGE)
        for n, (p, vp) in by_name.items():
            a = g[n]
            sub.create_array(n, shape=(new_len, *a.shape[1:]), dtype=a.dtype, chunks=p.out_chunks(vp),
                             fill_value=a.fill_value, compressors=a.compressors,
                             dimension_names=a.metadata.dimension_names)
    result = {"old_len": old_len, "new_len": new_len, "offset": offset, "direction": direction, "staged": staged,
              "finished": False, "base": base}
    if job_dir:  # until it is finished: see ``undo_abandoned``
        result |= {"host": socket.gethostname(), "job_dir": str(Path(job_dir).resolve())}
    g.attrs["edh_status"] = "incomplete"  # until ``update_extended_attrs``
    if job_id:  # same commit as the resize, so it is all-or-nothing
        g.attrs["edh_extensions"] = {**(g.attrs.get("edh_extensions") or {}), job_id: result}
    s.commit(f"initialize {direction} time extension ({new_len} periods)")
    return result


async def _copy_store(src, dst, concurrency: int = 32, progress=None) -> int:
    from zarr.core.buffer import default_buffer_prototype

    proto = default_buffer_prototype()
    keys = [k async for k in src.list()]
    it = iter(keys)
    done = 0

    async def worker():  # a fixed pool: millions of chunks must not become millions of pending tasks
        nonlocal done
        for k in it:
            buf = await src.get(k, prototype=proto)
            if buf is not None:
                await dst.set(k, buf)
            done += 1
            if progress and done % 500 == 0:
                progress(done, len(keys))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return len(keys)


class ExportVerificationError(Fatal):
    """The exported Zarr store differs from the committed Icechunk state."""


def _same_value(a, b) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b) or (a != a and b != b)  # NaN fill values
    except Exception:
        return False


def verify_export(src_store, out: str, memory_gb: float = 16.0, progress=None) -> int:
    """Check an exported Zarr store against the Icechunk state it came from: same hierarchy, metadata
    (shape, dtype, dimension names, fill value, attributes) and, for every array, identical values (NaN equals NaN).
    Compared block by block within the memory budget. Raises ``ExportVerificationError`` listing up to 10
    problems; returns the number of arrays checked."""
    import itertools

    src = zarr.open_group(src_store, mode="r")
    try:
        dst = zarr.open_group(out, mode="r", use_consolidated=False)  # the real metadata, not the summary
    except Exception as e:
        raise ExportVerificationError(f"exported store cannot be opened: {e}") from e
    problems: list[str] = []
    s_members = dict(src.members(max_depth=None))
    d_members = dict(dst.members(max_depth=None))
    for k in sorted(set(s_members) - set(d_members)):
        problems.append(f"missing in export: {k}")
    for k in sorted(set(d_members) - set(s_members)):
        problems.append(f"unexpected in export: {k}")
    if dict(src.attrs) != dict(dst.attrs):
        problems.append("root attributes differ")

    pairs = [(k, s_members[k], d_members[k]) for k in sorted(set(s_members) & set(d_members))]
    arrays = []
    for k, a, b in pairs:
        if isinstance(a, zarr.Group) != isinstance(b, zarr.Group):
            problems.append(f"{k}: group/array mismatch")
        elif isinstance(a, zarr.Group):
            if dict(a.attrs) != dict(b.attrs):
                problems.append(f"{k}: attributes differ")
        elif (a.shape, a.dtype) != (b.shape, b.dtype):
            problems.append(f"{k}: shape/dtype {a.shape} {a.dtype} != {b.shape} {b.dtype}")
        else:
            if a.metadata.dimension_names != b.metadata.dimension_names:
                problems.append(f"{k}: dimension names differ")
            if not _same_value(a.fill_value, b.fill_value):
                problems.append(f"{k}: fill value differs")
            if dict(a.attrs) != dict(b.attrs):
                problems.append(f"{k}: attributes differ")
            arrays.append((k, a, b))
    if not problems and dst.metadata.consolidated_metadata is not None:  # the summary readers use must agree
        try:
            dc = zarr.open_group(out, mode="r", use_consolidated=True)
            for k, _, b in pairs:
                if dict(dc[k].attrs) != dict(b.attrs) or dc[k].metadata.to_dict() != b.metadata.to_dict():
                    problems.append(f"{k}: consolidated metadata is stale")
        except Exception as e:
            problems.append(f"consolidated metadata unreadable: {e}")
    if problems:
        raise ExportVerificationError("export verification failed: " + "; ".join(problems[:10]))

    budget = max(memory_gb * 1e9 / 4, 64e6)  # two blocks in flight plus comparison temporaries
    blocks = []
    for k, a, b in arrays:
        if a.size == 0:
            continue
        unit = list(b.shards or b.chunks)
        blk = _block_shape(a.chunks, unit, a.shape, budget, a.dtype.itemsize)
        starts = list(itertools.product(*[range(0, n, x) for n, x in zip(a.shape, blk)]))
        blocks.append((k, a, b, blk, starts))
    total = sum(len(x[4]) for x in blocks)
    done = 0
    for k, a, b, blk, starts in blocks:
        floaty = a.dtype.kind in "fcmM"
        for st in starts:
            sl = tuple(slice(s, min(s + x, n)) for s, x, n in zip(st, blk, a.shape))
            x, y = a[sl], b[sl]
            if not np.array_equal(x, y, equal_nan=floaty):
                bad = (x != y) & ~((x != x) & (y != y)) if a.dtype.kind in "fcmM" else (x != y)
                problems.append(f"{k}: {int(np.count_nonzero(bad))} values differ in block {sl}")
                break
            done += 1
            if progress:
                progress(done, total)
    if problems:
        raise ExportVerificationError("export verification failed: " + "; ".join(problems[:10]))
    return len(arrays)


def export_zarr(repo: ic.Repository, out: Path, progress=None, consolidated: bool = True,
                plan: "Plan | list[Plan] | None" = None, memory_gb: float = 16.0, verify_progress=None,
                keep_layout: bool = False) -> int:
    """Write the committed state of ``main`` as a plain Zarr v3 directory.

    With the staging layout and no sharding, chunk bytes are copied as-is; otherwise the data variables are
    rechunked (and sharded) into the layout chosen in the job, one memory-bounded block at a time. With
    ``keep_layout`` the repository already has the job's layout (rechunked in place): its bytes are copied.

    The result is verified against the committed state (``verify_export``) before it replaces ``out``;
    on a mismatch the partial store is removed, ``out`` is left untouched and ``ExportVerificationError`` is raised."""
    from .chunking import export_needs_rechunk

    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    src = repo.readonly_session("main").store
    dst = zarr.storage.LocalStore(str(tmp))
    plans = plan if isinstance(plan, list) else [plan] if plan is not None else []
    if not keep_layout and any(export_needs_rechunk(p) for p in plans):
        n = _rechunk_export(src, str(tmp), plan, memory_gb, progress)
    else:
        n = asyncio.run(_copy_store(src, dst, progress=progress))
    if consolidated:
        zarr.consolidate_metadata(zarr.storage.LocalStore(str(tmp)))
    try:  # a bad export must never replace a good one, nor let the Icechunk repository be deleted
        verify_export(src, str(tmp), memory_gb=memory_gb, progress=verify_progress)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if foreign_zarr(out, zarr.open_group(src, mode="r").attrs.get("edh_job_id")):
        shutil.rmtree(tmp, ignore_errors=True)
        raise Fatal(f"{out} exists and is not this job's store: it is not replaced (the data is in the Icechunk "
                    "repository; move that folder away and resume or export again)")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return n
