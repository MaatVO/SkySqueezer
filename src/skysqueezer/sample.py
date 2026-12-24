"""Sample estimate: download a few of the job's own chunks to measure what the plan can only guess.

From ~40 real chunks of the selection we measure
  * the compressed size of source chunks per variable    -> download size,
  * single-connection and parallel throughput           -> time and a suggested connection count,
  * the compression of *your* output encoding on the real values (cut to the area, aggregated, rounded,
    encoded with the chosen codec)                       -> Zarr size.

How a few chunks stand for thousands (checked against complete downloads of whole selections):
  * the chunks are spread over the selection's rows, columns, time and levels (a low-discrepancy sequence), not
    taken in a row: chunk sizes vary mostly in space (tropics, deserts, poles, coasts);
  * a chunk the server does not have (Earth Data Hub stores no chunk that is entirely empty) counts as 0 bytes;
  * sizes are scaled by the cells a chunk really holds (``x``), not by the number of chunks (a ratio estimator):
    chunks at the grid's edge are mostly padding (ERA5's 721 rows leave a last row of chunks with 1 real row of 60);
  * for land-only or sea-only fields (empty cells on the sea, or on land) ``x`` counts the land (or sea) cells, from
    a built-in land mask (``landmask``): the sample tells which, from where its empty cells are.
The spread between the sampled chunks gives the estimate's standard error (``download_err``, ``zarr_err``).

The sampled chunks are kept in the cache as downloaded, so the Zarr size is re-estimated offline whenever the
output settings or the area change; only a new variable selection needs a new sample.
"""

import asyncio
import hashlib
import math
import os
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np

from . import partial
from .aggregate import bitround, reduce_periods
from .http import EDHClient
from .paths import cache_dir
from .util import read_json, write_json_atomic

DEFAULT_REQUESTS = 40  # ~40 chunks: about ±5-10% (2 standard errors) on a whole selection; 20 doubles the variance
SAMPLE_CONNECTIONS = 18  # parallel requests of the speed test
SEQUENTIAL = 2  # first requests one at a time: single-connection speed and latency
MAX_KEPT = 64  # sampled chunks kept (compressed, as downloaded) per dataset for the Zarr size estimate
MAX_CONNECTIONS = 32
MAX_BYTES = 300e6  # ARCO-ERA5: a chunk can be 100 MB, so fewer are sampled when they are that big
MASKED_NAN = 0.02  # a variable whose sampled real cells are more than this empty is "masked" (land or sea only)
MASK_CONTRAST = 0.3  # the empty share must differ this much between sea and land cells to follow the land mask


def default_requests(plan) -> int:
    """How many chunks a sample of this job downloads."""
    n = min(DEFAULT_REQUESTS, plan.n_requests)
    if plan.ds.arco and plan.n_requests:
        n = min(n, max(4, int(MAX_BYTES * plan.n_requests / max(1.0, plan.raw_bytes * plan.compression))))
    return n


RAW_TTL = 2 * 86400  # sampled chunks a job may reuse instead of downloading them again (recent data can be revised)


def raw_name(chunk_url: str) -> str:  # or ``Plan.chunk_name``, for a part of a chunk
    """The file name ``raw_path`` gives a chunk; touches no disk (``raw_path`` creates the cache folder each call)."""
    return hashlib.sha256(chunk_url.encode()).hexdigest()


def raw_path(chunk_url: str):
    """Where the sample keeps the bytes of a chunk it downloaded (``.miss`` suffix: absent on the server)."""
    return cache_dir() / "samples" / "raw" / raw_name(chunk_url)


def _keep_raw(chunk_url: str, data: bytes | None) -> None:
    p = raw_path(chunk_url)
    p.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old in p.parent.iterdir():  # expire what no job picked up
        try:
            if now - old.stat().st_mtime > RAW_TTL:
                old.unlink()
        except OSError:
            pass
    if data is None:
        p.with_suffix(".miss").touch()
    else:
        tmp = p.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(p)


def _key(ds_url: str) -> str:
    return hashlib.sha256(ds_url.encode()).hexdigest()[:16]


def _dir(ds_url: str):
    d = cache_dir() / "samples" / _key(ds_url)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ cells a chunk holds

_LAND: dict = {}  # dataset url -> land mask on its grid (None: not a regular lat/lon grid)
_AUX: dict = {}  # (url, ny, nx, cy, cx) -> (real cells per tile, land cells per tile or None)


def _land_grid(ds) -> np.ndarray | None:
    if ds.url not in _LAND:
        try:
            from . import landmask

            lat, lon = np.asarray(ds.lat, dtype=float), np.asarray(ds.lon, dtype=float)
            ok = lat.ndim == 1 and lon.ndim == 1 and np.all(np.abs(lat) <= 90)
            _LAND[ds.url] = landmask.on_grid(lat, lon) if ok else None
        except (ImportError, ValueError, OSError):  # no mask: every estimate falls back to counting cells
            _LAND[ds.url] = None
    return _LAND[ds.url]


def _tile_aux(ds, vp) -> tuple[np.ndarray, np.ndarray | None]:
    """Real cells and land cells of each spatial tile (chunk) of a variable: (n_tile_rows, n_tile_cols) arrays."""
    ny, nx = vp.var.shape[-2], vp.var.shape[-1]
    cy, cx = vp.cy, vp.cx
    k = (ds.url, ny, nx, cy, cx)
    if k not in _AUX:
        nty, ntx = -(-ny // cy), -(-nx // cx)
        rows = np.minimum(ny, (np.arange(nty) + 1) * cy) - np.arange(nty) * cy
        cols = np.minimum(nx, (np.arange(ntx) + 1) * cx) - np.arange(ntx) * cx
        cells = np.outer(rows, cols).astype(float)
        land = None
        g = _land_grid(ds)
        if g is not None and g.shape == (ny, nx):
            pad = np.zeros((nty * cy, ntx * cx), dtype=bool)
            pad[:ny, :nx] = g
            land = pad.reshape(nty, cy, ntx, cx).sum(axis=(1, 3)).astype(float)
        _AUX[k] = (cells, land)
    return _AUX[k]


def _space(cells, land, kind: str):
    if kind == "land" and land is not None:
        return land
    if kind == "sea" and land is not None:
        return cells - land
    return cells


def _t_cells(vp, t) -> int:
    """Time steps chunk ``t`` really holds (the last chunk of a dataset is partly padding)."""
    if t is None or vp.var.kind == "static":
        return 1
    nt = vp.var.shape[0]
    return max(0, min(nt, (t + 1) * vp.tc) - t * vp.tc)


def _time_chunks(plan, vp) -> range:
    """The source time chunks a variable's selection touches (every unit is contiguous in time)."""
    units = [u for u in plan.units if not u.static]
    if vp.var.kind == "static" or not units:
        return range(0)
    return range(units[0].s // vp.tc, (units[-1].e - 1) // vp.tc + 1)


def _x_chunk(plan, vp, t, ty, tx, kind) -> float:
    cells, land = _tile_aux(plan.ds, vp)
    return float(_space(cells, land, kind)[ty, tx]) * _t_cells(vp, t)


def _x_total(plan, vp, kind) -> float:
    """``x`` summed over every chunk of the variable the job downloads."""
    cells, land = _tile_aux(plan.ds, vp)
    sp = _space(cells, land, kind)
    if not vp.tiles:
        return 0.0
    ty, tx = np.array(vp.tiles).T
    s = float(sp[ty, tx].sum())
    if vp.var.kind == "static":
        return s
    nlev = len(vp.level_idx) or 1
    return s * nlev * sum(_t_cells(vp, t) for t in _time_chunks(plan, vp))


def _kind(recs: list[dict], has_mask: bool) -> str:
    """What a variable's chunk sizes follow: "cells", or "land"/"sea" for fields that are empty elsewhere."""
    if not has_mask or not recs:
        return "cells"
    nl = ns = cl = cs = 0.0
    for r in recs:
        if r.get("land_cells") is None:
            continue
        cl += r["land_cells"]
        cs += r["sea_cells"]
        nl += (r["nan_land"] or 0.0) * r["land_cells"]
        ns += (r["nan_sea"] or 0.0) * r["sea_cells"]
    if cl + cs <= 0 or (nl + ns) / (cl + cs) <= MASKED_NAN:
        return "cells"
    fl, fs = (nl / cl if cl else 0.0), (ns / cs if cs else 0.0)
    if fs - fl > MASK_CONTRAST:
        return "land"
    if fl - fs > MASK_CONTRAST:
        return "sea"
    return "cells"


def _ratio_fit(y: np.ndarray, x: np.ndarray, X: float, N: int) -> tuple[float, float]:
    """Ratio estimate of a total and its standard error: ``sum(y)/sum(x) * X`` from ``n`` of ``N`` units."""
    n = len(y)
    if n == 0 or x.sum() <= 0:
        return 0.0, 0.0
    R = y.sum() / x.sum()
    total = R * X
    if n < 2:
        return total, total  # one chunk tells nothing of the spread: as uncertain as the estimate itself
    fpc = max(0.0, 1.0 - n / max(n, N))
    res = y - R * x
    se = math.sqrt(fpc * float((res ** 2).sum()) / (n - 1) / n) / (x.sum() / n) * X
    return total, se


# ------------------------------------------------------------------ which chunks

def pick(plan, n: int) -> list[tuple]:
    """``n`` chunks the job itself needs, spread over variables and, within each, over the selection's rows,
    columns, time chunks and levels (an R3 low-discrepancy sequence: no two picks crowd the same region)."""
    by_var = defaultdict(list)
    for c in plan.chunk_last_unit:
        by_var[c[1]].append(c)
    lists = [v for _, v in sorted(by_var.items())]
    if not lists or n < 1:
        return []
    # a static field needs one chunk (it costs a request once); the time-dependent ones share the rest
    timed = [lst for lst in lists if lst[0][2] is not None]
    static = [lst for lst in lists if lst[0][2] is None]
    shares = {id(lst): 1 for lst in static}
    left = max(0, n - len(static))
    for i, lst in enumerate(timed):
        shares[id(lst)] = left // len(timed) + (i < left % len(timed)) if timed else 0
    if not timed:  # only static fields: the budget goes to them
        for i, lst in enumerate(static):
            shares[id(lst)] = n // len(static) + (i < n % len(static))
    for lst in lists:
        shares[id(lst)] = min(shares[id(lst)], len(lst))
    spare = n - sum(shares.values())  # a variable with fewer chunks than its share leaves some to the others
    while spare > 0:
        room = [lst for lst in timed + static if shares[id(lst)] < len(lst)]
        if not room:
            break
        for lst in room[:spare]:
            shares[id(lst)] += 1
        spare = n - sum(shares.values())
    g = 1.22074408460575947536  # plastic number
    a = np.array([1 / g, 1 / g ** 2, 1 / g ** 3])
    out = []
    for v, lst in enumerate(timed + static):
        k = min(shares[id(lst)], len(lst))
        if k <= 0:
            continue
        rows = sorted({c[4] for c in lst})
        cols = sorted({c[5] for c in lst})
        times = sorted({c[2] for c in lst if c[2] is not None}) or [None]
        levels = sorted({c[3] for c in lst if c[3] is not None}) or [None]
        tiles = sorted({(c[4], c[5]) for c in lst})
        grid = len(rows) * len(cols) == len(tiles)  # a box; points leave a sparse set of tiles
        have = {c[2:]: c for c in lst}
        chosen: dict = {}
        i = 0
        while len(chosen) < k and i < 64 * k + 256:
            i += 1
            u = (0.5 + 0.38196601 * v + i * a) % 1.0  # each variable its own places: errors do not add up
            if grid:
                tile = (rows[int(u[0] * len(rows))], cols[int(u[1] * len(cols))])
            else:
                tile = tiles[int(u[0] * len(tiles))]
            key = (times[int(u[2] * len(times))], levels[len(chosen) % len(levels)], *tile)
            if key in have and key not in chosen:
                chosen[key] = have[key]
        for c in lst:  # a small selection: take what is left in order
            if len(chosen) >= k:
                break
            chosen.setdefault(c[2:], c)
        out += list(chosen.values())
    # interleave the variables, so the first (sequential) requests are not all of one variable
    by = defaultdict(list)
    for c in out:
        by[c[1]].append(c)
    order = []
    while any(by.values()):
        for v in sorted(by):
            if by[v]:
                order.append(by[v].pop(0))
    return order[:n]


# ------------------------------------------------------------------ the sample

def _record(plan, vp, c, data: bytes | None) -> dict:
    """What a sampled chunk tells: its size, and where its real cells are empty (land/sea)."""
    t, li, ty, tx = c[2], c[3], c[4], c[5]
    rec = {"var": vp.var.name, "t": t, "l": li, "ty": ty, "tx": tx, "bytes": len(data or b""),
           "missing": data is None, "nan_land": None, "nan_sea": None, "land_cells": None, "sea_cells": None}
    if plan.ds.arco:  # every chunk is the whole globe: its size follows the bytes read, not where it lies
        rec["raw"] = plan.chunk_raw[c[1], li]
        return rec
    g = _land_grid(plan.ds)
    ny, nx = vp.var.shape[-2], vp.var.shape[-1]
    r0, c0 = ty * vp.cy, tx * vp.cx
    r1, c1 = min(ny, r0 + vp.cy), min(nx, c0 + vp.cx)
    if g is None or g.shape != (ny, nx) or r1 <= r0 or c1 <= c0:
        return rec
    land = g[r0:r1, c0:c1]
    rec["land_cells"], rec["sea_cells"] = int(land.sum()), int(land.size - land.sum())
    if data is None:
        empty = np.ones(land.shape)
    else:
        try:
            arr = vp.var.decoder().decode(data)
        except (ValueError, RuntimeError):  # not decodable here: its size still counts
            return rec
        if vp.var.kind == "level":
            arr = arr[:, 0]
        if vp.var.kind != "static":
            arr = arr[:max(1, _t_cells(vp, t))]
        arr = arr[..., :r1 - r0, :c1 - c0]
        empty = np.isnan(arr).mean(axis=0) if arr.ndim == 3 else np.isnan(arr).astype(float)
    rec["nan_land"] = float(empty[land].mean()) if land.any() else None
    rec["nan_sea"] = float(empty[~land].mean()) if (~land).any() else None
    return rec


def _bin_name(rec: dict) -> str:
    t, li = ("n" if v is None else str(v) for v in (rec["t"], rec["l"]))
    return f"{rec['var']}.{t}.{li}.{rec['ty']}.{rec['tx']}.bin"


async def run(plan, secret: str, counter, n: int = DEFAULT_REQUESTS, progress=None) -> dict:
    chunks = pick(plan, n)
    if not chunks:
        raise ValueError("nothing to sample")
    seq, par = chunks[:SEQUENTIAL], chunks[SEQUENTIAL:]
    conc = max(1, min(len(par), SAMPLE_CONNECTIONS))
    got: dict[tuple, tuple[bytes | None, float]] = {}

    async with EDHClient(secret, counter=counter, connections=max(1, conc), retries=2) as client:
        async def one(c):
            t = time.perf_counter()
            data = await plan.fetch(client, c)
            try:
                _keep_raw(plan.chunk_name(c), data)  # the job will use it instead of paying the request again
            except OSError:
                pass
            got[c] = (data, time.perf_counter() - t)
            if progress:
                progress(len(got), len(chunks))
            return len(data or b"")

        t0 = time.perf_counter()
        b1 = 0
        for c in seq:
            b1 += await one(c)
        t_seq = time.perf_counter() - t0
        t1 = time.perf_counter()
        bn = sum(await asyncio.gather(*(one(c) for c in par))) if par else 0
        t_par = time.perf_counter() - t1

    single_bps = b1 / t_seq if t_seq > 0 and b1 else None
    par_bps = bn / t_par if t_par > 0 and bn else None
    latency = sum(got[c][1] for c in seq) / max(1, len(seq))

    # suggestion: the line saturates where parallel throughput stops growing with connections
    saturated = bool(single_bps and par_bps and par_bps < 0.7 * conc * single_bps)
    if single_bps and par_bps:
        if saturated:
            suggested = int(min(conc, max(2, math.ceil(1.25 * par_bps / single_bps))))
        else:
            suggested = int(min(MAX_CONNECTIONS, max(conc, 2 * conc)))
    else:
        suggested = 8

    # every sampled chunk, in the order picked (spread over the selection), a missing one as 0 bytes
    d = _dir(plan.ds.url)
    for old in list(d.glob("*.bin")) + list(d.glob("*.npy")):  # this sample replaces the dataset's previous one
        old.unlink(missing_ok=True)
    records = []
    for c in chunks:
        if c not in got:
            continue
        data = got[c][0]
        vp = plan.vars[c[1]]
        rec = _record(plan, vp, c, data)
        records.append(rec)
        if data is not None and len(records) <= MAX_KEPT:
            (d / _bin_name(rec)).write_bytes(data)
    sizes = defaultdict(list)
    for r in records:
        sizes[r["var"]].append(r["bytes"])

    result = {
        "dataset": plan.ds.url, "time": time.time(), "requests": len(got),
        "variables": sorted(sizes),
        "bytes_per_chunk": {k: sum(v) / len(v) for k, v in sizes.items()},
        "missing": sum(r["missing"] for r in records),
        "chunks": records,
        "single_bps": single_bps, "parallel_bps": par_bps, "parallel_connections": conc,
        "latency_s": latency, "saturated": saturated, "suggested": suggested,
    }
    saved = read_json(cache_dir() / "samples" / "index.json", {}) or {}
    saved[plan.ds.url] = result
    write_json_atomic(cache_dir() / "samples" / "index.json", saved)
    with _FITS_LOCK:
        _FITS.clear()
    return result


def last_result(ds_url: str) -> dict | None:
    return (read_json(cache_dir() / "samples" / "index.json", {}) or {}).get(ds_url)


def _recs(plan, result: dict | None) -> dict[str, list[dict]]:
    """The sampled chunks of ``result`` per variable, when it is a sample of this plan's dataset."""
    if not result or result.get("dataset") != plan.ds.url:
        return {}
    out = defaultdict(list)
    for r in result.get("chunks") or []:
        out[r["var"]].append(r)
    return out


# ------------------------------------------------------------------ Zarr size

def _cut_index(plan, vp, ty: int, tx: int):
    """The cells of source tile (ty, tx) that end up in the output: (rows, cols) within the tile, and whether they
    pair up (points) or form a box."""
    if plan.points is not None:
        sel = [(i - ty * vp.cy, j - tx * vp.cx) for i, j in zip(plan.point_i, plan.point_j)
               if i // vp.cy == ty and j // vp.cx == tx] or [(vp.cy // 2, vp.cx // 2)]
        ii, jj = np.array(sel).T
        return ii, jj, True
    rows = plan.lat_idx[(plan.lat_idx // vp.cy) == ty] - ty * vp.cy
    cols = plan.lon_idx[(plan.lon_idx // vp.cx) == tx] - tx * vp.cx
    ny, nx = vp.var.shape[-2] - ty * vp.cy, vp.var.shape[-1] - tx * vp.cx
    rows, cols = rows[(rows >= 0) & (rows < min(vp.cy, ny))], cols[(cols >= 0) & (cols < min(vp.cx, nx))]
    if not len(rows) or not len(cols):  # sampled for another area: the tile's real cells stand in
        rows, cols = np.arange(min(vp.cy, ny)), np.arange(min(vp.cx, nx))
    return np.arange(rows.min(), rows.max() + 1), np.arange(cols.min(), cols.max() + 1), False


def _cut(plan, vp, c, arr: np.ndarray) -> np.ndarray:
    """The part of a source chunk that ends up in the output: (time, cells...) float32, level squeezed."""
    if vp.var.kind == "level":
        arr = arr[:, 0]
    if vp.var.kind != "static":
        arr = arr[:max(1, _t_cells(vp, c[2]))]
    ii, jj, paired = _cut_index(plan, vp, c[4], c[5])
    if paired:
        return np.ascontiguousarray(arr[..., ii, jj], dtype=np.float32)
    return np.ascontiguousarray(arr[..., ii[0]:ii[-1] + 1, jj[0]:jj[-1] + 1], dtype=np.float32)


def _cut_part(plan, vp, li: int | None, data: bytes) -> np.ndarray:
    """``_cut`` for a chunk of ARCO-ERA5 (one hour, maybe a part of it). ValueError when the sample was taken for
    another area or level and lacks these cells."""
    item = vp.var.decoder().dtype.itemsize
    level = None if li is None else next((i for i in vp.level_idx if i // vp.lc == li), None)
    if li is not None and level is None:
        raise ValueError("sampled for other levels")
    ii, jj, paired = _cut_index(plan, vp, 0, 0)
    rows = np.unique(ii)
    raw = partial.take(data, [vp.byte_range(level, int(r), int(r) + 1, item) for r in rows])
    arr = np.frombuffer(raw, dtype=vp.var.decoder().dtype).reshape(1, len(rows), vp.cx)
    if paired:
        return np.ascontiguousarray(arr[:, np.searchsorted(rows, ii), jj], dtype=np.float32)
    return np.ascontiguousarray(arr[..., jj[0]:jj[-1] + 1], dtype=np.float32)


def _cut_frac(plan, vp, ty: int, tx: int, kind: str) -> float:
    """Share of a tile's output cells that hold data for ``kind`` (1 for "cells")."""
    g = _land_grid(plan.ds)
    if kind == "cells" or g is None:
        return 1.0
    ii, jj, paired = _cut_index(plan, vp, ty, tx)
    ii, jj = ii + ty * vp.cy, jj + tx * vp.cx
    land = g[ii, jj] if paired else g[np.ix_(ii, jj)]
    f = float(land.mean())
    return f if kind == "land" else 1.0 - f


def _sel_frac(plan, kind: str) -> float:
    """Share of the selection's output cells that hold data for ``kind``."""
    g = _land_grid(plan.ds)
    if kind == "cells" or g is None:
        return 1.0
    if plan.points is not None:
        f = float(g[plan.point_i, plan.point_j].mean())
    else:
        f = float(g[np.ix_(plan.lat_idx, plan.lon_idx)].mean())
    return f if kind == "land" else 1.0 - f


def _codec(o):
    if o.compressor == "none":
        return None
    if o.compressor.startswith("blosc-"):
        sh = {"shuffle": numcodecs.Blosc.SHUFFLE, "bitshuffle": numcodecs.Blosc.BITSHUFFLE,
              "noshuffle": numcodecs.Blosc.NOSHUFFLE}[o.shuffle]
        return numcodecs.Blosc(cname=o.compressor.split("-", 1)[1], clevel=int(max(0, min(9, o.clevel))), shuffle=sh)
    if o.compressor == "zstd":
        return numcodecs.Zstd(level=int(max(1, min(22, o.clevel))))
    if o.compressor in ("gzip", "zlib"):
        return numcodecs.GZip(level=int(max(1, min(9, o.clevel))))
    return None


_FITS: "OrderedDict[tuple, dict]" = OrderedDict()  # memo per variable: the form asks again on every change
_FITS_LOCK = threading.Lock()  # plans run in threads (the form, and other layouts planned ahead)


ENCODE_CAP = 1 << 21  # values encoded per sampled chunk; a bigger chunk is measured on time slabs
FIT_THREADS = max(1, min(8, (os.cpu_count() or 2) - 1))  # chunks decoded and encoded at once
ENCODE_SLABS = 4  # contiguous time slabs, spread over the chunk (the codec sees consecutive steps)


def _slabs(a: np.ndarray) -> np.ndarray:
    """At most ``ENCODE_CAP`` values of ``a`` (time first) in ``ENCODE_SLABS`` contiguous time slabs. Compressed
    size scales with the steps kept: within 2% of encoding the whole chunk on ERA5, at a third of the time."""
    if a.ndim < 2 or a.size <= ENCODE_CAP:
        return a
    n = max(ENCODE_SLABS, ENCODE_CAP // max(1, a[0].size))
    if a.shape[0] <= n:
        return a
    m = n // ENCODE_SLABS
    starts = np.linspace(0, a.shape[0] - m, ENCODE_SLABS).astype(int)
    return np.concatenate([a[s:s + m] for s in starts])


def _encoded(codec, a: np.ndarray) -> float:
    if codec is None:
        return float(a.nbytes)
    b = _slabs(a)
    return len(codec.encode(np.ascontiguousarray(b))) * (a.shape[0] / b.shape[0] if b is not a else 1.0)


def _fit_key(plan, vp, result) -> tuple:
    """What one variable's fit depends on: a form change elsewhere (another variable, the layout) keeps it."""
    o, t, a = plan.spec.output, plan.spec.time, plan.spec.area
    L = int(max(1, np.median(plan.p_end - plan.p_start))) if t.freq != "none" and plan.n_periods else 1
    area = (a.mode, a.west, a.south, a.east, a.north, a.lon_convention, tuple((p.lat, p.lon) for p in a.points))
    span = (str(plan.labels[0]), str(plan.labels[-1])) if plan.n_periods else None
    return (plan.ds.url, (result or {}).get("time"), vp.var.name, tuple(vp.stats), tuple(vp.out_names),
            plan.chunks_per_var.get(vp.var.name), span, t.freq, L, o.keepbits, o.dtype, o.compressor, o.clevel,
            o.shuffle, area)


def output_fit(plan, result: dict | None = None) -> dict[str, tuple[float, float]]:
    """Per output variable: (compressed / uncompressed ratio, relative standard error), measured on the sampled
    chunks. Empty when no sample covers a selected variable."""
    result = result if result is not None else last_result(plan.ds.url)
    recs = _recs(plan, result)
    if not recs:
        return {}
    out = {}
    for vp in plan.vars:
        rs = recs.get(vp.var.name)
        if not rs or (plan.ds.arco and plan.spec.time.freq != "none"):  # one hour says nothing of a statistic
            continue
        key = _fit_key(plan, vp, result)
        with _FITS_LOCK:
            fit = _FITS.get(key)
            if fit is not None:
                _FITS.move_to_end(key)
        if fit is None:
            fit = _var_fit(plan, vp, rs, L=key[8])
            with _FITS_LOCK:
                _FITS[key] = fit
                while len(_FITS) > 256:
                    _FITS.popitem(last=False)
        out.update(fit)
    return out


def _var_fit(plan, vp, rs: list[dict], L: int) -> dict[str, tuple[float, float]]:
    d = cache_dir() / "samples" / _key(plan.ds.url)
    o, t = plan.spec.output, plan.spec.time
    codec = _codec(o)
    dtype = np.float64 if o.dtype == "float64" else np.float32
    kind = _kind(rs, _land_grid(plan.ds) is not None)
    dec = vp.var.decoder()

    def one(r) -> list[tuple]:  # (stat index, encoded bytes, raw bytes x data share, raw bytes)
        f = d / _bin_name(r)
        a0 = None
        if plan.ds.arco:
            if r["missing"] or not f.exists():
                return []
            try:
                a0 = _cut_part(plan, vp, r["l"], f.read_bytes())
            except (OSError, ValueError, RuntimeError):
                return []
        elif r["missing"]:
            arr = dec.empty()
        elif f.exists():
            try:
                arr = dec.decode(f.read_bytes())
            except (OSError, ValueError, RuntimeError):  # a damaged cache file: the other chunks stand in
                return []
        else:
            return []
        c = (r["var"], 0, r["t"], r["l"], r["ty"], r["tx"])
        a0 = _cut(plan, vp, c, arr) if a0 is None else a0
        share = _cut_frac(plan, vp, r["ty"], r["tx"], kind)
        got = []
        for k, stat in enumerate(vp.stats):
            a = a0
            if vp.var.kind != "static" and t.freq != "none":
                a = reduce_periods(a, np.arange(0, a.shape[0], L), stat)
            a = np.ascontiguousarray(a, dtype=np.float32)
            if o.keepbits is not None:
                a = bitround(a, o.keepbits)
            a = np.ascontiguousarray(a, dtype=dtype)
            if r["missing"] or not np.isfinite(a).any():
                enc = 0.0  # an all-empty output chunk is not written
            else:
                enc = _encoded(codec, a)
            got.append((k, enc, a.nbytes * share, a.nbytes))
        return got

    # decoding and encoding release the GIL: the chunks in parallel (blosc itself runs one thread off the main one)
    with ThreadPoolExecutor(max_workers=FIT_THREADS) as ex:
        rows = [x for got in ex.map(one, rs) for x in got]
    out = {}
    if not rows:
        return out
    frac = _sel_frac(plan, kind)
    n_chunks = plan.chunks_per_var.get(vp.var.name, len(rs))
    for k, name in enumerate(vp.out_names):
        sel = [x for x in rows if x[0] == k]
        y = np.array([x[1] for x in sel], dtype=float)
        x = np.array([x[2] for x in sel], dtype=float)
        fr = frac
        if x.sum() <= 0:  # the sampled chunks hold none of the cells the mask expects: count all cells
            x = np.array([s[3] for s in sel], dtype=float)
            fr = 1.0
        ratio, se = _ratio_fit(y, x, fr, n_chunks)
        if codec is None:
            ratio, se = 1.0, 0.0
        out[name] = (min(1.0, ratio), se / ratio if ratio > 0 else 0.0)
    return out


def output_ratio(plan) -> dict[str, float] | None:
    """Measured compressed/uncompressed ratio per output variable, from the cached samples. None if no
    sample covers any selected variable."""
    fit = output_fit(plan)
    return {k: v[0] for k, v in fit.items()} or None


def throughput(result: dict | None, connections: int) -> float | None:
    """Expected bytes/s at ``connections``: linear in connections up to where the sample saw the line saturate."""
    if not result or not result.get("single_bps"):
        return None
    lin = connections * result["single_bps"]
    par, pc = result.get("parallel_bps"), result.get("parallel_connections", 1)
    if not par:
        return lin
    cap = par if result.get("saturated") else max(par, 2 * par * min(1.0, connections / max(1, pc)))
    return min(lin, cap) if connections >= 1 else lin


# ------------------------------------------------------------------ the estimate

def download_fit(plan, result: dict | None) -> dict[str, tuple[float, float | None, bool]]:
    """Per variable: (download bytes, standard error or None, measured)."""
    from .planner import DEFAULT_COMPRESSION

    recs = _recs(plan, result)
    legacy = (result or {}).get("bytes_per_chunk", {}) if result and result.get("dataset") == plan.ds.url else {}
    has_mask = _land_grid(plan.ds) is not None
    per_var = getattr(plan, "chunks_per_var", {}) or {}
    out = {}
    for vp in plan.vars:
        name = vp.var.name
        n_chunks = per_var.get(name, 0)
        rs = recs.get(name)
        if plan.ds.arco:
            X, rs = plan.raw_per_var.get(name, 0.0), [r for r in rs or [] if r.get("raw")]
            if rs:
                total, se = _ratio_fit(np.array([r["bytes"] for r in rs], dtype=float),
                                       np.array([r["raw"] for r in rs], dtype=float), X, n_chunks)
                out[name] = (total, se, True)
            else:
                out[name] = (X * plan.compression, None, False)
        elif rs:
            kind = _kind(rs, has_mask)
            y = np.array([r["bytes"] for r in rs], dtype=float)
            x = np.array([_x_chunk(plan, vp, r["t"], r["ty"], r["tx"], kind) for r in rs], dtype=float)
            X = _x_total(plan, vp, kind)
            if x.sum() <= 0 and kind != "cells":  # the sample saw none of the mask's cells: count all cells
                x = np.array([_x_chunk(plan, vp, r["t"], r["ty"], r["tx"], "cells") for r in rs], dtype=float)
                X = _x_total(plan, vp, "cells")
            total, se = _ratio_fit(y, x, X, n_chunks)
            out[name] = (total, se, True)
        elif name in legacy:  # a sample from an older version: mean bytes per chunk
            out[name] = (n_chunks * legacy[name], None, True)
        else:  # no sample: a typical compression of Earth Data Hub chunks, on the cells they really hold
            full = float(np.prod(vp.var.chunks))
            real = min(1.0, _x_total(plan, vp, "cells") / (n_chunks * full)) if n_chunks else 1.0
            out[name] = (n_chunks * full * vp.var.decoder().dtype.itemsize * DEFAULT_COMPRESSION * real, None, False)
    return out


def estimate(plan, result: dict | None, connections: int, heuristic_ratio: float) -> dict:
    """Download size, Zarr size and time, measured where the sample covers the selection. ``download_err`` and
    ``zarr_err`` are relative standard errors (None when not measured)."""
    dl_fit = download_fit(plan, result)
    dl = sum(v[0] for v in dl_fit.values())
    dl_measured = bool(dl_fit) and all(v[2] for v in dl_fit.values())
    dl_var = sum((v[1] or 0.0) ** 2 for v in dl_fit.values() if v[2])
    # a regridded store holds averages of the sampled values: what those compress to says nothing about it
    fit = output_fit(plan, result) if result and not getattr(plan, "regridded", False) else {}
    item = 8 if plan.spec.output.dtype == "float64" else 4
    raw = zarr = 0.0
    zarr_var = 0.0
    size_measured = True
    per_out = {}
    for vp in plan.vars:
        nb = math.prod(plan.out_shape(vp)) * item
        for name in vp.out_names:
            r, rel = fit.get(name, (None, None))
            if r is None:
                size_measured, r, rel = False, heuristic_ratio, None
            per_out[name] = r
            raw += nb
            zarr += nb * r
            zarr_var += (nb * r * (rel or 0.0)) ** 2
    has_sample = bool(result and result.get("dataset") == plan.ds.url and
                      (result.get("chunks") or result.get("bytes_per_chunk")))
    thr = throughput(result, connections) if has_sample else None
    return {"download": dl, "download_measured": dl_measured,
            "download_err": math.sqrt(dl_var) / dl if dl_measured and dl > 0 and _recs(plan, result) else None,
            "raw": raw, "zarr": zarr, "zarr_measured": size_measured and bool(fit),
            "zarr_err": math.sqrt(zarr_var) / zarr if size_measured and fit and zarr > 0 else None,
            "ratios": per_out, "eta_s": dl / thr if thr else None, "throughput": thr}
