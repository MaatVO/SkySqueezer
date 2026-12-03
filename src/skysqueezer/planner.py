"""Turn a job spec into an exact download plan.

The plan lists every source chunk the selection touches (each is fetched exactly once), groups output
time periods into *units* aligned with the source time chunks (one Icechunk commit per unit), and splits
space into processing *groups* that fit the memory budget.
"""

import copy
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import regrid
from .catalog import Dataset, Variable
from .job import STATS, AreaSpec, JobSpec

DEFAULT_COMPRESSION = 0.165  # compressed / raw size of ERA5 chunks on EDH (measured)


class PlanError(ValueError):
    pass


def select_area(lat, lon, a: AreaSpec, warnings: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows and columns of a latitude/longitude grid inside a global or box area, in output order, and every
    column's longitude in the area's convention."""
    lon180 = (lon + 180.0) % 360.0 - 180.0
    conv360 = a.lon_convention == "0..360"
    out_lon_all = lon % 360.0 if conv360 else lon180
    eps = 1e-6
    if a.mode == "global":
        lat_idx = np.arange(len(lat))
        lon_idx = np.argsort(out_lon_all, kind="stable")
    elif a.mode == "bbox":
        if a.south > a.north:
            raise PlanError("south must be <= north")
        lat_idx = np.where((lat >= a.south - eps) & (lat <= a.north + eps))[0]
        w = (a.west + 180.0) % 360.0 - 180.0 if a.west != 180 else 180.0
        e = (a.east + 180.0) % 360.0 - 180.0 if a.east != 180 else 180.0
        if a.east - a.west >= 360:
            mask = np.ones(len(lon180), bool)
        elif w <= e:
            mask = (lon180 >= w - eps) & (lon180 <= e + eps)
        else:  # crosses the antimeridian
            mask = (lon180 >= w - eps) | (lon180 <= e + eps)
        lon_idx = np.where(mask)[0]
        if w <= e or conv360:
            key = out_lon_all[lon_idx]
        else:
            key = (lon180[lon_idx] - w) % 360.0
        lon_idx = lon_idx[np.argsort(key, kind="stable")]
        if len(lon_idx) > 1 and np.any(np.diff(out_lon_all[lon_idx]) <= 0):
            warnings.append("the box crosses the longitude seam of the chosen convention: longitudes "
                            "are not monotonic (switch the longitude convention to avoid this)")
    else:
        raise PlanError(f"unknown area mode {a.mode}")
    return lat_idx, lon_idx, out_lon_all


def make_regridder(spec: JobSpec, lat, lon) -> "regrid.Regridder | None":
    """The regridding a job asks for, from a source grid with these 1-D coordinates (None: none asked for). Its new
    cells are the ones centred in the job's area."""
    r, a = spec.regrid, spec.area
    if r.save == "original":
        return None
    if r.save not in ("regridded", "both"):
        raise PlanError(f"unknown choice of grids to save: {r.save!r}")
    if r.save == "both" and spec.output.target_mode == "extend":
        raise PlanError("only one store can be extended at a time: save the original grid or the regridded one")
    if a.mode == "points":
        raise PlanError("points cannot be regridded: choose a box or the whole globe, or save the original grid")
    if r.step not in regrid.STEPS:
        raise PlanError(f"regridding to {r.step:g}° is not available; choose one of "
                        + ", ".join(f"{x:g}°" for x in regrid.STEPS))
    if not 0 <= r.min_valid <= 1:
        raise PlanError("the minimum valid data must be between 0 and 100%")
    if len(lat) < 2 or len(lon) < 2:
        raise PlanError("the source has too few rows or columns to be regridded")
    have = max(regrid.spacing(lat), regrid.spacing(lon))
    if r.step <= have * 1.001:
        raise PlanError(f"regridding only makes a grid coarser: the source is already at {have:g}°, "
                        f"choose more than that")
    new_lat, new_lon = regrid.target_axes(r.step)
    i, j, out_lon = select_area(new_lat, new_lon, a, [])
    rg = regrid.Regridder(lat, lon, new_lat[i], out_lon[j], r.step, r.min_valid)
    if not all(rg.shape):
        raise PlanError(f"the selected box holds no complete {r.step:g}° cell: make it larger")
    return rg


def store_plans(plan) -> list:
    """The plan as seen by each store the job writes (``JobSpec.stores``): same variables and time axis, the store's
    own grid and paths. Also for the outputs of Climate Data Store jobs."""
    specs = plan.spec.stores()
    if len(specs) == 1:
        return [plan]
    out = []
    for s in specs:
        p = copy.copy(plan)
        p.spec = s
        out.append(p)
    use_new_grid(out[1])
    return out


def use_new_grid(plan) -> None:
    """Make a plan describe the regridded store."""
    rg = plan.regrid
    plan.out_lat, plan.out_lon, plan.shape_space, plan.regridded = rg.lat, rg.lon, rg.shape, True


@dataclass
class VarPlan:
    var: Variable
    stats: list[str]
    out_names: list[str]
    level_idx: list[int]  # source indices along the level dim (empty for no level dim)
    tc: int  # source time chunk length (0 for static)
    cy: int
    cx: int
    tiles: list[tuple[int, int]]
    groups: list[list[tuple[int, int]]] = field(default_factory=list)

    def chunk_url(self, base: str, t: int | None, li: int | None, ty: int, tx: int) -> str:
        parts = [self.var.name, "c"]
        if t is not None:
            parts.append(str(t))
        if li is not None:
            parts.append(str(li))
        parts += [str(ty), str(tx)]
        return f"{base}/{'/'.join(parts)}"


@dataclass
class Unit:
    index: int
    k0: int  # output periods [k0, k1)
    k1: int
    s: int  # source time indices [s, e)
    e: int
    static: bool = False

    @property
    def span(self) -> int:
        return self.e - self.s


class Plan:
    # combined stores: the store's time axis (all datasets' periods) and where this plan's periods start in it.
    # None/0 for a plain job: the store's axis is the plan's own.
    axis_labels: pd.DatetimeIndex | None = None
    axis_offset: int = 0
    regridded = False  # whether the output grid is the regridder's (``regrid``), not the source's
    inside = None  # (rows, columns) read that belong to the original grid's store; None: all of them

    def __init__(self, spec: JobSpec, ds: Dataset):
        self.spec = spec
        self.ds = ds
        self.warnings: list[str] = []
        self._select_vars()
        self._select_space()
        self._select_time()
        self._tiles_and_groups()
        self._chunks()

    # ------------------------------------------------------------ variables / levels
    def _select_vars(self):
        spec, ds = self.spec, self.ds
        if not spec.variables:
            raise PlanError("select at least one variable")
        unknown = [v for v in spec.variables if v not in ds.variables]
        if unknown:
            raise PlanError(f"unknown variables: {', '.join(unknown)}")
        self.vars: list[VarPlan] = []
        freq = spec.time.freq
        for name in spec.variables:
            v = ds.variables[name]
            if v.kind == "unsupported":
                raise PlanError(f"variable {name} has an unsupported layout {v.dims}")
            if v.kind == "static" or freq == "none":
                stats = ["none"]
            else:
                stats = spec.time.stats.get(name) or [v.default_stat()]
                bad = [s for s in stats if s not in STATS]
                if bad:
                    raise PlanError(f"unknown statistic {bad} for {name}")
            base = spec.rename.get(name) or name  # combined jobs: a name another dataset already uses
            out_names = [base] if len(stats) == 1 else [f"{base}_{s}" for s in stats]
            level_idx = []
            if v.kind == "level":
                levels = ds.levels.tolist()
                wanted = spec.levels if spec.levels else levels
                missing = [l for l in wanted if l not in levels]
                if missing:
                    raise PlanError(f"levels {missing} not available; available: {levels}")
                level_idx = sorted(levels.index(l) for l in wanted)
            tc = v.chunks[0] if v.kind != "static" else 0
            cy, cx = v.chunks[-2], v.chunks[-1]
            if v.kind == "level" and v.chunks[1] != 1:
                raise PlanError(f"{name}: level chunk size {v.chunks[1]} != 1 is not supported")
            self.vars.append(VarPlan(v, stats, out_names, level_idx, tc, cy, cx, tiles=[]))
        self.has_levels = any(vp.var.kind == "level" for vp in self.vars)
        if self.has_levels:
            all_idx = sorted({i for vp in self.vars for i in vp.level_idx})
            self.level_values = [self.ds.levels[i].item() for i in all_idx]
            self.level_pos = {i: n for n, i in enumerate(all_idx)}  # source level idx -> output position
        self.time_vars = [vp for vp in self.vars if vp.var.kind != "static"]
        if len({vp.tc for vp in self.time_vars}) > 1:
            self.warnings.append("selected variables use different time chunking; some chunks span two units")

    # ------------------------------------------------------------ space
    def _select_space(self):
        a, ds = self.spec.area, self.ds
        lat = ds.lat
        self.regrid = make_regridder(self.spec, lat, ds.lon)
        if a.mode == "points":
            if not a.points:
                raise PlanError("add at least one point")
            self.points = a.points
            pi, pj = [], []
            for p in a.points:
                if not -90 <= p.lat <= 90:
                    raise PlanError(f"point {p.name}: latitude {p.lat} out of range")
                pi.append(int(np.argmin(np.abs(lat - p.lat))))
                d = np.abs(((ds.lon - p.lon) + 180.0) % 360.0 - 180.0)
                pj.append(int(np.argmin(d)))
            self.point_i, self.point_j = np.array(pi), np.array(pj)
            self.lat_idx = self.lon_idx = None
            self.out_lat = lat[self.point_i]
            lon = ds.lon[self.point_j]
            self.out_lon = lon % 360.0 if a.lon_convention == "0..360" else (lon + 180.0) % 360.0 - 180.0
            self.shape_space = (len(a.points),)
            return
        self.points = None
        lat_idx, lon_idx, out_lon_all = select_area(lat, ds.lon, a, self.warnings)
        if self.spec.regrid.save != "regridded" and (len(lat_idx) == 0 or len(lon_idx) == 0):
            raise PlanError("the selected box contains no grid points")
        self.lat_idx, self.lon_idx = lat_idx, lon_idx
        self.out_lat, self.out_lon = lat[lat_idx], out_lon_all[lon_idx]
        self.shape_space = (len(lat_idx), len(lon_idx))
        if self.regrid is None:
            return
        # the cells read: a new cell at the edge of a box also needs source cells outside it
        if self.spec.regrid.save == "regridded":
            self.lat_idx, self.lon_idx = self.regrid.rows, self.regrid.cols
            use_new_grid(self)
            return
        self.lat_idx = np.union1d(lat_idx, self.regrid.rows)
        self.lon_idx = np.r_[lon_idx, np.setdiff1d(self.regrid.cols, lon_idx)]
        if len(self.lat_idx) > len(lat_idx) or len(self.lon_idx) > len(lon_idx):
            self.inside = np.isin(self.lat_idx, lat_idx), np.isin(self.lon_idx, lon_idx)

    # ------------------------------------------------------------ time
    def _select_time(self):
        t, ds = self.spec.time, self.ds
        if not self.time_vars:
            self.labels = pd.DatetimeIndex([])
            self.p_start = self.p_end = np.array([], dtype=int)
            self.units = [Unit(0, 0, 0, 0, 0, static=True)]
            return
        times = ds.time
        if not (0 <= t.start_hour <= 23 and 0 <= t.end_hour <= 23):
            raise PlanError("the hours must be between 0 and 23")
        if not -23 <= t.tz_offset <= 23:
            raise PlanError("the UTC offset must be between -23 and 23 hours")
        start = pd.Timestamp(t.start) + pd.Timedelta(hours=t.start_hour)
        end = pd.Timestamp(t.end) + pd.Timedelta(hours=t.end_hour + 1)  # end exclusive
        if start >= end:
            raise PlanError("start must be before end")
        off = pd.Timedelta(hours=t.tz_offset)
        local = times + off
        if t.freq == "none":
            lab = local
        elif t.freq == "hours":
            if t.hours < 1:
                raise PlanError("hours must be >= 1")
            lab = local.floor(f"{t.hours}h")
        elif t.freq == "day":
            lab = local.floor("D")
        elif t.freq == "month":
            lab = local.to_period("M").to_timestamp()
        elif t.freq == "year":
            lab = local.to_period("Y").to_timestamp()
        else:
            raise PlanError(f"unknown time step {t.freq}")
        sel = np.where((lab >= start) & (lab < end))[0]
        if len(sel) == 0:
            t0, t1 = ds.time_range
            raise PlanError(f"no data in the selected period; dataset covers {t0} .. {t1}")
        i0, i1 = int(sel[0]), int(sel[-1]) + 1
        labv = lab[i0:i1]
        change = np.r_[True, labv[1:] != labv[:-1]]
        starts = np.where(change)[0]
        self.labels = pd.DatetimeIndex(labv[starts])
        self.p_start = starts + i0
        self.p_end = np.r_[starts[1:], i1 - i0] + i0
        # incomplete edge periods (dataset ends mid-period, or tz offset at the dataset start)
        if t.freq != "none" and len(starts) > 2:
            lens = self.p_end - self.p_start
            typical = np.median(lens)
            if lens[-1] < typical * 0.9 or lens[0] < typical * 0.9:
                self.warnings.append("the first/last period is incomplete (data available only for part of it)")
        step = ds.time_step() or pd.Timedelta(hours=1)
        if local[0] > start or local[-1] + step < end:
            t0, t1 = ds.time_range
            self.warnings.append(f"the period was clipped to the available data ({t0} .. {t1} UTC)")
        tc = self.time_vars[0].tc
        units, k, P = [], 0, len(self.labels)
        while k < P:
            boundary = (self.p_start[k] // tc + 1) * tc
            j = k + 1
            while j < P and self.p_start[j] < boundary:  # periods starting inside this source chunk
                j += 1
            units.append(Unit(len(units), k, j, int(self.p_start[k]), int(self.p_end[j - 1])))
            k = j
        self.units = units

    # ------------------------------------------------------------ tiles, groups, chunks
    def _tiles_and_groups(self):
        budget = self.spec.download.memory_gb * 1e9 / 3  # a few groups are in memory at once
        span = max((u.span for u in self.units), default=1) or 1
        for vp in self.vars:
            if self.points is not None:
                vp.tiles = sorted({(int(i // vp.cy), int(j // vp.cx)) for i, j in zip(self.point_i, self.point_j)})
                vp.groups = [vp.tiles]
                continue
            rows = sorted(set((self.lat_idx // vp.cy).tolist()))
            cols = sorted(set((self.lon_idx // vp.cx).tolist()))
            vp.tiles = [(r, c) for r in rows for c in cols]
            per_tile = (span if vp.var.kind != "static" else 1) * vp.cy * vp.cx * 4 * 2
            k = max(1, int(budget // per_tile))
            groups = []
            if k >= len(cols):  # whole rows (several rows per group if they fit)
                nrow = max(1, k // len(cols))
                for i in range(0, len(rows), nrow):
                    groups.append([(r, c) for r in rows[i:i + nrow] for c in cols])
            else:
                for r in rows:
                    for i in range(0, len(cols), k):
                        groups.append([(r, c) for c in cols[i:i + k]])
            vp.groups = groups

    def unit_chunks(self, u: Unit) -> list[tuple[str, int, int | None, int | None, int, int]]:
        """Chunks unit ``u`` needs: (var, var_index, time_chunk, level_idx, ty, tx)."""
        out = []
        for n, vp in enumerate(self.vars):
            if vp.var.kind == "static":
                if u.index == 0:
                    out += [(vp.var.name, n, None, None, ty, tx) for ty, tx in vp.tiles]
                continue
            if u.static:
                continue
            for t in range(u.s // vp.tc, (u.e - 1) // vp.tc + 1):
                for li in (vp.level_idx or [None]):
                    out += [(vp.var.name, n, t, li, ty, tx) for ty, tx in vp.tiles]
        return out

    def _chunks(self):
        self.chunk_last_unit: dict[tuple, int] = {}
        self.unit_needs: list[list[tuple]] = []
        for u in self.units:
            ch = self.unit_chunks(u)
            self.unit_needs.append(ch)
            self.chunk_last_unit.update(dict.fromkeys(ch, u.index))  # millions of chunks: no Python loop
        self.n_requests = len(self.chunk_last_unit)
        # chunks per variable (index), counted once: the size estimates need them for every layout shown
        per_var = Counter(c[1] for c in self.chunk_last_unit)
        self.chunks_per_var = {self.vars[n].var.name: k for n, k in per_var.items()}
        self.raw_bytes = sum(k * int(np.prod(self.vars[n].var.chunks)) * self.vars[n].var.decoder().dtype.itemsize
                             for n, k in per_var.items())

    # ------------------------------------------------------------ output layout
    @property
    def n_periods(self) -> int:
        return len(self.labels)

    @property
    def out_labels(self) -> pd.DatetimeIndex:
        """The time axis of the store: the plan's own, or the shared one of a combined store."""
        return self.labels if self.axis_labels is None else self.axis_labels

    @property
    def out_periods(self) -> int:
        return len(self.out_labels)

    def out_shape(self, vp: VarPlan) -> tuple:
        lev = (len(self.level_values),) if vp.var.kind == "level" else ()
        if vp.var.kind == "static":
            return self.shape_space
        return (self.out_periods, *lev, *self.shape_space)

    def out_dims(self, vp: VarPlan) -> tuple:
        space = ("point",) if self.points is not None else ("latitude", "longitude")
        if vp.var.kind == "static":
            return space
        lev = (self.ds.meta.level_dim,) if vp.var.kind == "level" else ()
        return ("valid_time", *lev, *space)

    def out_chunks(self, vp: VarPlan) -> tuple:
        """Chunks of the Icechunk repository (download-aligned: each chunk written once)."""
        from .chunking import staging_shape

        return staging_shape(self, vp)

    def export_chunks(self, vp: VarPlan) -> tuple:
        """Chunks of the exported Zarr (the user's layout)."""
        from .chunking import chunk_shape

        return chunk_shape(self, vp, self.spec.output.chunk_layout, self.spec.output)

    def export_shards(self, vp: VarPlan) -> tuple | None:
        from .chunking import shard_shape

        return shard_shape(self, vp, self.export_chunks(vp), self.spec.output)

    def out_bytes(self) -> int:
        n = 0
        for vp in self.vars:
            n += int(np.prod(self.out_shape(vp))) * (8 if self.spec.output.dtype == "float64" else 4) * len(vp.out_names)
        return n

    # ------------------------------------------------------------ summary
    def summary(self, bytes_per_chunk: float | None = None, throughput: float | None = None) -> dict:
        dl = self.n_requests * bytes_per_chunk if bytes_per_chunk else self.raw_bytes * DEFAULT_COMPRESSION
        d = {
            "requests": self.n_requests,
            "download_bytes_est": dl,
            "raw_bytes": self.raw_bytes,
            "output_bytes_uncompressed": self.out_bytes(),
            "periods": self.n_periods,
            "first": str(self.labels[0]) if self.n_periods else None,
            "last": str(self.labels[-1]) if self.n_periods else None,
            "units": len(self.units),
            "space": list(self.shape_space),
            "levels": self.level_values if self.has_levels else None,
            "outputs": [n for vp in self.vars for n in vp.out_names],
            "warnings": self.warnings,
            "eta_s": dl / throughput if throughput else None,
        }
        return d


def combined_summary(plans: list[Plan]) -> dict:
    """One plan summary for the parts of a combined job (the job card reads it as for one dataset)."""
    ss = [p.summary() for p in plans]
    first = ss[0]
    lab = plans[0].out_labels
    return {**first,
            "periods": len(lab),
            "first": str(lab[0]) if len(lab) else None,
            "last": str(lab[-1]) if len(lab) else None,
            "requests": sum(x["requests"] for x in ss),
            "download_bytes_est": sum(x["download_bytes_est"] for x in ss),
            "raw_bytes": sum(x["raw_bytes"] for x in ss),
            "output_bytes_uncompressed": sum(x["output_bytes_uncompressed"] for x in ss),
            "units": sum(x["units"] for x in ss),
            "levels": next((x["levels"] for x in ss if x["levels"]), None),
            "outputs": [n for x in ss for n in x["outputs"]],
            "warnings": [w for x in ss for w in x["warnings"]],
            "eta_s": None,
            "parts": [{"dataset": p.spec.dataset, **{k: x[k] for k in ("requests", "download_bytes_est", "units",
                                                                      "outputs", "first", "last", "periods")},
                       "available": [str(t) for t in p.ds.time_range] if p.ds.time_range else None}
                      for p, x in zip(plans, ss)]}


def align_parts(plans: list[Plan]) -> str | None:
    """One time axis for the parts of a combined store: every period of every part, in order. Each plan learns
    the axis and where its own periods start in it (a dataset that starts later, or ends earlier, leaves its
    steps outside its data empty). Returns why the parts cannot share an axis (None when they can): their
    periods must line up (same time step) and leave no gap."""
    timed = [p for p in plans if p.n_periods]
    if not timed:
        return None
    # numpy, not Python sets: 80 years of hours are 700,000 labels per dataset
    axis = pd.DatetimeIndex(np.unique(np.concatenate([p.labels.values for p in timed])))
    steps = [np.diff(p.labels.values).max() for p in timed if p.n_periods > 1]
    if steps and len(axis) > 1 and np.diff(axis.values).max() > max(steps):
        gap = int(np.argmax(np.diff(axis.values)))
        return (f"the periods leave a gap ({axis[gap]} to {axis[gap + 1]}): make the datasets' periods overlap "
                f"or touch")
    for p in plans:
        p.axis_labels = axis
        if not p.n_periods:
            continue
        k = int(np.searchsorted(axis.values, p.labels.values[0]))
        if k + p.n_periods > len(axis) or not np.array_equal(axis.values[k:k + p.n_periods], p.labels.values):
            return (f"{p.spec.dataset} has a different time step than the other datasets: choose a common time "
                    f"step (e.g. daily) in Time")
        p.axis_offset = k
    return None
