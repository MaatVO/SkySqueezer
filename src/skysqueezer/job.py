"""Job specification: everything the user chose, serialisable to ``job.json``.

The GUI only builds this; the engine only reads it. A job file can be created on one machine and run on
another (``sks-dl run job.json``). It never contains the API key itself, only the key's name.
"""

import shutil
import math
import types
import typing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .util import read_json

FREQS = {
    "none": "as stored",
    "hours": "every N hours",
    "day": "daily",
    "month": "monthly",
    "year": "yearly",
}
STATS = ("mean", "min", "max", "sum", "first")
SPOOL_MARK = ".sks-spool"  # in a job's spool folder: the job id, so only that folder is ever deleted as its spool


def _spool_owned(p: Path, job_id: str, job_dir: Path | None) -> bool:
    """Whether ``p`` may be deleted as the spool of ``job_id``."""
    from .paths import shared_jobs_dir

    if p.is_symlink() or not p.is_dir():
        return False
    if job_dir is not None and p == Path(job_dir) / "spool":  # the old place, inside the job folder
        return True
    mark = p / SPOOL_MARK
    if mark.is_file() and not mark.is_symlink():
        try:
            return mark.read_text().strip() == job_id
        except OSError:
            return False
    return shared_jobs_dir() is None  # a private jobs folder: an older spool, made before the mark existed
COMPRESSORS = {
    "blosc-zstd": "Blosc + Zstandard (default: good ratio, fast)",
    "blosc-lz4": "Blosc + LZ4 (fastest, larger files)",
    "blosc-lz4hc": "Blosc + LZ4HC",
    "blosc-zlib": "Blosc + zlib",
    "zstd": "Zstandard (no shuffle)",
    "gzip": "gzip (most compatible, slow)",
    "none": "No compression",
}


def _value(name: str, hint, v):
    """``v`` as the type a field declares (a hand-written job file may hold ``"47"`` for 47); ValueError when it
    cannot be: found here, it is a clear message rather than a crash hours into the job."""
    kinds = typing.get_args(hint) if isinstance(hint, types.UnionType) else (hint,)
    if v is None:
        if type(None) in kinds:
            return None
        raise ValueError(f"{name} has no value")
    kind = next(k for k in kinds if k is not type(None))
    kind = typing.get_origin(kind) or kind
    try:
        if kind in (int, float) and not isinstance(v, bool):
            x = float(v)
            if not math.isfinite(x) or (kind is int and x != int(x)):
                raise ValueError
            return int(x) if kind is int else v if isinstance(v, (int, float)) else x
        if kind is bool and v in (0, 1):
            return bool(v)
        if kind is str and isinstance(v, (str, int, float)) and not isinstance(v, bool):
            return str(v)
        if kind in (list, dict) and isinstance(v, (tuple, list) if kind is list else dict):
            return kind(v)
        if kind not in (int, float, bool, str, list, dict):
            return v
    except (TypeError, ValueError, OverflowError):
        pass
    what = {int: "a whole number", float: "a number", bool: "true or false", str: "text", list: "a list",
            dict: "an object"}[kind]
    raise ValueError(f"{name} must be {what}, not {v!r}")


def _make(cls, d: dict | None, **over):
    if d is not None and not isinstance(d, dict):
        raise ValueError(f"not a valid job file: {cls.__name__} must be an object, not {d!r}")
    hints = {f.name: f.type for f in fields(cls)}
    return cls(**{k: _value(k, hints[k], v) for k, v in (d or {}).items() if k in hints and k not in over}, **over)


@dataclass
class TimeSpec:
    start: str = "2020-01-01"  # first day (inclusive), YYYY-MM-DD
    end: str = "2020-01-31"  # last day (inclusive)
    freq: str = "none"  # one of FREQS
    hours: int = 6  # period length when freq == "hours"
    tz_offset: int = 0  # hours added to UTC before cutting days/months (e.g. 1 for CET days)
    stats: dict[str, list[str]] = field(default_factory=dict)  # variable -> statistics; missing = default
    start_hour: int = 0  # first hour (0-23, local time incl. tz_offset) on the first day
    end_hour: int = 23  # last hour (0-23, inclusive) on the last day


@dataclass
class Point:
    name: str
    lat: float
    lon: float


@dataclass
class AreaSpec:
    mode: str = "global"  # "global", "bbox" or "points"
    west: float = -180.0
    south: float = -90.0
    east: float = 180.0
    north: float = 90.0
    points: list[Point] = field(default_factory=list)
    lon_convention: str = "-180..180"  # or "0..360"


@dataclass
class OutputSpec:
    directory: str = "~/sks-data"
    name: str = "era5_subset"
    export_zarr: bool = True  # also write a plain Zarr v3 store when finished
    keep_icechunk: bool = True  # keep the Icechunk repository after exporting
    keepbits: int | None = None  # float32 mantissa bits kept (None = lossless; ERA5 on EDH itself keeps 13)
    chunk_layout: str = "auto"  # "auto", "timeseries", "maps" or "custom" (uses chunk_* below)
    chunk_time: int | None = None  # explicit sizes override the layout; None = from the layout
    chunk_lat: int | None = None
    chunk_lon: int | None = None
    chunk_points: int | None = None
    # Zarr encoding
    dtype: str = "float32"  # "float32" or "float64"
    compressor: str = "blosc-zstd"  # see COMPRESSORS
    clevel: int = 5  # compression level (blosc 1-9, zstd 1-22, gzip 1-9)
    shuffle: str = "shuffle"  # blosc only: "shuffle", "bitshuffle" or "noshuffle"
    sharding: bool = False  # group chunks into larger shard files (fewer files on disk)
    shard_auto: bool = True  # pick chunks-per-shard automatically (~512 MB shards)
    shard_time: int | None = None  # chunks per shard along time (when not automatic)
    shard_space: int | None = None  # chunks per shard along each spatial dimension
    consolidated: bool = True  # write consolidated metadata in the exported Zarr
    # after rechunking the kept Icechunk repository into the layout above: drop the download-layout copy and the
    # per-unit commit history it lives in (otherwise the repository holds the data twice)
    prune_history: bool = True
    extra_attrs: dict = field(default_factory=dict)  # added to the global attributes
    target_mode: str = "create"  # "create" or "extend"
    target_store: str | None = None  # path to existing .icechunk (or companion .zarr)
    extend_direction: str = "forward"  # "forward" (after) or "backward" (before)

    def check(self) -> None:
        """ValueError unless the name is a plain file name and there is a directory (nothing on disk is looked at)."""
        name = self.name
        if (not name.strip() or name != name.strip() or name in (".", "..") or "/" in name or "\\" in name
                or "\0" in name):
            raise ValueError("the output name must be a plain file name (no slashes, not empty)")
        if not self.directory.strip():
            raise ValueError("choose an output directory")


@dataclass
class RegridSpec:
    """A coarser copy of the data, averaged over the area of each new cell (see ``regrid``). Not part of
    ``OutputSpec``: it changes the shape of the stores, and with it the plan."""
    save: str = "original"  # "original" (no regridding), "regridded" or "both" (two stores)
    step: float = 1.5  # spacing of the new grid in degrees, one of ``regrid.STEPS``
    min_valid: float = 0.3  # share (0-1) of a new cell's area that must hold data; below it the cell is missing


@dataclass
class DownloadSpec:
    key: str | None = None  # API key name; None = default key
    connections: int = 8
    spool_dir: str | None = None  # temporary raw chunks; None = <output folder>/tmp/<job id>
    max_spool_gb: float = 20.0
    min_free_gb: float = 10.0
    quota_safety: float = 0.9  # stop at this fraction of the monthly quota
    wait_for_quota: bool = True  # when the limit is hit: wait for the monthly reset, then continue
    memory_gb: float = 16.0  # processing memory budget
    max_workers: int | None = None  # most CPU cores the whole job may use; None = all (see ``cpulimit``)
    # when the key runs out (its local limit, or Earth Data Hub refuses it): continue with another key of the account
    # that runs the job, with requests left; only when no key has any does wait_for_quota apply
    rotate_keys: bool = False
    rotate_pool: list[str] = field(default_factory=list)  # key names to switch to, in order; empty: every key


@dataclass
class CdsSpec:
    """Request options that only the Climate Data Store has (ignored for Earth Data Hub jobs)."""
    grid: list[float] | None = None  # output grid spacing [dlat, dlon] in degrees, regridded by CDS; None = native
    options: dict = field(default_factory=dict)  # other request fields of the dataset form (product_type, ...)
    max_inflight: int = 4  # requests waiting or running on CDS at once (lowered automatically when CDS limits it)
    pack: str = "auto"  # "auto": whole months packed up to the cost limit (fewest requests); "month": one month each
    max_request_gb: float = 10.0  # largest download one request may produce


@dataclass
class PartSpec:
    """One dataset of a combined job: what to take from it. Time, area and output are the job's own."""
    dataset: str = ""
    collection: str = "era5"
    dataset_url: str | None = None
    variables: list[str] = field(default_factory=list)
    levels: list[float] | None = None
    stats: dict[str, list[str]] = field(default_factory=dict)  # variable -> statistics (as ``TimeSpec.stats``)
    rename: dict[str, str] = field(default_factory=dict)  # variable -> output base name (see ``resolve_names``)
    # its own period inside the job's (None = the job's): steps of the store outside it stay empty
    start: str | None = None
    end: str | None = None
    start_hour: int | None = None
    end_hour: int | None = None


def _suffix(dataset: str) -> str:
    """A short, readable tag for a dataset id: ``era5-pressure-levels`` -> ``pressure_levels``."""
    tag = dataset.removeprefix("reanalysis-").removeprefix("era5-") or dataset
    return "".join(ch if ch.isalnum() else "_" for ch in tag).strip("_") or "part"


def resolve_names(parts: list["PartSpec"]) -> list["PartSpec"]:
    """Give every output variable a unique name: a variable already taken by an earlier part (``z`` is both the
    surface geopotential and the geopotential on pressure levels) gets the dataset's tag, ``z_pressure_levels``.
    Names the user set are kept; an impossible clash raises ``ValueError``."""
    taken: dict[str, str] = {}
    for p in parts:
        for v in p.variables:
            name = p.rename.get(v) or v
            if name in taken:
                if v in p.rename:
                    raise ValueError(f"output name {name!r} is used twice ({taken[name]} and {p.dataset})")
                base, name, n = f"{v}_{_suffix(p.dataset)}", f"{v}_{_suffix(p.dataset)}", 2
                while name in taken:
                    name, n = f"{base}{n}", n + 1
                p.rename[v] = name
            taken[name] = p.dataset
    return parts


@dataclass
class JobSpec:
    source: str = "edh"  # data source id (see ``sources``); jobs written before sources existed are Earth Data Hub
    dataset: str = "era5-single-levels-atmosphere"
    collection: str = "era5"
    dataset_url: str | None = None  # filled from the catalogue when empty
    variables: list[str] = field(default_factory=list)
    levels: list[float] | None = None  # for datasets with a vertical dimension; None = all
    time: TimeSpec = field(default_factory=TimeSpec)
    area: AreaSpec = field(default_factory=AreaSpec)
    output: OutputSpec = field(default_factory=OutputSpec)
    download: DownloadSpec = field(default_factory=DownloadSpec)
    cds: CdsSpec = field(default_factory=CdsSpec)
    regrid: RegridSpec = field(default_factory=RegridSpec)
    rename: dict[str, str] = field(default_factory=dict)  # variable -> output base name
    # several datasets into one store: each part is downloaded in turn into the same repository (same time axis
    # and grid), then exported once. Empty = the single dataset above. See ``part_spec``.
    parts: list[PartSpec] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "JobSpec":
        """Unknown fields are ignored and missing ones take their default: a job written by another version of
        the app (older or newer) still loads."""
        d = dict(d)
        t = _make(TimeSpec, d.pop("time", None))
        a = dict(d.pop("area", None) or {})
        a["points"] = [_make(Point, p) for p in a.get("points") or []]
        parts = [_make(PartSpec, p) for p in d.pop("parts", None) or [] if isinstance(p, dict)]
        return _make(cls, d, time=t, area=_make(AreaSpec, a), output=_make(OutputSpec, d.pop("output", None)),
                     download=_make(DownloadSpec, d.pop("download", None)), cds=_make(CdsSpec, d.pop("cds", None)),
                     regrid=_make(RegridSpec, d.pop("regrid", None)), parts=parts)

    @property
    def combined(self) -> bool:
        return bool(self.parts)

    def stores(self) -> list["JobSpec"]:
        """The job as seen by each store it writes, in order: itself, or for "both" grids one job for the original
        and one for the regridded copy (``<name>_1p5deg``), each with its own paths."""
        if self.regrid.save != "both":
            return [self]
        import copy

        out = []
        for save in ("original", "regridded"):
            s = copy.deepcopy(self)
            s.regrid.save = save
            out.append(s)
        # no dot in the name: the paths of a store are told apart by their suffix
        out[1].output.name += f"_{self.regrid.step:g}deg".replace(".", "p")
        return out

    def part_spec(self, i: int) -> "JobSpec":
        """The single-dataset job that part ``i`` is: the part's dataset and variables, the job's time, area,
        output and download settings."""
        import copy

        p = self.parts[i]
        s = copy.deepcopy(self)
        s.parts = []
        s.dataset, s.collection, s.dataset_url = p.dataset, p.collection, p.dataset_url
        s.variables, s.levels, s.rename = list(p.variables), p.levels, dict(p.rename)
        s.time.stats = dict(p.stats)
        for k in ("start", "end", "start_hour", "end_hour"):
            if getattr(p, k) is not None:
                setattr(s.time, k, getattr(p, k))
        return s

    @classmethod
    def load(cls, path: str | Path) -> "JobSpec":
        d = read_json(path)
        if d is None:
            if Path(path).exists():
                raise ValueError(f"{path} is not a valid JSON file")
            raise FileNotFoundError(f"{path} does not exist")
        return cls.parse(d)

    @classmethod
    def parse(cls, d) -> "JobSpec":
        """A job file's content: ``{"spec": …}`` (the app's "Download job.json"), a job folder's ``job.json``
        (``{"id", "spec", …}``) or the spec itself. ValueError when it is none of them."""
        if not isinstance(d, dict):
            raise ValueError("not a job file (expected a JSON object)")  # noqa: TRY004 - one error for any bad file
        sp = d.get("spec", d)
        if not isinstance(sp, dict) or not sp.get("dataset"):
            raise ValueError("not a job file (no dataset in it)")
        try:
            return cls.from_dict(sp)
        except (TypeError, KeyError, AttributeError) as e:
            raise ValueError(f"not a valid job file ({type(e).__name__}: {e})") from e

    @property
    def output_dir(self) -> Path:
        return Path(self.output.directory).expanduser()

    def spool_path(self, job_id: str, job_dir: Path | None = None) -> Path:
        """Temporary raw chunks of a job: ``<spool_dir>/<job id>``, by default ``<output folder>/tmp/<job id>``.

        A job started before that default existed has its chunks in ``<job folder>/spool``: it keeps using them
        (pass ``job_dir``), so resuming it downloads nothing twice."""
        d = self.download.spool_dir
        if d:
            return Path(d).expanduser() / job_id
        legacy = Path(job_dir) / "spool" if job_dir is not None else None
        if legacy is not None and legacy.is_dir() and not legacy.is_symlink():
            return legacy
        return self.output_dir / "tmp" / job_id

    def make_spool(self, job_id: str, job_dir: Path | None = None) -> Path:
        """Create the spool folder and mark it as this job's (see ``remove_spool``)."""
        p = self.spool_path(job_id, job_dir)
        p.mkdir(parents=True, exist_ok=True)
        mark = p / SPOOL_MARK
        if not mark.is_file() and not mark.is_symlink():
            mark.write_text(job_id)
        return p

    def remove_spool(self, job_id: str, job_dir: Path | None = None) -> None:
        """Delete the job's temporary chunks, and the default ``tmp/`` folder once no other job uses it.

        The spool's place comes from job.json, which in a shared jobs folder any group member can edit (and the job
        id is the job folder's name, also theirs to choose): there, only a folder this job marked as its spool
        (``make_spool``), or the old spool inside the job folder, is deleted."""
        for p in {self.spool_path(job_id, job_dir), self.spool_path(job_id)}:
            if _spool_owned(p, job_id, job_dir):
                shutil.rmtree(p, ignore_errors=True)
        if not self.download.spool_dir:
            try:
                (self.output_dir / "tmp").rmdir()  # only succeeds when empty
            except OSError:
                pass

    @property
    def icechunk_path(self) -> Path:
        if self.output.target_mode == "extend" and self.output.target_store:
            p = Path(self.output.target_store).expanduser()
            if p.suffix == ".zarr" and p.with_suffix(".icechunk").exists():
                return p.with_suffix(".icechunk")
            return p if p.suffix == ".icechunk" else p.with_suffix(".icechunk")
        return self.output_dir / f"{self.output.name}.icechunk"

    @property
    def zarr_path(self) -> Path:
        if self.output.target_mode == "extend" and self.output.target_store:
            p = Path(self.output.target_store).expanduser()
            return p if p.suffix == ".zarr" else p.with_suffix(".zarr")
        return self.output_dir / f"{self.output.name}.zarr"
