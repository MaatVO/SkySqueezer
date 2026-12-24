"""ARCO-ERA5 jobs against a fake Google Cloud bucket: Zarr v2, one chunk per hour, several levels in a chunk."""

import asyncio
import io
import json
import threading

import numcodecs
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from aiohttp import web

from skysqueezer import catalog, chunking, keys, partial, planner, quota, sample, service
from skysqueezer.job import AreaSpec, DownloadSpec, JobSpec, OutputSpec, Point, RegridSpec, TimeSpec
from skysqueezer.planner import Plan, PlanError
from skysqueezer.runner import create_job, run_foreground
from skysqueezer.sources import arco

NLAT, NLON, LEVELS = 73, 144, [200, 500, 700, 850, 925, 1000]
LAT, LON = 90 - np.arange(NLAT) * 2.5, np.arange(NLON) * 2.5
START, FINAL, LAST = "2015-01-01", "2015-02-03", "2015-02-06"  # first day, last final day, last preliminary day
T = pd.date_range(START, pd.Timestamp(LAST) + pd.Timedelta(hours=23), freq="h")
I0 = int((T[0] - pd.Timestamp("1900-01-01")) / pd.Timedelta(hours=1))
AXIS, TC = 1323648, 67706  # the real store's time axis: 1900 to 2050
BLOSC = numcodecs.Blosc(cname="zstd", clevel=1, shuffle=1, blocksize=4096)  # LZ4 (the real codec) has no small blocks
SURFACE, PRESSURE = "arco-era5-single-and-pressure-levels", "arco-era5-model-levels"


def make_store(root, level_dim, levels, level_chunk, surface, volume, hours, volume_hours):
    rng = np.random.default_rng(1)
    md = {".zgroup": {"zarr_format": 2},
          ".zattrs": {"valid_time_start": START, "valid_time_stop": FINAL, "valid_time_stop_era5t": LAST}}

    def array(name, shape, chunks, dtype, dims, attrs=None, comp=BLOSC, fill=None):
        md[f"{name}/.zarray"] = {"zarr_format": 2, "shape": shape, "chunks": chunks, "dtype": dtype, "order": "C",
                                 "compressor": comp.get_config(), "fill_value": fill, "filters": None}
        md[f"{name}/.zattrs"] = {"_ARRAY_DIMENSIONS": dims, **(attrs or {})}
        (root / name).mkdir(parents=True)

    def put(name, key, a):
        (root / name / key).write_bytes(BLOSC.encode(np.ascontiguousarray(a)))

    array("time", [AXIS], [TC], "<i8", ["time"], {"units": "hours since 1900-01-01 00:00:00"})
    for i in range(-(-AXIS // TC)):
        part = np.arange(i * TC, (i + 1) * TC)
        put("time", str(i), np.where(part < AXIS, part, 0))
    for name, v in (("latitude", LAT), ("longitude", LON), (level_dim, np.array(levels))):
        array(name, [len(v)], [len(v)], "<f4" if name != "level" else "<i8", [name])
        put(name, "0", v.astype("<f4" if name != "level" else "<i8"))
    data = {}
    for name in surface:
        array(name, [AXIS, NLAT, NLON], [1, NLAT, NLON], "<f4", ["time", "latitude", "longitude"],
              {"units": "K", "long_name": name, "short_name": name[:3]}, fill="NaN")
        data[name] = rng.random((hours, NLAT, NLON), dtype="f4")
        for h in range(hours):
            put(name, f"{I0 + h}.0.0", data[name][h])
    n = len(levels)
    for name in volume:
        array(name, [AXIS, n, NLAT, NLON], [1, level_chunk, NLAT, NLON], "<f4",
              ["time", level_dim, "latitude", "longitude"], {"units": "K", "long_name": name}, fill="NaN")
        a = data[name] = rng.random((volume_hours, n, NLAT, NLON), dtype="f4")
        for h in range(volume_hours):
            for c in range(-(-n // level_chunk)):
                x = np.full((level_chunk, NLAT, NLON), np.nan, "f4")
                x[:len(a[h, c * level_chunk:(c + 1) * level_chunk])] = a[h, c * level_chunk:(c + 1) * level_chunk]
                put(name, f"{I0 + h}.{c}.0.0", x)
    (root / ".zmetadata").write_text(json.dumps({"zarr_consolidated_format": 1, "metadata": md}))
    return data


class Bucket:
    def __init__(self, root):
        self.root, self.log = root, []  # log: (path, range, bytes sent, Authorization)
        self.reset()

    def reset(self):
        self.log.clear()
        self.ranges, self.replace, self.deny = True, 0, False

    def start(self):
        ready = threading.Event()

        async def handler(request):
            p, r = self.root / request.match_info["tail"], request.headers.get("Range")
            if self.deny:
                return web.Response(status=403)
            if not p.is_file():
                return web.Response(status=404)
            body, status, head = p.read_bytes(), 200, {"x-goog-generation": "1"}
            if r and self.ranges:
                a, b = (int(x) for x in r.removeprefix("bytes=").split("-"))
                total = len(body)
                body, status = body[a:b + 1], 206
                head["Content-Range"] = f"bytes {a}-{a + len(body) - 1}/{total}"
                if a and self.replace:  # the object was rewritten since its first part was read
                    self.replace -= 1
                    head["x-goog-generation"] = "2"
            self.log.append((request.path, r, len(body), request.headers.get("Authorization")))
            return web.Response(status=status, body=body, headers=head)

        def run():
            loop = asyncio.new_event_loop()
            app = web.Application()
            app.router.add_get("/{tail:.*}", handler)
            runner = web.AppRunner(app)
            loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, "127.0.0.1", 0)
            loop.run_until_complete(site.start())
            self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
            ready.set()
            loop.run_forever()

        threading.Thread(target=run, daemon=True).start()
        ready.wait(10)
        return self

    def chunks(self, var):
        return [x for x in self.log if f"/{var}/" in x[0]]


@pytest.fixture(scope="module")
def bucket_server(tmp_path_factory):
    root = tmp_path_factory.mktemp("gcs")
    data = make_store(root / "main", "level", LEVELS, len(LEVELS), ["2m_temperature", "total_precipitation"],
                      ["temperature"], len(T), 240)
    model = make_store(root / "model", "hybrid", list(range(1, 11)), 4, [], ["temperature"], 0, 30)
    b = Bucket(root).start()
    b.data, b.model = data, model["temperature"]
    return b


@pytest.fixture
def bucket(bucket_server, home, monkeypatch):
    """The fake bucket behind the two datasets, with the thresholds for partial reads scaled to its small chunks."""
    bucket_server.reset()
    ds = [dict(d, url=f"{bucket_server.url}/{n}") for d, n in zip(arco.DATASETS, ("main", "model"))]
    monkeypatch.setattr(arco, "DATASETS", ds)
    for mod, name, v in ((planner, "BLOCK", 4096), (planner, "PART_SAVES", 8192), (planner, "ROW_GAP", 4),
                         (partial, "HEAD", 256), (partial, "JOIN", 2048)):
        monkeypatch.setattr(mod, name, v)
    return bucket_server


def spec(home, **kw):
    base = dict(source="arco", dataset=SURFACE, collection="arco-era5", variables=["2m_temperature"],
                time=TimeSpec("2015-01-05", "2015-01-06"), area=AreaSpec("global", lon_convention="0..360"),
                output=OutputSpec(directory=str(home / "out"), name="o"),
                download=DownloadSpec(connections=4, min_free_gb=0.1))
    return JobSpec(**{**base, **kw})


def plan(s):
    info = catalog.dataset_info(s)
    return Plan(s, catalog.load_dataset(info["url"], "", counter=keys.counter(keys.get_key(None, "arco")), info=info))


def run(s):
    assert run_foreground(create_job(s)) == "completed"
    return xr.open_zarr(s.zarr_path)


def at(start, end):
    return np.where((T >= start) & (T < pd.Timestamp(end) + pd.Timedelta(days=1)))[0]


# ------------------------------------------------------------------ catalogue
def test_catalogue_and_metadata(bucket):
    assert [d["id"] for d in service.datasets("arco-era5", source="arco")] == [SURFACE, PRESSURE]
    assert service.collections("arco")[0]["id"] == "arco-era5"
    d = service.dataset_load(service.datasets("arco-era5", "arco")[0], None)
    v = {x["name"]: x for x in d["variables"]}
    assert v["temperature"]["kind"] == "level" and v["temperature"]["param_id"] == 130
    assert v["2m_temperature"]["param_id"] == 167 and v["2m_temperature"]["short_name"] == "2m_"
    assert v["total_precipitation"]["default_stat"] == "sum" and v["2m_temperature"]["default_stat"] == "mean"
    assert d["summary"]["time"] == [f"{START} 00:00:00", f"{LAST} 23:00:00"]  # not 1900 to 2050
    assert d["summary"]["levels"] == LEVELS
    n = len(bucket.log)
    service.dataset_load(service.datasets("arco-era5", "arco")[0], None)
    assert len(bucket.log) == n  # cached


def test_accumulated_and_param_tables_are_consistent():
    assert arco.ACCUMULATED <= set(arco.PARAM_IDS)
    assert not any(n.startswith(("mean_", "vertical_integral", "instantaneous")) for n in arco.ACCUMULATED)
    assert all(0 < v < 300_000 for v in arco.PARAM_IDS.values())
    assert arco.PARAM_IDS["vertical_velocity"] == 135 and arco.PARAM_IDS["total_precipitation"] == 228


def test_unknown_dataset_names_the_known_ones(bucket):
    with pytest.raises(KeyError, match=PRESSURE):
        arco.find("nope")


# ------------------------------------------------------------------ keys
def test_no_key_is_used_or_sent(bucket, home):
    """The Earth Data Hub key on this machine is never sent to Google, nor its quota counted."""
    run(spec(home, download=DownloadSpec(key="test", connections=4, min_free_gb=0.1)))
    assert bucket.log and not any(auth for *_, auth in bucket.log)
    assert quota.used(keys.get_key("test").fingerprint) == 0
    k = keys.get_key("whatever", "arco")
    assert (k.name, k.secret, k.quota) == ("", "", None)
    assert keys.default_name("arco") is None and "arco" not in service.keys_list()["defaults"]
    with pytest.raises(ValueError, match="needs no key"):
        keys.add_key("a", "b", provider="arco")


def test_refused_access_does_not_blame_a_key(bucket, home):
    bucket.deny = True
    s = spec(home)
    job = create_job(s)
    assert run_foreground(job) == "failed"
    err = json.loads((job / "state.json").read_text())["error"]
    assert "403" in err and "key" not in err.lower()


# ------------------------------------------------------------------ values
def test_hourly_global_surface_is_bit_identical(bucket, home):
    ds = run(spec(home))
    np.testing.assert_array_equal(ds["2m_temperature"].values, bucket.data["2m_temperature"][at("2015-01-05", "2015-01-06")])
    assert ds.attrs["provider"].startswith("ARCO-ERA5") and "Copernicus" in ds.attrs["license"]
    assert str(ds.valid_time.values[0])[:13] == "2015-01-05T00"
    got = [p for p, *_ in bucket.chunks("2m_temperature")]
    assert len(got) == len(set(got)) == 48


def test_one_level_of_a_box_downloads_only_a_part(bucket, home):
    s = spec(home, variables=["temperature"], levels=[850],
             area=AreaSpec("bbox", west=10, east=100, south=20, north=50, lon_convention="0..360"))
    p = plan(s)
    assert all(p.chunk_part(c) for c in p.unit_needs[0])
    bucket.log.clear()
    ds = run(s)
    i, r, c = at("2015-01-05", "2015-01-06"), np.where((LAT >= 20) & (LAT <= 50))[0], np.where((LON >= 10) & (LON <= 100))[0]
    want = bucket.data["temperature"][i][:, [LEVELS.index(850)]][:, :, r][..., c]
    np.testing.assert_array_equal(ds.temperature.values, want)
    assert ds.level.attrs["units"] == "hPa" and ds.level.values.tolist() == [850]
    sent = sum(n for *_, n, _ in bucket.chunks("temperature"))
    whole = sum(f.stat().st_size for f in (bucket.root / "main/temperature").iterdir() if int(f.name.split(".")[0]) - I0 in i)
    assert sent < whole / 4 and all(rng for _, rng, *_ in bucket.chunks("temperature"))


def test_points_and_levels_over_the_date_line(bucket, home):
    pts = [Point("a", 88, 1), Point("b", -90, 359), Point("c", 0, -120)]
    ds = run(spec(home, variables=["temperature", "2m_temperature"], levels=[1000, 200], area=AreaSpec("points", points=pts)))
    i = at("2015-01-05", "2015-01-06")
    ii, jj = [1, 72, 36], [0, 0, 96]
    lv = [LEVELS.index(int(x)) for x in ds.level.values]
    want = bucket.data["temperature"][i][:, lv][:, :, ii, jj]
    np.testing.assert_array_equal(ds.temperature.transpose("valid_time", "level", ...).values, want)
    np.testing.assert_array_equal(ds["2m_temperature"].values, bucket.data["2m_temperature"][i][:, ii, jj])


def test_daily_statistics_with_a_time_zone(bucket, home):
    ds = run(spec(home, variables=["total_precipitation", "2m_temperature"],
                  time=TimeSpec("2015-01-05", "2015-01-09", "day", tz_offset=2, stats={"2m_temperature": ["min", "max"]})))
    day = (T + pd.Timedelta(hours=2)).floor("D")
    for k, d in enumerate(pd.date_range("2015-01-05", "2015-01-09")):
        i = np.where(day == d)[0]
        np.testing.assert_allclose(ds.total_precipitation.values[k], bucket.data["total_precipitation"][i].sum(0), rtol=1e-6)
        np.testing.assert_array_equal(ds["2m_temperature_max"].values[k], bucket.data["2m_temperature"][i].max(0))
        np.testing.assert_array_equal(ds["2m_temperature_min"].values[k], bucket.data["2m_temperature"][i].min(0))


@pytest.mark.parametrize("save", ["original", "regridded"])
def test_a_month_in_bands_of_rows_equals_one_pass(bucket, home, save):
    """A global month does not fit in little memory: it is averaged a few rows at a time, with the same result."""
    out = {}
    for name, gb in (("small", 0.08), ("large", 16.0)):
        s = spec(home, time=TimeSpec("2015-01-01", "2015-01-31", "month"), regrid=RegridSpec(save=save, step=5.0),
                 output=OutputSpec(directory=str(home / "out"), name=name),
                 download=DownloadSpec(connections=8, min_free_gb=0.1, memory_gb=gb))
        out[name], n = run(s), len(plan(s).vars[0].groups)
        assert (n > 1) == (name == "small")
    # regridding adds up the bands of a new cell in another order: the last bit can differ
    np.testing.assert_allclose(out["small"]["2m_temperature"].values, out["large"]["2m_temperature"].values,
                               rtol=0 if save == "original" else 3e-7)
    if save == "original":
        want = bucket.data["2m_temperature"][at("2015-01-01", "2015-01-31")].astype("f8").mean(0)
        np.testing.assert_allclose(out["small"]["2m_temperature"].values[0], want, rtol=1e-6)


def test_model_levels_span_level_chunks(bucket, home):
    s = spec(home, dataset=PRESSURE, variables=["temperature"], levels=[10, 1, 4, 5], time=TimeSpec("2015-01-01", "2015-01-01"))
    ds = run(s)
    assert ds.hybrid.values.tolist() == [1, 4, 5, 10] and "hybrid" in ds.hybrid.attrs["long_name"]
    np.testing.assert_array_equal(ds.temperature.values, bucket.model[:24][:, [0, 3, 4, 9]])
    assert {p.split(".")[1] for p, *_ in bucket.chunks("temperature")} == {"0", "1", "2"}


def test_extend_forward(bucket, home):
    s = spec(home, output=OutputSpec(directory=str(home / "out"), name="e"))
    run(s)
    s2 = spec(home, time=TimeSpec("2015-01-07", "2015-01-07"),
              output=OutputSpec(directory=str(home / "out"), name="e", target_mode="extend", target_store=str(s.icechunk_path)))
    assert run_foreground(create_job(s2)) == "completed"
    np.testing.assert_array_equal(xr.open_zarr(s2.zarr_path)["2m_temperature"].values,
                                  bucket.data["2m_temperature"][at("2015-01-05", "2015-01-07")])


# ------------------------------------------------------------------ time axis
def test_period_is_clipped_to_the_data_and_preliminary_days_are_flagged(bucket, home):
    p = plan(spec(home, time=TimeSpec("2014-12-30", "2015-01-02")))
    assert str(p.labels[0]) == "2015-01-01 00:00:00" and any("clipped" in w for w in p.warnings)
    assert not any("ERA5T" in w for w in p.warnings)
    p = plan(spec(home, time=TimeSpec("2015-02-03", "2015-02-20")))
    assert str(p.labels[-1]) == f"{LAST} 23:00:00" and any("2015-02-04" in w and "ERA5T" in w for w in p.warnings)
    p = plan(spec(home, time=TimeSpec("2015-01-01", "2015-01-02")))
    assert p.warnings == []
    with pytest.raises(PlanError, match="2015-01-01 00:00:00"):
        plan(spec(home, time=TimeSpec("1950-01-01", "1950-01-02")))


def test_units_hold_many_hours_and_do_not_depend_on_the_period(bucket, home):
    a = plan(spec(home, time=TimeSpec("2015-01-01", "2015-02-05")))
    b = plan(spec(home, time=TimeSpec("2015-01-01", "2015-02-06")))
    assert len(a.units) == 2 and a.units[0].span == planner.UNIT_HOURS == b.units[0].span
    assert not chunking.units_rewrite_chunks(a)


# ------------------------------------------------------------------ resume, sample, partial reads
def test_resume_downloads_nothing_twice(bucket, home, monkeypatch):
    monkeypatch.setattr(planner, "UNIT_HOURS", 24)
    from skysqueezer import engine

    real, n = engine.Engine._process_unit, {"k": 0}

    def fails_once(self, u, pool):
        n["k"] += 1
        if n["k"] == 2:
            raise RuntimeError("boom")
        return real(self, u, pool)

    monkeypatch.setattr(engine.Engine, "_process_unit", fails_once)
    s = spec(home, variables=["temperature"], levels=[500], time=TimeSpec("2015-01-05", "2015-01-07"))
    job = create_job(s)
    assert run_foreground(job) == "failed"
    assert run_foreground(job) == "completed"
    np.testing.assert_array_equal(xr.open_zarr(s.zarr_path).temperature.values[:, 0],
                                  bucket.data["temperature"][at("2015-01-05", "2015-01-07")][:, 1])
    got = [(p, r) for p, r, *_ in bucket.chunks("temperature")]
    assert len(got) == len(set(got))


def test_sample_measures_and_the_job_reuses_it(bucket, home):
    s = spec(home, variables=["temperature"], levels=[700], area=AreaSpec("bbox", west=0, east=50, south=0, north=40))
    info = service.datasets("arco-era5", "arco")[0]
    s.dataset_url = info["url"]
    service.dataset_load(info, None)
    before = service.plan(s.to_dict(), 4, True)
    assert before["ok"] and before["key"] is None and not before["est"]["download_measured"]
    service.sample_run(s.to_dict(), None, 12)
    after = service.plan(s.to_dict(), 4, True)
    assert after["est"]["download_measured"] and after["est"]["zarr_measured"]
    sampled = {p for p, *_ in bucket.chunks("temperature")}
    assert len(sampled) == 12
    bucket.log.clear()
    ds = run(s)
    again = {p for p, *_ in bucket.chunks("temperature")}
    assert len(again) == 36 and not again & sampled
    rows, cols = np.where((LAT >= 0) & (LAT <= 40))[0], np.where(LON <= 50)[0]
    want = bucket.data["temperature"][at("2015-01-05", "2015-01-06")][:, 2][:, rows][:, :, cols]
    np.testing.assert_array_equal(ds.temperature.values[:, 0], want)
    # another level of the same chunks: what was sampled does not hold it, and is not mistaken for it
    s2 = spec(home, dataset_url=info["url"], variables=["temperature"], levels=[200], output=OutputSpec(directory=str(home / "out"), name="o2"))
    assert service.plan(s2.to_dict(), 4, True)["ok"]
    np.testing.assert_array_equal(run(s2).temperature.values[:, 0], bucket.data["temperature"][at("2015-01-05", "2015-01-06")][:, 0])


def test_big_chunks_make_a_smaller_sample(bucket, home, monkeypatch):
    p = plan(spec(home, variables=["temperature"]))
    assert sample.default_requests(p) == 40
    monkeypatch.setattr(sample, "MAX_BYTES", 8 * p.raw_bytes / p.n_requests * p.compression)
    assert sample.default_requests(p) == 8


@pytest.mark.parametrize("case", ["no ranges", "replaced once", "always replaced"])
def test_awkward_servers(bucket, home, case):
    bucket.ranges = case != "no ranges"
    bucket.replace = {"replaced once": 1, "always replaced": 10**6}.get(case, 0)
    ds = run(spec(home, variables=["temperature"], levels=[850], time=TimeSpec("2015-01-05", "2015-01-05")))
    np.testing.assert_array_equal(ds.temperature.values[:, 0], bucket.data["temperature"][at("2015-01-05", "2015-01-05")][:, 3])


@pytest.mark.parametrize("comp", [BLOSC, numcodecs.Blosc("zstd", 5, 2, 4096), numcodecs.Blosc("lz4", 5, 1, 1 << 16), numcodecs.Blosc("lz4", 0, 0, 4096),
                                  numcodecs.Blosc("lz4", 5, 1)])
def test_take_returns_the_same_bytes_from_whole_and_partial_files(comp):
    raw = np.random.default_rng(0).random(1_000_000, dtype="f4").tobytes()
    frame = comp.encode(np.frombuffer(raw, "f4"))
    fr = partial.parse(frame)
    for ranges in ([(0, 40)], [(3_999_960, 4_000_000)], [(4000, 4200), (2_000_000, 2_800_000)], [(0, 4_000_000)]):
        want = b"".join(raw[a:b] for a, b in ranges)
        assert partial.take(frame, ranges) == want
        blocks = fr.blocks(ranges)
        ext = fr.extents(blocks)
        part = partial.pack(fr, blocks, [frame[a:b] for a, b in (ext[i] for i in blocks)])
        assert partial.is_partial(part) and partial.take(io.BytesIO(part), ranges) == want
    assert fr.n > 3
    part = partial.pack(fr, [0, 1], [frame[a:b] for a, b in fr.extents([0, 1]).values()])
    with pytest.raises(ValueError, match="not downloaded"):
        partial.take(part, [(3_990_000, 3_990_004)])


def test_datasets_cannot_be_combined(bucket, home):
    from skysqueezer.job import PartSpec

    s = spec(home, parts=[PartSpec(dataset=SURFACE, variables=["2m_temperature"]), PartSpec(dataset=PRESSURE, variables=["temperature"])])
    r = service.plan(s.to_dict(), 4, True)
    assert not r["ok"] and "Earth Data Hub" in r["error"]
