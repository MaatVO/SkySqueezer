"""The job's chunk layout and shards in the kept Icechunk repository: rechunked in place after the download
(resumable, verified, history pruned), copied as-is by the export, and kept when the store is extended."""

import numpy as np
import xarray as xr
import zarr
from test_engine import spec, times

from skysqueezer import engine, runner, store
from skysqueezer.job import AreaSpec, DownloadSpec, OutputSpec, TimeSpec

BOX = AreaSpec("bbox", west=-60, east=60, south=-40, north=50)


def out(home, name, **kw):
    base = {"directory": str(home / "out"), "name": name, "keepbits": None, "export_zarr": False,
            "keep_icechunk": True, "chunk_layout": "timeseries", "sharding": True}
    base.update(kw)
    return OutputSpec(**base)


def job_spec(fake, home, name, start="2019-11-10", end="2019-11-25", memory_gb=16.0, **kw):
    return spec(fake, home / "out", variables=["t2m", "t", "lsm"], levels=[850, 500],
                time=TimeSpec(start, end, "none"), area=BOX, output=out(home, name, **kw),
                download=DownloadSpec(key="test", connections=4, min_free_gb=0.1, memory_gb=memory_gb))


def expected(fake, start, end, name="t2m", level=None):
    lat_i = np.where((fake.lat >= -40) & (fake.lat <= 50))[0]
    lon180 = (fake.lon + 180) % 360 - 180
    lon_i = np.where((lon180 >= -60) & (lon180 <= 60))[0]
    lon_i = lon_i[np.argsort(lon180[lon_i])]
    tt = times(fake)
    a = fake.data[name][np.where((tt >= start) & (tt < end))[0]]
    if level is not None:
        a = a[:, level]
    return a[:, lat_i][:, :, lon_i]


def main_group(s):
    repo = store.open_repo(s.icechunk_path)
    return repo, zarr.open_group(repo.readonly_session("main").store, mode="r")


def test_icechunk_only_gets_the_layout_and_shards(home, fake_edh):
    s = job_spec(fake_edh, home, "ic")
    assert runner.run_foreground(runner.create_job(s)) == "completed"
    repo, g = main_group(s)
    a = g["t2m"]
    assert a.shards is not None and a.chunks[0] == a.shape[0]  # time series: the whole period in one chunk
    assert g["t"].shards is not None and g.attrs["edh_layout"] == {"chunk_layout": "timeseries", "sharding": True}
    assert store.RECHUNK_BRANCH not in repo.list_branches()
    assert len(list(repo.ancestry(branch="main"))) <= 3  # the per-unit history (download layout) is gone
    ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
    np.testing.assert_array_equal(ds.t2m.values, expected(fake_edh, "2019-11-10", "2019-11-26"))
    np.testing.assert_array_equal(ds.t.values[:, 1], expected(fake_edh, "2019-11-10", "2019-11-26", "t", 2))  # 500 hPa


def test_history_kept_when_asked(home, fake_edh):
    s = job_spec(fake_edh, home, "keep", prune_history=False)
    assert runner.run_foreground(runner.create_job(s)) == "completed"
    repo, g = main_group(s)
    assert g["t2m"].shards is not None
    msgs = [x.message for x in repo.ancestry(branch="main")]
    assert any(m.startswith("unit ") for m in msgs) and any(m.startswith("rechunk") for m in msgs)
    first = list(repo.ancestry(branch="main"))[-2]  # the store as the download wrote it is still there
    old = zarr.open_group(repo.readonly_session(snapshot_id=first.id).store, mode="r")
    assert "t2m" not in old or old["t2m"].shards is None


def test_auto_layout_is_not_rewritten(home, fake_edh):
    s = job_spec(fake_edh, home, "auto", chunk_layout="auto", sharding=False)
    assert runner.run_foreground(runner.create_job(s)) == "completed"
    repo, g = main_group(s)
    assert "edh_layout" not in g.attrs
    assert any(x.message.startswith("unit ") for x in repo.ancestry(branch="main"))  # nothing pruned


def test_rechunk_pauses_and_resumes(home, fake_edh, monkeypatch):
    monkeypatch.setattr(store, "COMMIT_EVERY_S", -1)  # commit after every block
    s = job_spec(fake_edh, home, "pause", memory_gb=2e-5)  # tiny budget: many blocks
    job = runner.create_job(s)
    calls = {"n": 0}
    orig = engine.Engine._should_stop

    def stop_after_some(self):
        calls["n"] += 1
        return calls["n"] > 3

    monkeypatch.setattr(engine.Engine, "_should_stop", stop_after_some)
    assert runner.run_foreground(job) == "paused"
    repo, g = main_group(s)
    assert store.RECHUNK_BRANCH in repo.list_branches() and g["t2m"].shards is None  # main untouched
    done = next(repo.ancestry(branch=store.RECHUNK_BRANCH)).metadata["done"]
    assert sum(done.values()) == 3
    monkeypatch.setattr(engine.Engine, "_should_stop", orig)
    assert runner.run_foreground(job) == "completed"
    assert "rechunking resumes at block 3" in (job / "log.txt").read_text()
    repo, g = main_group(s)
    assert g["t2m"].shards is not None and store.RECHUNK_BRANCH not in repo.list_branches()
    ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
    np.testing.assert_array_equal(ds.t2m.values, expected(fake_edh, "2019-11-10", "2019-11-26"))


def test_both_formats_share_the_layout(home, fake_edh):
    s = job_spec(fake_edh, home, "both", export_zarr=True)
    assert runner.run_foreground(runner.create_job(s)) == "completed"
    _, g = main_group(s)
    z = zarr.open_group(str(s.zarr_path), mode="r")
    for v in ("t2m", "t", "lsm"):
        assert (z[v].chunks, z[v].shards) == (g[v].chunks, g[v].shards)
    assert z["t2m"].shards is not None


def test_extend_a_rechunked_store_forward_and_backward(home, fake_edh):
    s1 = job_spec(fake_edh, home, "ext", start="2019-11-15", end="2019-11-19", export_zarr=True)
    assert runner.run_foreground(runner.create_job(s1)) == "completed"
    _, g = main_group(s1)
    layout = {v: (g[v].chunks, g[v].shards) for v in ("t2m", "t")}

    for start, end, direction in (("2019-11-20", "2019-11-24", "forward"), ("2019-11-10", "2019-11-14", "backward")):
        s = job_spec(fake_edh, home, "ext", start=start, end=end, export_zarr=True, target_mode="extend",
                     target_store=str(s1.icechunk_path), extend_direction=direction)
        job = runner.create_job(s)
        assert runner.run_foreground(job) == "completed"
        repo, g = main_group(s1)
        rec = g.attrs["edh_extensions"][job.name]
        assert rec["staged"] and rec["merged"] and store.STAGE not in g  # staged, then merged once
        assert {v: (g[v].chunks, g[v].shards) for v in ("t2m", "t")} == layout  # the store keeps its layout
    ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
    np.testing.assert_array_equal(ds.t2m.values, expected(fake_edh, "2019-11-10", "2019-11-25"))
    np.testing.assert_array_equal(ds.t.values[:, 0], expected(fake_edh, "2019-11-10", "2019-11-25", "t", 1))  # 850 hPa
    z = xr.open_zarr(s1.zarr_path)  # the companion Zarr follows, in the same layout
    np.testing.assert_array_equal(z.t2m.values, ds.t2m.values)
    assert zarr.open_group(str(s1.zarr_path), mode="r")["t2m"].shards == g["t2m"].shards


def test_region_blocks_write_each_unit_once():
    blocks = store._region_blocks((24, 10, 10), (48, 20, 20), (200, 40, 40), 1e12, 4, t0=30, t1=170)
    seen = {}
    for sl in blocks:
        for t in range(sl[0].start, sl[0].stop):
            for y in range(sl[1].start, sl[1].stop, 20):
                for x in range(sl[2].start, sl[2].stop, 20):
                    seen.setdefault((t // 48, y // 20, x // 20), set()).add(blocks.index(sl))
    assert all(len(v) == 1 for v in seen.values())
    covered = sum((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start) * (sl[2].stop - sl[2].start)
                  for sl in blocks)
    assert covered == 140 * 40 * 40 and min(sl[0].start for sl in blocks) == 30


def test_backward_extension_of_a_rechunked_store_stays_within_memory(home, fake_edh, monkeypatch):
    """A time-series chunk is the whole period: moving the old data later must not read it all at once."""
    budget = 2e-5  # GB
    s1 = job_spec(fake_edh, home, "mem", start="2019-11-12", end="2019-11-25", memory_gb=budget)
    assert runner.run_foreground(runner.create_job(s1)) == "completed"
    reads = []
    orig = zarr.Array.__getitem__

    def spy(self, sel):
        out = orig(self, sel)
        if isinstance(out, np.ndarray):
            reads.append(out.nbytes)
        return out

    real = store.extend_repo

    def extend(*a, **k):
        monkeypatch.setattr(zarr.Array, "__getitem__", spy)
        try:
            return real(*a, **k)
        finally:
            monkeypatch.setattr(zarr.Array, "__getitem__", orig)

    monkeypatch.setattr(store, "extend_repo", extend)
    s = job_spec(fake_edh, home, "mem", start="2019-11-10", end="2019-11-11", memory_gb=budget,
                 target_mode="extend", target_store=str(s1.icechunk_path), extend_direction="backward")
    assert runner.run_foreground(runner.create_job(s)) == "completed"
    _, g = main_group(s1)
    assert reads and max(reads) <= budget * 1e9 / 3  # was the whole variable (349,440 B) at once
    ds = xr.open_zarr(store.open_repo(s1.icechunk_path).readonly_session("main").store, consolidated=False)
    np.testing.assert_array_equal(ds.t2m.values, expected(fake_edh, "2019-11-10", "2019-11-26"))
    np.testing.assert_array_equal(ds.t.values[:, 1], expected(fake_edh, "2019-11-10", "2019-11-26", "t", 2))


def test_a_crash_after_the_rechunk_keeps_the_layout_record(home, fake_edh, monkeypatch):
    """The store, not the state file, says it was rechunked: a crash right after the rechunk loses nothing."""
    s = job_spec(fake_edh, home, "crash", export_zarr=True)
    job = runner.create_job(s)
    real = store.rechunk_repo
    hit = {"n": 0}

    def crash_after(*a, **k):
        n = real(*a, **k)
        if not hit["n"]:
            hit["n"] = 1
            raise KeyboardInterrupt("crash")
        return n

    monkeypatch.setattr(store, "rechunk_repo", crash_after)
    try:
        runner.run_foreground(job)
        raise AssertionError("no crash")
    except KeyboardInterrupt:
        pass
    assert runner.run_foreground(job) == "completed"
    _, g = main_group(s)
    assert g["t2m"].shards is not None and g.attrs["edh_layout"] == {"chunk_layout": "timeseries", "sharding": True}
    z = zarr.open_group(str(s.zarr_path), mode="r")
    assert (z["t2m"].chunks, z["t2m"].shards) == (g["t2m"].chunks, g["t2m"].shards)


def test_disk_need_counts_the_rechunk_and_export_copies():
    from skysqueezer.chunking import disk_need

    def need(fmt, rechunk, prune=True, spool=0.0):
        o = OutputSpec(directory="/x", name="n", export_zarr=fmt != "icechunk", keep_icechunk=fmt != "zarr",
                       prune_history=prune)
        d = disk_need(o, 100.0, rechunk, spool)
        return d["final"], d["peak"]

    assert need("icechunk", False, spool=20) == (100, 120)  # temporary chunks beside the repository
    assert need("icechunk", True) == (100, 200)  # both layouts until the copy is verified and pruned
    assert need("icechunk", True, prune=False) == (200, 200)
    assert need("zarr", False) == (100, 200)  # the repository is removed only after the export
    assert need("both", True) == (200, 200)
    assert need("both", True, prune=False) == (300, 300)


def test_rechunk_waits_for_free_space(home, fake_edh, monkeypatch):
    import shutil
    from collections import namedtuple

    from skysqueezer.gui.app import job_error_text
    from skysqueezer.util import read_json

    usage = namedtuple("usage", "total used free")
    real = shutil.disk_usage
    # enough for the download (above min_free_gb = 0.1 GB) but not for a second copy on top of that reserve
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**12, 0, int(0.1e9) + 1))
    s = job_spec(fake_edh, home, "full")
    job = runner.create_job(s)
    assert runner.run_foreground(job) == "failed"
    err = read_json(job / "state.json")["error"]
    assert "not enough free disk space to rechunk" in err
    assert job_error_text(err).endswith("Free some space, then Resume.")
    repo, g = main_group(s)
    assert store.RECHUNK_BRANCH not in repo.list_branches() and g["t2m"].shards is None  # nothing written
    monkeypatch.setattr(shutil, "disk_usage", real)
    assert runner.run_foreground(job) == "completed"
    repo, g = main_group(s)
    assert g["t2m"].shards is not None


def test_export_checks_free_space(home, fake_edh, monkeypatch):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    calls = []
    orig = engine.Engine._room_to_export

    def tight(self, st, keep_layout):
        calls.append(keep_layout)
        monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**12, 0, int(0.1e9)))
        return orig(self, st, keep_layout)

    monkeypatch.setattr(engine.Engine, "_room_to_export", tight)
    s = job_spec(fake_edh, home, "zx", export_zarr=True, keep_icechunk=False)
    job = runner.create_job(s)
    assert runner.run_foreground(job) == "failed"
    assert calls and not s.zarr_path.exists() and s.icechunk_path.exists()  # the repository is kept
    assert "not enough free disk space to export to Zarr" in (job / "log.txt").read_text()
