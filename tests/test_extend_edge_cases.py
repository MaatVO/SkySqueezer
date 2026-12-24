"""Extending a store: refused when the new periods would not mean the same, never leaving wrong or empty steps, and
taken back when the unfinished job is deleted."""

import copy
import json
import shutil
import time

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from skysqueezer import cli, engine, runner, service, store
from skysqueezer.job import AreaSpec, DownloadSpec, JobSpec, OutputSpec, PartSpec, TimeSpec, resolve_names
from skysqueezer.runner import create_job, run_foreground, status

T0 = pd.Timestamp("1940-01-01") + pd.Timedelta(hours=700000)
BOX = AreaSpec("bbox", west=0, east=60, south=0, north=45)
BASE, AFTER, LATER, BEFORE = (("2019-11-20", "2019-11-24"), ("2019-11-25", "2019-12-12"), ("2019-12-13", "2019-12-20"),
                              ("2019-11-13", "2019-11-19"))


def spec(srv, home, days=BASE, freq="none", **kw):
    out = kw.pop("output", {})
    kw.setdefault("variables", ["t2m"])
    return JobSpec(dataset="x", dataset_url=srv.url, area=BOX, time=TimeSpec(*days, freq),
                   output=OutputSpec(directory=str(home / "out"), name="o", keepbits=None, **out),
                   download=DownloadSpec(key="test", min_free_gb=0.01), **kw)


def extension(base, days, direction="forward"):
    e = copy.deepcopy(base)
    e.time.start, e.time.end = days
    e.output.target_mode, e.output.target_store = "extend", str(base.icechunk_path)
    e.output.extend_direction = direction
    return e


def run(s):
    job = create_job(s)
    assert run_foreground(job) == "completed", status(job)["error"]
    return job


def stopped(monkeypatch, s, action="cancel", after=1):
    """A job stopped by ``action`` after ``after`` units."""
    real, n = engine.Engine._process_unit, []

    def f(self, u, pool):
        real(self, u, pool)
        n.append(u)
        if len(n) >= after:
            self.request_stop(action)

    job = create_job(s)
    with monkeypatch.context() as m:
        m.setattr(engine.Engine, "_process_unit", f)
        assert run_foreground(job) in ("cancelled", "paused")
    return job


def opened(s):
    repo = store.open_repo(s.icechunk_path)
    return {"zarr": xr.open_zarr(s.zarr_path), "icechunk": xr.open_zarr(repo.readonly_session("main").store,
                                                                        consolidated=False)}


def check(srv, s, *periods, names=(("t2m", "t2m"),)):
    """Every hourly value of both stores against the source, and exactly these periods."""
    want = pd.DatetimeIndex(np.concatenate([pd.date_range(a, pd.Timestamp(b) + pd.Timedelta(hours=23), freq="h")
                                            for a, b in periods]))
    for kind, ds in opened(s).items():
        assert list(pd.DatetimeIndex(ds.valid_time.values)) == list(want), kind
        t = ((want - T0) / pd.Timedelta(hours=1)).astype(int)
        i = [int(np.argmin(abs(srv.lat - v))) for v in ds.latitude.values]
        j = [int(np.argmin(abs(srv.lon - v))) for v in ds.longitude.values]
        for name, src in names:
            np.testing.assert_array_equal(ds[name].values, srv.data[src][t][:, i][:, :, j], err_msg=f"{kind} {name}")


@pytest.mark.parametrize("change", [dict(freq="none"), dict(tz_offset=12), dict(freq="hours", hours=6),
                                    dict(freq="month"), dict(stats={"t2m": ["max"]})])
def test_other_time_settings_are_refused(home, fake_edh, change):
    base = spec(fake_edh, home, freq="day")
    run(base)
    e = extension(base, ("2019-12-01", "2019-12-31"))
    for k, v in change.items():
        setattr(e.time, k, v)
    job = create_job(e)
    assert run_foreground(job) == "failed"
    ds = opened(base)
    assert all(len(x.valid_time) == 5 for x in ds.values())


def test_another_dataset_is_refused(home, fake_edh):
    base = spec(fake_edh, home)
    run(base)
    e = extension(base, AFTER)
    e.dataset = "another"
    assert run_foreground(create_job(e)) == "failed"
    check(fake_edh, base, BASE)


@pytest.mark.parametrize("direction,days", [("forward", AFTER), ("backward", BEFORE)])
def test_fewer_variables_are_refused(home, fake_edh, direction, days):
    base = spec(fake_edh, home, variables=["t2m", "tp"])
    run(base)
    e = extension(base, days, direction)
    e.variables = ["t2m"]
    assert run_foreground(create_job(e)) == "failed"
    check(fake_edh, base, BASE, names=(("t2m", "t2m"), ("tp", "tp")))


LAYOUTS = {"auto": {}, "shard": dict(chunk_layout="custom", chunk_time=5, chunk_lat=3, chunk_lon=4, sharding=True)}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("action", ["cancel", "pause"])
def test_a_stopped_extension_resumes(home, fake_edh, monkeypatch, layout, action):
    base = spec(fake_edh, home, output=LAYOUTS[layout])
    run(base)
    job = stopped(monkeypatch, extension(base, AFTER), action)
    assert run_foreground(job) == "completed", status(job)["error"]
    check(fake_edh, base, BASE, AFTER)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_one_extension_at_a_time(home, fake_edh, monkeypatch, layout):
    base = spec(fake_edh, home, output=LAYOUTS[layout])
    run(base)
    first = stopped(monkeypatch, extension(base, AFTER))
    second = create_job(extension(base, LATER))
    assert run_foreground(second) == "failed"
    assert run_foreground(first) == "completed"
    assert run_foreground(second) == "completed", status(second)["error"]
    check(fake_edh, base, BASE, AFTER, LATER)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_deleting_an_unfinished_extension_takes_it_back(home, fake_edh, monkeypatch, layout):
    base = spec(fake_edh, home, output=LAYOUTS[layout])
    run(base)
    job = stopped(monkeypatch, extension(base, AFTER))
    runner.delete(job, outputs=True)
    check(fake_edh, base, BASE)
    run(extension(base, AFTER))
    check(fake_edh, base, BASE, AFTER)


@pytest.mark.parametrize("how", ["store away", "by hand", "other machine"])
def test_an_extension_whose_job_is_gone_does_not_block_the_store(home, fake_edh, monkeypatch, how):
    base = spec(fake_edh, home)
    run(base)
    with monkeypatch.context() as m:
        if how == "other machine":
            m.setattr(store.socket, "gethostname", lambda: "elsewhere")
        job = stopped(monkeypatch, extension(base, AFTER))
    if how == "store away":
        base.icechunk_path.rename(home / "away")
        runner.delete(job)
        (home / "away").rename(base.icechunk_path)
    else:
        shutil.rmtree(job)
    time.sleep(1.1)  # job ids hold the second: the new job must not get the id of the removed one
    new = create_job(extension(base, AFTER))
    if how == "other machine":  # the job may well be there
        assert run_foreground(new) == "failed" and "not finished" in status(new)["error"]
        return
    assert run_foreground(new) == "completed", status(new)["error"]
    check(fake_edh, base, BASE, AFTER)
    rec = opened(base)["icechunk"].attrs["edh_extensions"][new.name]
    assert rec["finished"] and "job_dir" not in rec and "host" not in rec


def test_the_plan_says_what_an_extension_would_do(home, fake_edh):
    """The form learns before the launch that a period overlaps the store, and is told about gaps."""
    base = spec(fake_edh, home)
    run(base)
    service.dataset_load({"url": fake_edh.url}, "test")

    def plan(days, direction="forward"):
        return service.plan(extension(base, days, direction).to_dict(), 8, False)

    assert "repeat times" in plan(("2019-11-23", "2019-11-30"))["error"]
    assert "repeat times" in plan(AFTER, "backward")["error"]
    for days, direction, gap in ((AFTER, "forward", 0), (BEFORE, "backward", 0), (LATER, "forward", 1),
                                 (("2019-11-10", "2019-11-12"), "backward", 1)):
        r = plan(days, direction)
        assert r["ok"], r.get("error")
        assert sum("gap" in w for w in r["summary"]["warnings"]) == gap, (days, direction)


def test_a_job_that_extends_a_damaged_store_can_be_deleted(home, fake_edh, monkeypatch):
    base = spec(fake_edh, home)
    run(base)
    job = stopped(monkeypatch, extension(base, AFTER))
    for p in base.icechunk_path.rglob("*"):
        if p.is_file():
            p.write_bytes(b"x")
    runner.delete(job)
    assert not job.exists()


def test_minus_180_and_180_are_the_same_meridian(home, fake_edh):
    base = spec(fake_edh, home)
    base.area = AreaSpec("bbox", west=171, east=180, south=0, north=9)
    run(base)
    repo = store.open_repo(base.icechunk_path)
    s = repo.writable_session("main")
    lon = zarr.open_group(s.store, mode="r+")["longitude"]
    assert lon[-1] == 180
    lon[-1] = -180.0  # as an older version labelled it
    s.commit("old label")
    run(extension(base, AFTER))
    assert opened(base)["icechunk"].longitude.values[-1] == -180


def test_deleting_a_finished_extension_keeps_its_data(home, fake_edh):
    base = spec(fake_edh, home)
    run(base)
    job = run(extension(base, AFTER))
    runner.delete(job, outputs=True)
    check(fake_edh, base, BASE, AFTER)


def test_an_interrupted_combined_extension_resumes(home, fake_edh, monkeypatch):
    parts = [PartSpec(dataset="one", dataset_url=fake_edh.url, variables=["t2m"]),
             PartSpec(dataset="two", dataset_url=fake_edh.url, variables=["t2m", "tp"])]
    resolve_names(parts)
    base = spec(fake_edh, home, parts=parts)
    run(base)
    real, n = engine.Engine._process_unit, []

    def boom(self, u, pool):
        n.append(u)
        if len(n) == 3:
            raise RuntimeError("boom")
        real(self, u, pool)

    job = create_job(extension(base, AFTER))
    with monkeypatch.context() as m:
        m.setattr(engine.Engine, "_process_unit", boom)
        assert run_foreground(job) == "failed"
    assert run_foreground(job) == "completed", status(job)["error"]
    check(fake_edh, base, BASE, AFTER, names=(("t2m", "t2m"), (parts[1].rename["t2m"], "t2m"), ("tp", "tp")))


def test_export_waits_for_the_extension(home, fake_edh, monkeypatch, capsys):
    base = spec(fake_edh, home)
    first = run(base)
    stopped(monkeypatch, extension(base, AFTER))
    monkeypatch.setattr("sys.argv", ["sks-dl", "export", first.name])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code not in (0, None)
    assert len(xr.open_zarr(base.zarr_path).valid_time) == 24 * 5


@pytest.mark.parametrize("freq,labels,start,end", [
    ("month", ("2020-01-01", "2020-02-01"), "2020-03-01T00", "2019-12-31T23"),
    ("year", ("2020-01-01", "2021-01-01"), "2022-01-01T00", "2019-12-31T23"),
    ("day", ("2020-01-01", "2020-01-02"), "2020-01-03T00", "2019-12-31T23"),
    ("none", ("2020-01-01T00", "2020-01-01T01"), "2020-01-01T02", "2019-12-31T23")])
def test_the_periods_offered_next(freq, labels, start, end):
    a, b = map(pd.Timestamp, labels)
    r = store._next_periods(a, b, b - a, {"freq": freq})
    assert r["next_start"].startswith(start) and r["prev_end"].startswith(end)
    json.dumps(r)
