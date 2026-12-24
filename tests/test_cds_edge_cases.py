"""Climate Data Store: awkward GRIB results, forecasts, monthly products, queue states and failures, each checked
against the values the fake CDS encodes (tests/fake_cds.py)."""

import builtins
import errno
import json

import eccodes as ec
import fake_cds
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from fake_cds import value
from test_cds_engine import ERA, fast, ledger, spec  # noqa: F401

from skysqueezer import runner, service, store
from skysqueezer.job import AreaSpec, JobSpec, OutputSpec, Point, TimeSpec
from skysqueezer.planner import PlanError
from skysqueezer.runner import create_job, run_foreground, status
from skysqueezer.sources.cds import client, output
from skysqueezer.sources.cds import engine as cds_engine
from skysqueezer.util import level_number

MONTHLY = "reanalysis-era5-single-levels-monthly-means"
CERRA = "reanalysis-cerra-single-levels"
WAVE = "significant_height_of_combined_wind_waves_and_swell"
SMALL = AreaSpec(mode="bbox", west=10, south=45, east=11, north=46)
CERRA_BOX = AreaSpec(mode="bbox", west=0, south=40, east=3, north=42)
grib = fake_cds.grib_result


def split(body):
    out, i = [], 0
    while i < len(body):
        n = int.from_bytes(body[i + 8:i + 16] if body[i + 7] == 2 else body[i + 4:i + 7], "big")
        out.append(body[i:i + n])
        i += n
    return out


def keys_of(msg, *names):
    h = ec.codes_new_from_message(msg)
    try:
        return [ec.codes_get(h, k) for k in names]
    finally:
        ec.codes_release(h)


def tweak(msg, **kw):
    h = ec.codes_new_from_message(msg)
    try:
        for k, v in kw.items():
            ec.codes_set(h, k, v)
        return ec.codes_get_message(h)
    finally:
        ec.codes_release(h)


def run(s):
    job = create_job(s)
    return job, run_foreground(job)


def results(monkeypatch, f):
    monkeypatch.setattr(fake_cds, "grib_result", f)


def check(s, short, param):
    ds = xr.open_zarr(s.zarr_path)
    lat, lon = np.meshgrid(ds.latitude, ds.longitude, indexing="ij")
    for k, t in enumerate(pd.DatetimeIndex(ds.valid_time.values)):
        np.testing.assert_allclose(ds[short].values[k], value(param, t, lat, lon), atol=1e-3, err_msg=f"{short} {t}")
    return ds


# ---------------------------------------------------------------- grids

def test_waves_are_not_mixed_with_the_atmosphere(home, fast):
    """ERA5's waves are on a 0.5° grid, the rest on 0.25°: one native store cannot hold both."""
    s = spec(home, variables=("2m_temperature", WAVE), end="2020-01-01", area=SMALL)
    job, st = run(s)
    assert st == "failed" and "wave" in status(job)["error"] and fast.submissions == 0


def test_messages_on_another_grid_stop_the_job(home, fast, monkeypatch):
    def two_grids(d, i):
        coarse = grib(d, dict(i, variable=["total_precipitation"], grid="0.5/0.5"))
        return grib(d, dict(i, variable=["2m_temperature"])) + coarse

    results(monkeypatch, two_grids)
    job, st = run(spec(home, end="2020-01-01", area=SMALL))
    assert st == "failed" and "grid" in status(job)["error"]


def flipped(msg, axis):
    """The same field stored from the other end of one axis."""
    h = ec.codes_new_from_message(msg)
    v = ec.codes_get_values(h).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni"))
    name, flag = ("latitude", "jScansPositively") if axis == "j" else ("longitude", "iScansNegatively")
    first, last = (f"{name}Of{x}GridPointInDegrees" for x in ("First", "Last"))
    a, b = ec.codes_get(h, first), ec.codes_get(h, last)
    ec.codes_set(h, flag, 1)
    ec.codes_set(h, first, b)
    ec.codes_set(h, last, a)
    ec.codes_set_values(h, (v[::-1] if axis == "j" else v[:, ::-1]).ravel())
    out = ec.codes_get_message(h)
    ec.codes_release(h)
    return out


@pytest.mark.parametrize("axis", ["i", "j"])
def test_scan_directions(home, fast, monkeypatch, axis):
    results(monkeypatch, lambda d, i: b"".join(flipped(m, axis) for m in split(grib(d, i))))
    s = spec(home, end="2020-01-01", area=SMALL)
    assert run(s)[1] == "completed"
    check(s, "t2m", 167)


def test_a_variable_the_result_lacks_stops_the_job(home, fast, monkeypatch):
    results(monkeypatch, lambda d, i: grib(d, dict(i, variable=["2m_temperature"])))
    job, st = run(spec(home, end="2020-01-01", area=SMALL))
    assert st == "failed" and "total_precipitation" in status(job)["error"]


def test_point_outside_the_domain_is_refused(home, fast):
    s = spec(home, dataset=CERRA, variables=("2m_temperature",), end="2020-01-01",
             area=AreaSpec(mode="points", points=[Point("sydney", -33.9, 151.2)]),
             options={"data_type": ["reanalysis"], "product_type": "analysis", "level_type": "surface_or_atmosphere"})
    job, st = run(s)
    assert st == "failed" and "sydney" in status(job)["error"]


# ---------------------------------------------------------------- times

def forecast(d, i):
    return b"".join(tweak(m, endStep=int(lead)) for lead in i["leadtime_hour"] for m in split(grib(d, i)))


def cerra(home, leads, **kw):
    return spec(home, dataset=CERRA, variables=["2m_temperature"], start="2020-01-02", end="2020-01-02",
                area=CERRA_BOX, options={"level_type": "surface_or_atmosphere", "data_type": ["reanalysis"],
                                         "product_type": "forecast", "leadtime_hour": leads}, **kw)


@pytest.mark.parametrize("leads", [["1"], ["3"], ["1", "2", "3"]])
def test_forecasts_are_stored_at_their_validity_time(home, fast, monkeypatch, leads):
    results(monkeypatch, forecast)
    s = cerra(home, leads)
    job, st = run(s)
    assert st == "completed", status(job)["error"]
    ds = xr.open_zarr(s.zarr_path)
    # forecasts start every 3 hours: those of the day before reach into the period
    want = sorted(t for n in leads for t in pd.date_range("2020-01-01", "2020-01-02 21:00", freq="3h")
                  + pd.Timedelta(hours=int(n)) if t.normalize() == pd.Timestamp("2020-01-02"))
    assert list(pd.DatetimeIndex(ds.valid_time.values)) == want
    assert not ds.t2m.isnull().all(("y", "x")).any()


def test_overlapping_lead_times_are_refused(home, fast):
    job, st = run(cerra(home, ["1", "4"]))  # 00 UTC + 4 h = 03 UTC + 1 h
    assert st == "failed" and "lead times" in status(job)["error"] and fast.submissions == 0


def test_forecasts_at_the_start_of_the_archive(home, fast, monkeypatch):
    """The first hours would need forecasts started before the data begin: left out with a warning."""
    results(monkeypatch, forecast)
    s = cerra(home, ["1", "2", "3"])
    s.time.start = s.time.end = "2019-01-01"  # the first year of the fixture
    job, st = run(s)
    assert st == "completed", status(job)["error"]
    ds = xr.open_zarr(s.zarr_path)
    assert list(pd.DatetimeIndex(ds.valid_time.values)) == list(pd.date_range("2019-01-01 01:00", "2019-01-01 23:00", freq="h"))
    assert not ds.t2m.isnull().any() and "no forecast in the archive" in (job / "log.txt").read_text()


@pytest.mark.parametrize("freq", ["none", "month"])
def test_a_utc_offset_does_not_move_monthly_means(home, fast, monkeypatch, freq):
    results(monkeypatch, monthly(0))
    s = spec(home, dataset=MONTHLY, start="2020-01-01", end="2020-02-29", area=SMALL, variables=["2m_temperature"],
             options={"product_type": ["monthly_averaged_reanalysis"]}, time={"freq": freq, "tz_offset": -5})
    assert run(s)[1] == "completed"
    check(s, "t2m", 167)
    assert list(pd.DatetimeIndex(xr.open_zarr(s.zarr_path).valid_time.values)) == [pd.Timestamp("2020-01-01"),
                                                                                     pd.Timestamp("2020-02-01")]


def monthly(accumulated_at):
    def result(d, i):
        out = []
        for y in i["year"]:
            for m in i["month"]:
                one = dict(i, year=[y], month=[m], day=["01"], time=["00:00"])
                for msg in split(grib(ERA, one)):
                    if keys_of(msg, "paramId")[0] == 228:
                        msg = tweak(msg, dataDate=int(f"{y}{m}01"), dataTime=100 * accumulated_at, startStep=0, endStep=0)
                    out.append(msg)
        return b"".join(out)
    return result


@pytest.mark.parametrize("hour", [0, 6])
def test_monthly_means_whatever_hour_they_are_stamped(home, fast, monkeypatch, hour):
    results(monkeypatch, monthly(hour))
    s = spec(home, dataset=MONTHLY, start="2019-12-15", end="2020-02-10", area=SMALL,
             options={"product_type": ["monthly_averaged_reanalysis"]})
    job, st = run(s)
    assert st == "completed", status(job)["error"]
    ds = check(s, "t2m", 167)
    assert list(pd.DatetimeIndex(ds.valid_time.values)) == list(pd.date_range("2019-12-01", periods=3, freq="MS"))
    assert not ds.tp.isnull().any()


def test_monthly_means_by_hour_of_day_are_refused(home, fast):
    job, st = run(spec(home, dataset=MONTHLY, area=SMALL,
                       options={"product_type": ["monthly_averaged_reanalysis_by_hour_of_day"]}))
    assert st == "failed" and "hour of day" in status(job)["error"] and fast.submissions == 0


def test_height_levels(home, fast):
    """Levels named 15_m in the form: a job file may give the number."""
    assert [level_number(x) for x in ("15_m", "850", 2.5, "surface")] == [15, 850, 2.5, None]
    s = JobSpec(source="cds", dataset="reanalysis-cerra-height-levels", variables=["2m_temperature"], levels=[50, 15],
                time=TimeSpec("2020-01-01", "2020-01-01"), area=CERRA_BOX,
                output=OutputSpec(directory=str(home), name="x"))
    s.cds.options = {"data_type": ["reanalysis"], "product_type": ["analysis"]}
    s.download.key = "cds-test"
    r = service.cds_plan(s.to_dict())
    assert r["ok"], r.get("error")
    assert r["requests"][0]["inputs"]["height_level"] == ["15_m", "50_m"]


# ---------------------------------------------------------------- queue and failures

def odd_status(monkeypatch, cds, name, jobs):
    """The first ``jobs`` requests report the status ``name`` for ever."""
    seen, view = set(), cds._view

    def f(j, request=False):
        d = view(j, request)
        if len(seen) < jobs or j["id"] in seen:
            seen.add(j["id"])
            d["status"] = name
        return d

    monkeypatch.setattr(cds, "_view", f)


@pytest.mark.parametrize("name", ["dismissed", "deleted", "rejected"])
def test_a_request_removed_on_the_website_is_made_again(home, fast, monkeypatch, name):
    odd_status(monkeypatch, fast, name, 1)
    s = spec(home, end="2020-01-01", area=SMALL)
    assert run(s)[1] == "completed" and fast.submissions == 2
    check(s, "t2m", 167)


def test_a_request_always_removed_stops_the_job(home, fast, monkeypatch):
    odd_status(monkeypatch, fast, "dismissed", 99)
    job, st = run(spec(home, end="2020-01-01", area=SMALL))
    assert st == "failed" and fast.submissions == 3


def test_empty_result_stops_the_job(home, fast, monkeypatch):
    results(monkeypatch, lambda d, i: b"")
    job, st = run(spec(home, end="2020-01-01", area=SMALL))
    assert st == "failed" and fast.submissions <= 3


def test_results_that_always_expire_stop_the_job(home, fast, monkeypatch):
    async def gone(self, jid):
        raise cds_engine.ResultsExpired("results expired")

    monkeypatch.setattr(cds_engine.CDSClient, "results", gone)
    job, st = run(spec(home, end="2020-01-01", area=SMALL))
    assert st == "failed" and fast.submissions <= 3


def test_disk_full_while_downloading_fails_and_resumes(home, fast, monkeypatch):
    real = builtins.open

    def full(path, mode="r", *a, **k):
        if str(path).endswith(".part") and mode in ("wb", "ab"):
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return real(path, mode, *a, **k)

    s = spec(home, end="2020-01-01", area=SMALL)
    with monkeypatch.context() as m:
        m.setattr(client, "open", full, raising=False)
        job, st = run(s)
    assert st == "failed" and "No space left" in status(job)["error"]
    assert run_foreground(job) == "completed" and fast.submissions == 1
    check(s, "t2m", 167)


def test_disk_full_while_creating_the_store_resumes(home, fast, monkeypatch):
    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    s = spec(home, end="2020-01-01", area=SMALL)
    with monkeypatch.context() as m:
        m.setattr(store, "create_repo", full)
        job, st = run(s)
    assert st == "failed"
    assert run_foreground(job) == "completed"
    check(s, "t2m", 167)


@pytest.mark.parametrize("remove", ["cancel", "delete"])
@pytest.mark.parametrize("owner", ["another job", "a script"])
def test_requests_of_others_are_left_alone(home, fast, monkeypatch, remove, owner):
    """A submission that never arrived, and the same request made by somebody else."""
    async def down(self, *a):
        raise client.CDSError("could not reach the Climate Data Store")

    job = create_job(spec(home, end="2020-01-01", area=SMALL))
    with monkeypatch.context() as m:
        m.setattr(client.CDSClient, "submit", down)
        assert run_foreground(job) == "failed"
    assert ledger(job)[0]["state"] == "submitting"
    fast.queue_delay = 1000
    other = create_job(spec(home, end="2020-01-01", area=SMALL, name="other"))
    real = cds_engine.Ledger.set

    def pause(self, e, **kw):
        real(self, e, **kw)
        if kw.get("state") == "queued":
            runner.set_control(other, action="pause")

    with monkeypatch.context() as m:
        m.setattr(cds_engine.Ledger, "set", pause)
        assert run_foreground(other) == "paused"
    if owner == "a script":  # no ledger names it, but it was made long after this submission
        (other / "requests.json").unlink()
        for j in fast.jobs.values():
            j["created"] = "2099-01-01T00:00:00"
    assert fast.active() == 1
    runner.stop(job, "cancel") if remove == "cancel" else runner.delete(job)
    assert fast.active() == 1


@pytest.mark.parametrize("remove", ["cancel", "delete"])
def test_an_unrecorded_submission_leaves_the_queue_too(home, fast, monkeypatch, remove):
    """The worker died between submitting and writing the ledger: cancelling or deleting the job finds the request."""
    fast.queue_delay = 1000
    real = cds_engine.Ledger.set

    def die(self, e, **kw):
        if kw.get("state") == "queued":
            raise KeyboardInterrupt
        real(self, e, **kw)

    job = create_job(spec(home, end="2020-01-01", area=SMALL))
    with monkeypatch.context() as m:
        m.setattr(cds_engine.Ledger, "set", die)
        with pytest.raises(BaseException):  # noqa: B017, PT011 - as good as a kill
            run_foreground(job)
            raise KeyboardInterrupt
    assert ledger(job)[0]["state"] == "submitting" and fast.active() == 1
    if remove == "cancel":
        runner.stop(job, "cancel")
    else:
        runner.delete(job)
    assert fast.active() == 0


def test_a_job_begun_before_directions_were_sampled_keeps_its_statistic(home, fast, monkeypatch):
    """Older versions averaged directions and codes: one store must not hold means and first values."""
    monkeypatch.setitem(fake_cds.PARAMS, "soil_type", 43)
    s = spec(home, variables=["soil_type"], start="2020-01-31", end="2020-02-01", area=SMALL, pack="month",
             time={"freq": "day"})
    real, legacy = cds_engine.CdsEngine._process_unit, lambda v: "sum" if v["step_type"] == "accum" else "mean"

    def once(self, u, *a, **k):
        r = real(self, u, *a, **k)
        self.request_stop("pause")
        return r

    job = create_job(s)
    with monkeypatch.context() as m:
        m.setattr(output, "default_stat", legacy)
        m.setattr(cds_engine.CdsEngine, "_process_unit", once)
        assert run_foreground(job) == "paused"
    saved = json.loads((job / "output.json").read_text())
    for v in saved["variables"]:
        del v["default_stat"]
    (job / "output.json").write_text(json.dumps(saved))
    assert run_foreground(job) == "completed", status(job)["error"]
    ds = xr.open_zarr(s.zarr_path)
    name, = ds.data_vars
    lat, lon = np.meshgrid(ds.latitude, ds.longitude, indexing="ij")
    for k, d in enumerate(pd.DatetimeIndex(ds.valid_time.values)):
        mean = np.mean([value(43, t, lat, lon) for t in pd.date_range(d, periods=24, freq="h")], axis=0)
        np.testing.assert_allclose(ds[name].values[k], mean, atol=1e-3)


def test_bad_time_settings_are_refused(home, fast):
    for t in (TimeSpec("2020-01-01", "2020-01-02", "weekly"), TimeSpec("2020-01-01", "2020-01-02", "hours", hours=0)):
        s = spec(home, area=SMALL)
        s.time = t
        with pytest.raises((PlanError, ValueError)):
            r = service.cds_plan(s.to_dict())
            raise PlanError(r["error"])
