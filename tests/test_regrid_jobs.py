"""Jobs that save the regridded grid, alone or beside the original one."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from skysqueezer import regrid, service, store
from skysqueezer.catalog import load_dataset
from skysqueezer.job import AreaSpec, JobSpec, OutputSpec, PartSpec, Point, RegridSpec, TimeSpec
from skysqueezer.planner import Plan, PlanError, make_regridder
from skysqueezer.runner import create_job, delete, run_foreground

from test_engine import spec as base_spec
from test_engine import times


@pytest.fixture(autouse=True)
def coarse(monkeypatch):
    """The fake data set has 9° cells: regrid it to 18° (30° does not exist on the real ones)."""
    monkeypatch.setattr(regrid, "STEPS", (*regrid.STEPS, 18.0, 30.0))


def spec(fake, home, save="both", step=18.0, **kw):
    return base_spec(fake, home / "out", **{"regrid": RegridSpec(save, step), **kw})


def expected(fake, area, name="t2m", step=18.0):
    """The whole period regridded in one go, cut to the area by the cells' centres."""
    s = JobSpec(area=area, regrid=RegridSpec("regridded", step))
    rg = make_regridder(s, fake.lat, fake.lon)
    return rg, rg.apply(fake.data[name])


BOX = AreaSpec("bbox", west=-60, east=60, south=-40, north=50)


@pytest.mark.parametrize("area", [AreaSpec("global"), AreaSpec("global", lon_convention="0..360"), BOX])
def test_both_grids(home, fake_edh, area):
    s = spec(fake_edh, home, area=area)
    first = len(fake_edh.requests)
    job = create_job(s)
    assert run_foreground(job) == "completed"
    got = [p for p in fake_edh.requests[first:] if "/t2m/c/" in p]
    assert len(got) == len(set(got))  # one download serves both grids
    a, b = s.stores()
    assert (a.output.name, b.output.name) == ("o", "o_18deg")
    sel = np.where((times(fake_edh) >= "2019-11-10") & (times(fake_edh) < "2019-12-01"))[0]
    # the original is what a job without regridding writes
    plain = base_spec(fake_edh, home / "plain", area=area)
    assert run_foreground(create_job(plain)) == "completed"
    xr.testing.assert_identical(xr.open_zarr(a.zarr_path).t2m.load(), xr.open_zarr(plain.zarr_path).t2m.load())
    rg, want = expected(fake_edh, area)
    ds = xr.open_zarr(b.zarr_path)
    np.testing.assert_allclose(ds.t2m.values, want[sel], atol=2e-5)
    np.testing.assert_array_equal(ds.latitude, rg.lat)
    np.testing.assert_array_equal(ds.longitude, rg.lon)
    assert np.all(np.diff(ds.longitude) > 0)
    assert ds.t2m.attrs["cell_methods"] == "area: mean" and "conservative" in ds.attrs["regridding"]
    assert "regridding" not in xr.open_zarr(a.zarr_path).attrs


def test_box_cells_at_the_edge_are_complete(home, fake_edh):
    """A new cell centred in the box needs source cells outside it."""
    rg, _ = expected(fake_edh, BOX)
    assert rg.lat.tolist() == [36, 18, 0, -18, -36] and rg.lon.tolist() == [-54, -36, -18, 0, 18, 36, 54]


def test_regridded_only(home, fake_edh):
    s = spec(fake_edh, home, "regridded", variables=["t2m", "t", "lsm"], levels=[850, 500],
             time=TimeSpec("2019-11-12", "2019-11-28", "day", stats={"t2m": ["mean", "max"]}),
             output=OutputSpec(directory=str(home / "out"), name="o", keepbits=None, keep_icechunk=False))
    assert run_foreground(create_job(s)) == "completed"
    assert sorted(p.name for p in (home / "out").iterdir()) == ["o.zarr"]
    ds = xr.open_zarr(s.zarr_path)
    _, t2m = expected(fake_edh, AreaSpec("global"))
    _, lsm = expected(fake_edh, AreaSpec("global"), "lsm")
    rg, t = expected(fake_edh, AreaSpec("global"), "t")
    assert ds.t2m_max.shape == (17, *rg.shape)
    day = times(fake_edh).floor("D")
    for k, d in enumerate(pd.date_range("2019-11-12", "2019-11-28")):
        m = day == d
        np.testing.assert_allclose(ds.t2m_mean[k], t2m[m].mean(0), atol=2e-5)
        np.testing.assert_allclose(ds.t2m_max[k], t2m[m].max(0), atol=2e-5)  # the highest area mean
        np.testing.assert_allclose(ds.t[k], t[m][:, [1, 2]].mean(0), atol=2e-5)
    np.testing.assert_allclose(ds.lsm, lsm, atol=2e-6)
    assert ds.t2m_max.attrs["cell_methods"].startswith("area: mean valid_time: maximum")


def test_memory_limit_does_not_change_the_result(home, fake_edh):
    """Small groups of tiles: each new cell is put together from several of them."""
    s = spec(fake_edh, home)
    s.download.memory_gb = 1e-4
    ds_plan = load_dataset(fake_edh.url, "test-key")
    assert max(len(vp.groups) for vp in Plan(s, ds_plan).vars) > 4
    assert run_foreground(create_job(s)) == "completed"
    sel = np.where((times(fake_edh) >= "2019-11-10") & (times(fake_edh) < "2019-12-01"))[0]
    np.testing.assert_allclose(xr.open_zarr(s.stores()[1].zarr_path).t2m, expected(fake_edh, s.area)[1][sel], atol=2e-5)


def test_resume_finishes_both_stores(home, fake_edh, monkeypatch):
    s = spec(fake_edh, home, output=OutputSpec(directory=str(home / "out"), name="o", keepbits=None,
                                               keep_icechunk=False))
    job = create_job(s)
    real, calls = store.export_zarr, []

    def crash_on_second(repo, out, **kw):
        calls.append(out.name)
        if len(calls) == 2:
            raise OSError("disk unplugged")
        return real(repo, out, **kw)

    monkeypatch.setattr(store, "export_zarr", crash_on_second)
    assert run_foreground(job) == "failed"
    first = len(fake_edh.requests)
    assert run_foreground(job) == "completed"
    assert calls == ["o.zarr", "o_18deg.zarr", "o_18deg.zarr"]  # the finished one is left alone
    assert not [p for p in fake_edh.requests[first:] if "/c/" in p and "/t2m/" in p]
    assert sorted(p.name for p in (home / "out").iterdir()) == ["o.zarr", "o_18deg.zarr"]
    delete(job, outputs=True)
    assert not list((home / "out").iterdir())


def test_combined_job_saves_both_grids(home, fake_edh):
    part = dict(dataset_url=fake_edh.url)
    s = spec(fake_edh, home, parts=[PartSpec("fake", variables=["t2m"], **part),
                                    PartSpec("fake", variables=["t"], levels=[500], **part)])
    assert run_foreground(create_job(s)) == "completed"
    a, b = (xr.open_zarr(x.zarr_path) for x in s.stores())
    assert set(a.data_vars) == set(b.data_vars) == {"t2m", "t"}
    sel = np.where((times(fake_edh) >= "2019-11-10") & (times(fake_edh) < "2019-12-01"))[0]
    np.testing.assert_allclose(b.t, expected(fake_edh, s.area, "t")[1][sel][:, [2]], atol=2e-5)


def test_regridded_store_can_be_extended(home, fake_edh):
    s = spec(fake_edh, home, time=TimeSpec("2019-11-10", "2019-11-19", "none"))
    assert run_foreground(create_job(s)) == "completed"
    copy = s.stores()[1]
    # the store's own record of its settings is enough to extend it
    meta = zarr.open_group(store.open_repo(copy.icechunk_path).readonly_session("main").store, mode="r").attrs["edh_job"]
    e = JobSpec.from_dict(meta)
    assert e.regrid.save == "regridded"
    e.time = TimeSpec("2019-11-20", "2019-11-30", "none")
    e.output.target_mode, e.output.target_store = "extend", str(copy.icechunk_path)
    assert run_foreground(create_job(e)) == "completed"
    sel = np.where((times(fake_edh) >= "2019-11-10") & (times(fake_edh) < "2019-12-01"))[0]
    np.testing.assert_allclose(xr.open_zarr(copy.zarr_path).t2m, expected(fake_edh, s.area)[1][sel], atol=2e-5)
    e.regrid.save = "both"
    with pytest.raises(PlanError, match="one store"):
        Plan(e, load_dataset(fake_edh.url, "test-key"))


@pytest.mark.parametrize("kw, why", [
    (dict(area=AreaSpec("points", points=[Point("a", 46, 11)])), "points cannot be regridded"),
    (dict(step=1.5), "only makes a grid coarser"),
    (dict(step=7.0), "not available"),
    (dict(regrid=RegridSpec("regridded", 18.0, 30)), "between 0 and 100%"),
    (dict(area=AreaSpec("bbox", west=1, east=3, south=1, north=3)), "no complete"),
])
def test_refused(home, fake_edh, kw, why):
    with pytest.raises(PlanError, match=why):
        Plan(spec(fake_edh, home, "regridded", **kw), load_dataset(fake_edh.url, "test-key"))


def test_old_jobs_are_not_regridded():
    d = JobSpec().to_dict()
    d.pop("regrid")
    assert JobSpec.from_dict(d).regrid == RegridSpec("original", 1.5)


def test_service_refuses_a_taken_name(home, fake_edh):
    s = spec(fake_edh, home)
    s.stores()[1].zarr_path.mkdir(parents=True)
    with pytest.raises(ValueError, match="o_18deg already exists"):
        service.job_start(s.to_dict())


def test_the_explanation_follows_the_settings():
    from xml.etree import ElementTree

    from skysqueezer.gui.regrid_help import figures

    def html(step, min_valid):
        return "".join(f.html() for f in figures(step, min_valid))

    s = JobSpec(regrid=RegridSpec("both", 1.5))
    text = html(1.5, 45)
    assert "121 × 240" in text and "You set 45%" in text
    assert f"<code>{s.stores()[1].output.name.removeprefix(s.output.name)}</code>" in text  # the name jobs really use
    assert [html(1.5, v).count(">NaN<") for v in (0, 30, 60, 100)] == [0, 2, 3, 4]  # of 100, 75, 50, 25 and 10% of data
    assert "any data at all" in html(2.5, 0)
    for step in (0.5, 1.0, 1.5, 2.5, 5.0):  # the spacings offered
        for f in figures(step, 30):
            ElementTree.fromstring(f.drawing)  # well formed

