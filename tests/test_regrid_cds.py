"""Climate Data Store jobs that save the regridded grid."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from skysqueezer import runner, service
from skysqueezer.job import AreaSpec, JobSpec, RegridSpec
from skysqueezer.planner import make_regridder
from skysqueezer.runner import create_job, run_foreground

from fake_cds import value
from test_cds_engine import fast, spec  # noqa: F401 - fast is a fixture

BOX = AreaSpec(mode="bbox", west=6, south=42, east=15, north=48)


def expected(area, t, step=1.5):
    lat, lon = np.linspace(90, -90, 721), np.arange(1440) * 0.25
    rg = make_regridder(JobSpec(area=area, regrid=RegridSpec("regridded", step)), lat, lon)
    return rg, rg.apply(value(167, t, *np.meshgrid(lat, lon, indexing="ij")).astype("f4"))


def test_box_saved_on_both_grids(home, fast):  # noqa: F811
    s = spec(home, variables=["2m_temperature"], end="2020-01-01", area=BOX)
    s.regrid = RegridSpec("both", 1.5)
    job = create_job(s)
    assert run_foreground(job) == "completed", runner.status(job).get("error")
    a, b = (xr.open_zarr(x.zarr_path) for x in s.stores())
    # the original is the box, without the margin asked for the new cells
    assert (a.latitude[0], a.latitude[-1], a.longitude[0], a.longitude[-1]) == (48, 42, 6, 15)
    t = pd.Timestamp(a.valid_time.values[5])
    np.testing.assert_allclose(a.t2m[5], value(167, t, *np.meshgrid(a.latitude, a.longitude, indexing="ij")), atol=1e-3)
    rg, want = expected(BOX, t)
    assert b.latitude.values.tolist() == [48, 46.5, 45, 43.5, 42] and b.longitude[-1] == 15
    np.testing.assert_allclose(b.t2m[5], want, atol=1e-3)
    assert fast.submissions == 1


def test_regridded_only_with_statistics(home, fast):  # noqa: F811
    s = spec(home, variables=["2m_temperature"], end="2020-01-02", area=BOX, time={"freq": "day"})
    s.time.stats = {"2m_temperature": ["max"]}
    s.regrid = RegridSpec("regridded", 1.5)
    assert run_foreground(create_job(s)) == "completed"
    ds = xr.open_zarr(s.zarr_path)
    assert ds.t2m.shape == (2, 5, 7)
    np.testing.assert_allclose(ds.t2m[1], expected(BOX, pd.Timestamp("2020-01-02 23:00"))[1], atol=1e-3)


def test_projected_grid_is_refused_before_any_request(home, fast):  # noqa: F811
    s = spec(home, dataset="reanalysis-cerra-single-levels", variables=["2m_temperature"], end="2020-01-01", area=BOX,
             options={"level_type": "surface_or_atmosphere", "data_type": ["reanalysis"], "product_type": "analysis"})
    s.regrid = RegridSpec("both", 1.5)
    assert "rectangular" in service.plan(s.to_dict(), 8, False)["error"]
    assert run_foreground(create_job(s)) == "failed" and fast.submissions == 0


def test_plan_describes_both_stores(home, fast):  # noqa: F811
    s = spec(home, variables=["2m_temperature"], end="2020-01-01", area=BOX)
    one = service.plan(s.to_dict(), 8, False)
    s.regrid = RegridSpec("both", 1.5)
    both = service.plan(s.to_dict(), 8, False)
    assert "copy" not in one and both["copy"]["space"] == [5, 7] and both["copy"]["name"] == "c_1p5deg"
    assert both["disk"]["final"] > one["disk"]["final"]
    s.regrid.save = "regridded"
    lat = next(c for c in service.plan(s.to_dict(), 8, False)["struct"]["coords"] if c["name"] == "latitude")
    assert lat["shape"] == (5,)
