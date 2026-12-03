"""Conservative regridding: the weights (Jones 1999, as in WeatherBench 2)."""

import numpy as np
import pytest

from skysqueezer import regrid

LAT, LON = np.linspace(90, -90, 721), np.arange(1440) * 0.25  # ERA5


def era5(step=1.5):
    return regrid.Regridder(LAT, LON, *regrid.target_axes(step), step)


def area(lat, step):
    return regrid._sin(np.minimum(lat + step / 2, 90)) - regrid._sin(np.maximum(lat - step / 2, -90))


def lat_mean(fn, lat, step):
    """Exact area mean of fn(latitude) over each band."""
    x, w = np.polynomial.legendre.leggauss(32)
    lo, hi = np.radians(np.maximum(lat - step / 2, -90)), np.radians(np.minimum(lat + step / 2, 90))
    t = (lo + hi)[:, None] / 2 + (hi - lo)[:, None] / 2 * x
    return (fn(t) * np.cos(t) * w).sum(1) / (np.cos(t) * w).sum(1)


@pytest.mark.parametrize("step", regrid.STEPS)
def test_grid_and_weights(step):
    rg = era5(step)
    assert rg.shape == (round(180 / step) + 1, round(360 / step))
    assert rg.lat[0] == 90 and rg.lat[-1] == -90
    for w in (*rg.mean, *rg.nearest):
        np.testing.assert_allclose(w.sum(axis=1), 1, rtol=1e-6)
    assert len(rg.rows) == 721 and len(rg.cols) == 1440


def test_the_pole_row_counts():
    w = era5().mean[0][0]
    np.testing.assert_allclose(w[:4], [0.0278, 0.2222, 0.4444, 0.3056], atol=1e-4)
    assert not w[4:].any()


def test_totals_are_kept_and_values_bounded():
    rg = era5()
    a = np.random.default_rng(0).gamma(0.3, 2, (721, 1440)).astype("f4")
    b = rg.apply(a)
    before = (a.astype("f8") * area(LAT, 0.25)[:, None]).sum() * 0.25
    after = (b.astype("f8") * area(rg.lat, 1.5)[:, None]).sum() * 1.5
    assert after == pytest.approx(before, rel=1e-6)  # float32 data
    assert a.min() <= b.min() and b.max() <= a.max()
    np.testing.assert_allclose(rg.apply(np.full((721, 1440), 273.15, "f4")), 273.15, rtol=1e-6)


@pytest.mark.parametrize("fn, m, tol", [(lambda t: np.cos(t) ** 2, 2, 3e-5), (lambda t: np.sin(2 * t) ** 16, 16, 1e-3)])
def test_the_papers_fields(fn, m, tol):
    rg = era5()
    a = 2 + fn(np.radians(LAT))[:, None] * np.cos(m * np.radians(LON))
    half = np.radians(0.75)
    exact = 2 + lat_mean(fn, rg.lat, 1.5)[:, None] * np.cos(m * np.radians(rg.lon)) * np.sin(m * half) / (m * half)
    assert np.abs(rg.apply(a.astype("f4")) / exact - 1).max() < tol


def test_missing_values_are_left_out():
    rg = era5()
    a = np.full((721, 1440), 15.0, "f4")
    a[:, :720] = np.nan
    b = rg.apply(a)
    assert np.isnan(b[:, 1:120]).all()  # no valid source cell
    np.testing.assert_allclose(b[:, 120:], 15, rtol=1e-5)  # half covered or whole: the mean of what is there
    np.testing.assert_allclose(b[:, 0], 15, rtol=1e-5)  # across 0 degrees


@pytest.mark.parametrize("least, tenths, kept", [
    (0.3, 0, False), (0.3, 2, False), (0.3, 3, True), (0.3, 4, True), (0.3, 10, True),
    (0, 0, False), (0, 1, True), (1, 9, False), (1, 10, True)])
def test_minimum_valid_data(least, tenths, kept):
    lon = np.arange(720) * 0.5 + 0.25  # ten columns fill a 5 degree cell exactly
    rg = regrid.Regridder(np.linspace(90, -90, 361), lon, *regrid.target_axes(5.0), 5.0, least)
    a = np.full((361, 720), np.nan, "f4")
    a[:, np.flatnonzero(rg.mean[1][10])[:tenths]] = 7
    col = rg.apply(a)[:, 10]
    np.testing.assert_allclose(col, 7 if kept else np.nan, rtol=1e-5)


def test_codes_and_directions_take_the_nearest_cell():
    rg = era5()
    a = np.random.default_rng(0).integers(0, 8, (721, 1440)).astype("f4")
    np.testing.assert_array_equal(rg.apply(a, average=False), a[::6, ::6])
    assert not regrid.averages("slt", {}) and not regrid.averages("mwd", {"units": "Degree true"})
    assert regrid.averages("t2m", {"units": "K"}) and regrid.averages("lsm", {"units": "(0 - 1)"})


def test_order_of_the_source_does_not_matter():
    rg = era5()
    a = np.random.default_rng(0).standard_normal((721, 1440)).astype("f4")
    lon180 = (LON + 180) % 360 - 180
    o = np.argsort(lon180)
    other = regrid.Regridder(LAT[::-1], lon180[o], *regrid.target_axes(1.5), 1.5)
    np.testing.assert_allclose(other.apply(a[::-1][:, o]), rg.apply(a), atol=1e-5)


def test_regional_source_keeps_only_covered_cells():
    lat, lon = np.arange(60, 29.9, -0.25), np.arange(-20, 20.1, 0.25)  # across 0 degrees
    rg = regrid.Regridder(lat, lon, *regrid.target_axes(1.5), 1.5)
    assert rg.lat.max() == 58.5 and rg.lat.min() == 31.5
    east = np.sort((rg.lon + 180) % 360 - 180)
    assert east[0] == -18 and east[-1] == 18
    glob = era5()
    a = np.random.default_rng(0).standard_normal((721, 1440)).astype("f4")
    i, j = np.searchsorted(-LAT, -lat), np.round(lon % 360 / 0.25).astype(int)
    gi, gj = np.searchsorted(-glob.lat, -rg.lat), np.round(rg.lon / 1.5).astype(int)
    np.testing.assert_allclose(rg.apply(a[np.ix_(i, j)]), glob.apply(a)[np.ix_(gi, gj)], atol=1e-5)


def test_a_column_given_twice_counts_once():
    lon = np.arange(-180, 180.1, 0.25)
    rg = regrid.Regridder(LAT, lon, *regrid.target_axes(1.5), 1.5)
    assert rg.shape == (121, 240)
    np.testing.assert_allclose(rg.mean[1].sum(axis=1), 1, rtol=1e-6)


def test_parts_add_up_to_the_whole():
    rg = era5()
    a = np.random.default_rng(0).standard_normal((3, 721, 1440)).astype("f4")
    a[1, 100:200, 300:900] = np.nan
    parts = [(np.arange(r, min(r + 64, 721)), np.arange(c, c + 480)) for r in range(0, 721, 64) for c in (0, 480, 960)]
    acc = regrid.Accumulator(rg, [r for r, _ in parts], 30, (3,))
    out, got = np.full((3, *rg.shape), -9, "f4"), []
    for k, (r, c) in enumerate(parts):
        for rows, v in acc.add(k, rg.part(a[:, r[:, None], c], r, c)):
            out[:, rows] = v
            got.append(rows)
    assert len(got) == 5 and not acc.buf  # every block once, nothing left in memory
    np.testing.assert_allclose(out, rg.apply(a), atol=1e-5)
