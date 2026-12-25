"""Size estimates from a sample: which chunks are sampled, how they stand for the rest, and the store's real size."""

import asyncio

import numpy as np
import pytest
from test_engine import spec
from test_icechunk_layout import main_group

from skysqueezer import catalog, chunking, keys, landmask, runner, sample
from skysqueezer.http import RequestCounter
from skysqueezer.job import AreaSpec, OutputSpec, TimeSpec
from skysqueezer.planner import Plan


def plan_of(fake, home, **kw):
    ds = catalog.load_dataset(fake.url, "test-key")
    return Plan(spec(fake, home / "out", **kw), ds)


def test_landmask():
    m = landmask.mask()
    assert m.shape == (721, 1440) and 0.25 < m.mean() < 0.40  # a third of the cells of a lat/lon grid
    land = landmask.on_grid([45.4, 0.0, -80.0, 52.5, 36.0], [11.9, -30.0, 0.0, 13.4, -40.0]).diagonal()
    assert land.tolist() == [True, False, True, True, False]  # Padua, mid-Atlantic, Antarctica, Berlin, Azores sea


def test_pick_spreads_over_space_time_and_variables(home, fake_edh):
    p = plan_of(fake_edh, home, variables=["t2m", "tp", "lsm"], time=TimeSpec("2019-11-09", "2019-12-30", "none"))
    picks = sample.pick(p, 15)
    assert picks == sample.pick(p, 15) and len(picks) == len(set(picks)) == 15  # deterministic, no repeats
    assert all(c in p.chunk_last_unit for c in picks)  # only chunks the job needs
    by = {v: [c for c in picks if c[0] == v] for v in ("t2m", "tp", "lsm")}
    assert len(by["lsm"]) == 1 and len(by["t2m"]) == len(by["tp"]) == 7  # a static field needs one
    for v in ("t2m", "tp"):
        assert len({c[4] for c in by[v]}) >= 3 and len({c[5] for c in by[v]}) >= 3 and len({c[2] for c in by[v]}) >= 3
    assert {c[4:] for c in by["t2m"]} != {c[4:] for c in by["tp"]}  # each variable on its own places
    assert picks[0][0] != picks[1][0]  # the first (sequential) requests are not all one variable
    assert len(sample.pick(p, 500)) == p.n_requests  # never more than the job has


def _rec(c, b, missing=False):
    return {"var": c[0], "t": c[2], "l": c[3], "ty": c[4], "tx": c[5], "bytes": b, "missing": missing,
            "nan_land": None, "nan_sea": None, "land_cells": None, "sea_cells": None}


def test_ratio_estimate_weights_padding_and_counts_missing_chunks(home, fake_edh):
    p = plan_of(fake_edh, home, time=TimeSpec("2019-11-09", "2019-12-30", "none"))
    vp = p.vars[0]
    # bytes proportional to the cells a chunk really holds: the estimate is exact from any few chunks,
    # including the last row of tiles (21 rows in tiles of 6: 3 real rows) and the dataset's last time chunk
    per_cell = 0.7
    truth = sum(per_cell * sample._x_chunk(p, vp, c[2], c[4], c[5], "cells") for c in p.chunk_last_unit)
    picks = sample.pick(p, 8)
    recs = [_rec(c, per_cell * sample._x_chunk(p, vp, c[2], c[4], c[5], "cells")) for c in picks]
    assert any(c[4] == 3 for c in picks)  # an edge tile is among them
    res = {"dataset": p.ds.url, "chunks": recs, "single_bps": 1e6}
    est = sample.estimate(p, res, 4, 0.2)
    assert est["download"] == pytest.approx(truth, rel=1e-9) and est["download_measured"]
    assert est["download_err"] == pytest.approx(0, abs=1e-9)  # no spread around the fit
    # a chunk the server does not have weighs 0 bytes, it is not left out
    recs[0] = _rec(picks[0], 0, missing=True)
    low = sample.estimate(p, {**res, "chunks": recs}, 4, 0.2)
    assert low["download"] < truth and low["download_err"] > 0
    # an older sample (mean bytes per chunk) still works
    old = sample.estimate(p, {"dataset": p.ds.url, "bytes_per_chunk": {"t2m": 1000.0}}, 4, 0.2)
    assert old["download"] == 1000.0 * p.n_requests and old["download_err"] is None


def test_without_sample_the_padding_is_not_counted(home, fake_edh):
    p = plan_of(fake_edh, home, time=TimeSpec("2019-11-09", "2019-12-30", "none"))
    vp = p.vars[0]
    full = p.n_requests * np.prod(vp.var.chunks) * 4 * 0.165
    est = sample.estimate(p, None, 4, 0.2)
    assert not est["download_measured"] and est["download_err"] is None
    assert est["download"] < full  # the last row of tiles holds 3 rows of 6
    assert est["download"] == pytest.approx(full * sample._x_total(p, vp, "cells") / (p.n_requests * np.prod(vp.var.chunks)))


def test_kind_follows_where_the_sample_is_empty():
    def r(nl, ns):
        return {"land_cells": 100, "sea_cells": 100, "nan_land": nl, "nan_sea": ns}
    assert sample._kind([r(0, 1), r(0, 0.9)], True) == "land"  # empty on the sea: a land-only field (ERA5-Land)
    assert sample._kind([r(1, 0), r(0.8, 0)], True) == "sea"  # empty on land: waves, sea surface temperature
    assert sample._kind([r(0, 0.01)], True) == "cells"  # (almost) no empty cells
    assert sample._kind([r(0.5, 0.5)], True) == "cells"  # empty, but not by land or sea
    assert sample._kind([r(0, 1)], False) == "cells"  # no mask for this grid


def test_ratio_fit():
    y, x = np.array([2.0, 4.0, 6.0]), np.array([1.0, 2.0, 3.0])
    assert sample._ratio_fit(y, x, 10.0, 100) == (20.0, 0.0)
    t, se = sample._ratio_fit(np.array([1.0, 3.0]), np.array([1.0, 1.0]), 10.0, 100)
    assert t == 20.0 and se > 0
    assert sample._ratio_fit(np.array([1.0, 3.0]), np.array([1.0, 1.0]), 10.0, 2)[1] == 0  # all chunks seen
    assert sample._ratio_fit(np.array([5.0]), np.array([1.0]), 10.0, 100) == (50.0, 50.0)  # one chunk: no spread


def test_sample_measures_with_error_bars_and_keeps_every_chunk(home, fake_edh):
    p = plan_of(fake_edh, home, variables=["t2m", "tp"], time=TimeSpec("2019-11-09", "2019-12-30", "day"))
    key = keys.get_key("test")
    r = asyncio.run(sample.run(p, key.secret, RequestCounter(key.fingerprint), n=10))
    assert r["requests"] == 10 and len(r["chunks"]) == 10 and r["missing"] == 0
    assert all(c["land_cells"] is not None for c in r["chunks"])  # the fake grid is a lat/lon grid
    est = sample.estimate(p, sample.last_result(p.ds.url), 4, chunking.compression_ratio(p))
    assert est["download_measured"] and est["zarr_measured"]
    assert est["download_err"] is not None and est["zarr_err"] is not None
    assert 0 < est["zarr"] <= est["raw"]
    # the Zarr size follows the area offline: a smaller box, a smaller store, from the same sample
    small = plan_of(fake_edh, home, variables=["t2m", "tp"], time=TimeSpec("2019-11-09", "2019-12-30", "day"),
                    area=AreaSpec("bbox", west=0, east=40, south=0, north=40))
    est2 = sample.estimate(small, sample.last_result(p.ds.url), 4, chunking.compression_ratio(small))
    assert est2["zarr_measured"] and est2["zarr"] < est["zarr"]


def test_units_rewrite_chunks(home, fake_edh):
    # source time chunks start at 16:00 (every 240 hours): a period from midnight makes the first unit short
    two = plan_of(fake_edh, home, time=TimeSpec("2019-11-10", "2019-11-25", "none"))
    assert len(two.units) == 2 and not chunking.units_rewrite_chunks(two)  # the short unit is the longest here
    three = plan_of(fake_edh, home, time=TimeSpec("2019-11-10", "2019-12-05", "none"))
    assert len(three.units) == 3 and chunking.units_rewrite_chunks(three)
    aligned = plan_of(fake_edh, home, time=TimeSpec("2019-11-08", "2019-12-05", "none", start_hour=16))
    assert not chunking.units_rewrite_chunks(aligned)
    o = OutputSpec(keep_icechunk=True, export_zarr=True)
    assert chunking.disk_need(o, 100, False, rewrite=True)["peak"] == 200  # both versions until pruned


def test_rewritten_chunks_are_pruned(home, fake_edh):
    s = spec(fake_edh, home / "out", time=TimeSpec("2019-11-10", "2019-12-05", "none"),
             output=OutputSpec(directory=str(home / "out"), name="rw", keepbits=None, chunk_layout="auto",
                               keep_icechunk=True, export_zarr=False))
    assert runner.run_foreground(runner.create_job(s)) == "completed"
    repo, g = main_group(s)
    assert not any(x.message.startswith("unit ") for x in repo.ancestry(branch="main"))  # old versions freed
    assert np.isfinite(g["t2m"][:]).all()


def test_the_explanation_matches_the_estimates():
    from types import SimpleNamespace as NS
    from xml.etree import ElementTree

    from skysqueezer import chunking, planner, sample
    from skysqueezer.gui import summary_help as h
    from skysqueezer.job import OutputSpec

    def ratio(freq):
        return chunking.compression_ratio(NS(spec=NS(output=OutputSpec(), time=NS(freq=freq)), ds=NS()))

    assert (h.DOWNLOAD, h.HOURLY, h.DAILY) == (planner.DEFAULT_COMPRESSION, ratio("none"), ratio("day"))
    assert h.SAMPLED == sample.DEFAULT_REQUESTS
    for source in ("edh", "cds"):
        figs = [f for _, fs in h.sections(source, {"summary": {"requests": 1234}}) for f in fs]
        assert any("1,234 requests" in f.caption for f in figs)
        assert h.sections(source)  # before there is a plan
        for f in figs:
            ElementTree.fromstring(f.drawing)  # well formed
