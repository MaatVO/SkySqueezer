"""What a public release meets: odd boxes, damaged files, folders removed mid-run, other people's data in the way,
forms left half filled."""

import os
import sys
import threading
import time

import icechunk as ic
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from skysqueezer import catalog, cli, engine, keys, launcher, quota, runner, service, sshconfig, store
from skysqueezer.gui.app import box_edge, continue_from, parse_points
from skysqueezer.gui.auth import TokenMiddleware
from skysqueezer.job import AreaSpec, DownloadSpec, JobSpec, OutputSpec, Point, TimeSpec
from skysqueezer.runner import create_job, run_foreground, status

T0 = pd.Timestamp("1940-01-01") + pd.Timedelta(hours=700000)


def spec(srv, home, **kw):
    kw.setdefault("variables", ["t2m"])
    kw.setdefault("time", TimeSpec("2019-11-12", "2019-12-05"))
    return JobSpec(dataset="x", dataset_url=srv.url, area=kw.pop("area", AreaSpec("global")),
                   output=OutputSpec(directory=str(home / "out"), name="o", keepbits=None),
                   download=DownloadSpec(key="test", min_free_gb=0.01, **kw.pop("download", {})), **kw)


def finish(s):
    job = create_job(s)
    assert run_foreground(job) == "completed", status(job)["error"]
    return job


def check(srv, s):
    ds = xr.open_zarr(s.zarr_path)
    t = ((pd.DatetimeIndex(ds.valid_time.values) - T0) / pd.Timedelta(hours=1)).astype(int)
    i = [int(np.argmin(abs(srv.lat - v))) for v in ds.latitude.values]
    j = [int(np.argmin(abs((srv.lon - v + 180) % 360 - 180))) for v in ds.longitude.values]
    np.testing.assert_array_equal(ds.t2m.values, srv.data["t2m"][t][:, i][:, :, j])
    return ds


def command(monkeypatch, *args):
    """Exit code of ``sks-dl args``."""
    monkeypatch.setattr(sys, "argv", ["sks-dl", *args])
    try:
        return cli.main() or 0
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else int(e.code is not None)


# ---------------------------------------------------------------- data

@pytest.mark.parametrize("convention", ["-180..180", "0..360"])
def test_a_box_ending_at_180_holds_that_meridian(home, fake_edh, convention):
    s = spec(fake_edh, home, area=AreaSpec("bbox", west=90, east=180, south=-9, north=9, lon_convention=convention))
    finish(s)
    lon = check(fake_edh, s).longitude.values
    assert np.isclose(abs(lon), 180).any() and (np.diff(lon) > 0).all()


def test_local_times_say_so(home, fake_edh):
    s = spec(fake_edh, home, time=TimeSpec("2019-11-12", "2019-11-12", tz_offset=5))
    finish(s)
    assert "UTC" in xr.open_zarr(s.zarr_path).valid_time.attrs["comment"]


def test_repeated_names_count_once(home, fake_edh):
    s = spec(fake_edh, home, variables=["t2m", "t2m"],
             time=TimeSpec("2019-11-12", "2019-11-13", "day", stats={"t2m": ["mean", "mean"]}))
    finish(s)
    assert list(xr.open_zarr(s.zarr_path).data_vars) == ["t2m"]


def test_nan_in_a_job_file_is_refused(home, fake_edh):
    with pytest.raises(ValueError, match="lon must be a number"):
        create_job(spec(fake_edh, home, area=AreaSpec("points", points=[Point("x", 0, float("nan"))])))
        JobSpec.from_dict(spec(fake_edh, home, area=AreaSpec("points", points=[Point("x", 0, float("nan"))])).to_dict())


@pytest.mark.parametrize("area", [AreaSpec("points", points=[Point("x", 95, 0)]),
                                  AreaSpec("bbox", west=0, east=10, south=10, north=0)])
def test_impossible_areas_are_refused(home, fake_edh, area):
    job = create_job(spec(fake_edh, home, area=area))
    assert run_foreground(job) == "failed" and "Traceback" not in status(job)["error"]
    assert not list((home / "out").glob("o.*"))


# ---------------------------------------------------------------- jobs

@pytest.mark.parametrize("when", ["early", "late"])
def test_temporary_files_that_vanish_never_become_missing_values(home, fake_edh, monkeypatch, when):
    """The spool removed under a running job (a clean-up, a disk gone): the job fails, and a resume is right."""
    real, n = engine.Engine._process_unit, []

    def f(self, u, pool):
        n.append(u)
        if len(n) == (1 if when == "early" else 2):
            self.spool_dir().rename(home / "gone")
        return real(self, u, pool)

    s = spec(fake_edh, home)
    job = create_job(s)
    with monkeypatch.context() as m:
        m.setattr(engine.Engine, "_process_unit", f)
        assert run_foreground(job) == "failed"
    assert "disappeared" in status(job)["error"]
    assert run_foreground(job) == "completed", status(job)["error"]
    check(fake_edh, s)


def test_a_background_task_that_dies_stops_the_job(home, fake_edh, monkeypatch):
    def broken(*a):
        raise OSError("disk gone")

    job = create_job(spec(fake_edh, home))
    with monkeypatch.context() as m:
        m.setattr(engine.shutil, "disk_usage", broken)
        assert run_foreground(job) == "failed"
    assert "disk gone" in status(job)["error"]


def test_a_tiny_temporary_space_limit_does_not_hang(home, fake_edh):
    s = spec(fake_edh, home, download=dict(max_spool_gb=1e-9))
    finish(s)
    check(fake_edh, s)


def test_a_folder_that_is_not_ours_is_never_replaced(home, fake_edh):
    s = spec(fake_edh, home)
    s.zarr_path.mkdir(parents=True)
    (s.zarr_path / "thesis.txt").write_text("x")
    assert run_foreground(create_job(s)) == "failed"
    assert (s.zarr_path / "thesis.txt").read_text() == "x"


def test_a_store_cut_short_while_being_created_resumes(home, fake_edh, monkeypatch):
    def die(*a, **k):
        raise RuntimeError("killed")

    s = spec(fake_edh, home)
    job = create_job(s)
    with monkeypatch.context() as m:
        m.setattr(store, "_write_layout", die)
        assert run_foreground(job) == "failed"
    assert run_foreground(job) == "completed", status(job)["error"]
    check(fake_edh, s)


def test_a_store_begun_with_other_statistics_is_not_continued(home, fake_edh, monkeypatch):
    """As when a newer version changes a default: means and maxima never share an array."""
    s = spec(fake_edh, home, time=TimeSpec("2019-11-12", "2019-12-05", "day"))
    job = create_job(s)
    real = engine.Engine._process_unit

    def f(self, u, pool):
        real(self, u, pool)
        self.request_stop("pause")

    with monkeypatch.context() as m:
        m.setattr(engine.Engine, "_process_unit", f)
        assert run_foreground(job) == "paused"
    with monkeypatch.context() as m:
        m.setattr(catalog.Variable, "default_stat", lambda self: "max")
        assert run_foreground(job) == "failed"
    assert "another version" in status(job)["error"]
    assert run_foreground(job) == "completed"


def test_two_jobs_with_one_name_started_together(home, fake_edh, monkeypatch):
    """The second finds the store of the first when it gives its own the name: refused, and the first is untouched."""
    s = spec(fake_edh, home)
    second = create_job(s)
    time.sleep(1.1)  # another job id
    real, first = store._create_repo, []

    def slow(path, plan, job_id):
        if not first:
            first.append(create_job(s))
            assert run_foreground(first[0]) == "completed"
        return real(path, plan, job_id)

    with monkeypatch.context() as m:
        m.setattr(store, "_create_repo", slow)
        assert run_foreground(second) == "failed"
    assert "belongs to another job" in status(second)["error"]
    assert not list((home / "out").glob(".*creating"))
    runner.delete(second, outputs=True)
    check(fake_edh, s)


def test_an_empty_repository_is_explained(home, fake_edh):
    """What older versions left when they were killed while creating a store."""
    s = spec(fake_edh, home)
    s.icechunk_path.parent.mkdir(parents=True)
    ic.Repository.create(ic.local_filesystem_storage(str(s.icechunk_path)))
    job = create_job(s)
    assert run_foreground(job) == "failed" and "delete that folder" in status(job)["error"]


@pytest.mark.parametrize("text", ["", "{", "[]", "null"])
def test_a_damaged_state_file_does_not_hide_the_jobs(home, fake_edh, monkeypatch, text, capsys):
    job = create_job(spec(fake_edh, home))
    (job / "state.json").write_text(text)
    assert command(monkeypatch, "jobs") == 0
    assert job.name in capsys.readouterr().out


def test_an_unfinished_job_is_not_exported(home, fake_edh, monkeypatch):
    s = spec(fake_edh, home)
    job = create_job(s)
    real = engine.Engine._process_unit

    def f(self, u, pool):
        real(self, u, pool)
        self.request_stop("pause")

    with monkeypatch.context() as m:
        m.setattr(engine.Engine, "_process_unit", f)
        assert run_foreground(job) == "paused"
    assert command(monkeypatch, "export", job.name) != 0
    assert not s.zarr_path.exists()


def test_looking_at_a_job_never_keeps_its_worker_from_starting(home, fake_edh):
    """The web page asks for the status all the time, which takes the worker's lock for an instant."""
    job = create_job(spec(fake_edh, home))
    end = threading.Event()

    def look():
        while not end.is_set():
            runner.run_lock_held(job)

    lookers = [threading.Thread(target=look) for _ in range(3)]
    for t in lookers:
        t.start()
    try:
        for _ in range(200):
            fd = runner.hold_run_lock(job)
            assert fd is not None
            assert runner.run_lock_held(job)
            os.close(fd)
    finally:
        end.set()
        for t in lookers:
            t.join()


def test_request_counts_survive_a_full_disk(home, monkeypatch):
    quota.add("abc", 1000)
    quota.calibrate("abc", 400_000)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(quota, "write_json_atomic", full)
        with pytest.raises(OSError, match="No space"):
            quota.add("abc", 50)
    assert quota.used("abc") == 400_000


# ---------------------------------------------------------------- command line

def test_command_line_mistakes_get_one_line(home, monkeypatch, capsys):
    (home / "bad.json").write_text('{"spec": {"dataset": "x", "variables": "2m_temperature"}}')
    (home / "cut.json").write_text('{"spec": {"data')

    def no_terminal(*a):
        raise EOFError

    monkeypatch.setattr(cli.getpass, "getpass", no_terminal)
    for args in (("status", "nope"), ("run", str(home / "bad.json")), ("run", str(home / "none.json")),
                 ("run", str(home / "cut.json")), ("keys", "calibrate", "test", "-5"), ("keys", "add", "new", "--no-check"),
                 ("keys", "remove", "nope"), ("serve", "--port", "99999")):
        assert command(monkeypatch, *args) != 0, args
        assert "Traceback" not in capsys.readouterr().err, args
    with pytest.raises(ValueError, match="not a valid JSON"):
        JobSpec.load(home / "cut.json")
    assert [k.name for k in keys.list_keys()] == ["test"]


def test_connect_without_ssh(monkeypatch, capsys):
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    assert launcher.connect("server") == 1 and "ssh" in capsys.readouterr().out


def test_ssh_config_with_equals_signs(tmp_path):
    p = tmp_path / "config"
    p.write_text("Host = h\n  HostName = a.example\n  Port=23\n  ProxyCommand nc -x a=b %h\n")
    assert list(sshconfig._lines(p)) == [("host", ["h"]), ("hostname", ["a.example"]), ("port", ["23"]),
                                         ("proxycommand", ["nc", "-x", "a=b", "%h"])]


# ---------------------------------------------------------------- web app

def test_a_job_file_with_wrong_types_is_refused():
    for bad in ({"variables": "2m_temperature"}, {"time": []}, {"area": {"west": "x"}}, {"download": {"connections": {}}}):
        with pytest.raises(ValueError, match="must be|job file"):
            JobSpec.parse({"spec": {"dataset": "x", **bad}})


def test_points_must_be_numbers():
    assert [(p.name, p.lat, p.lon) for p in parse_points("a, 1, 2\n# no\n3;4")] == [("a", 1, 2), ("p3", 3, 4)]
    for bad in ("x,0,nan", "x,inf,0", "x,a,b", "1"):
        with pytest.raises(ValueError, match="line 1"):
            parse_points(bad)


def test_an_empty_box_field_is_not_zero():
    f = {"mode": "bbox", "west": 10.3, "east": None, "south": 0, "north": ""}
    assert box_edge(f, "west") == 10.3 and box_edge(f, "south") == 0
    for side in ("east", "north"):
        with pytest.raises(ValueError, match=side):
            box_edge(f, side)
    assert box_edge({**f, "mode": "global"}, "east") == 0


@pytest.mark.parametrize("name", ["", " ", "..", "a/b", "a\\b", " a"])
def test_output_names(name):
    with pytest.raises(ValueError, match="name"):
        OutputSpec(name=name).check()
    OutputSpec(name="era5 v1.2").check()


def test_a_file_as_output_directory(home, fake_edh):
    (home / "f").write_text("x")
    s = spec(fake_edh, home)
    s.output.directory = str(home / "f" / "sub")
    with pytest.raises(ValueError, match="is a file"):
        service.job_start(s.to_dict())
    assert runner.list_jobs() == []


def test_the_period_follows_the_store():
    ext = {"next_start": "2020-01-04T00:00:00", "prev_end": "2019-12-31T23:00:00"}
    f = {"start": "2020-01-04", "end": "2020-01-31", "extend_direction": "forward"}
    assert continue_from(ext, f) == {"start": "2020-01-04", "start_hour": 0}
    f["extend_direction"] = "backward"
    assert continue_from(ext, f) == {"end": "2019-12-31", "end_hour": 23, "start": "2019-12-31", "start_hour": 0}
    assert continue_from(ext, {**f, "start": "2019-12-01"}) == {"end": "2019-12-31", "end_hour": 23}
    assert continue_from(ext, {"start": "2019-01-01", "end": "2019-01-02"}) == {
        "start": "2020-01-04", "start_hour": 0, "end": "2020-01-04", "end_hour": 23}


def test_the_token_guards_pages_and_websockets():
    async def ws(socket):
        await socket.accept()
        await socket.send_text("hello")
        await socket.close()

    app = Starlette(routes=[Route("/", lambda r: PlainTextResponse("page")), WebSocketRoute("/_nicegui_ws/x", ws)])
    app.add_middleware(TokenMiddleware, token="secret")
    c = TestClient(app, base_url="http://localhost:8765")
    assert c.get("/").status_code == 401 and c.get("/?token=no").status_code == 401
    assert c.get("/?token=%C3%A9").status_code == 401
    assert c.get("/", headers={"cookie": b"edh_token_8765=\xc3\xa9"}).status_code == 401
    with pytest.raises(WebSocketDisconnect), c.websocket_connect("ws://localhost:8765/_nicegui_ws/x"):
        pass
    assert c.get("/?token=secret").text == "page"
    with c.websocket_connect("ws://localhost:8765/_nicegui_ws/x") as s:
        assert s.receive_text() == "hello"
