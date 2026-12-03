"""Output on network storage: the mount guard of a job, and the sshfs logins."""

import threading
import time

import pytest

from skysqueezer import netstore, runner, service
from skysqueezer.gui.app import job_group, job_note, job_status_label
from skysqueezer.job import AreaSpec, DownloadSpec, JobSpec, OutputSpec, TimeSpec
from skysqueezer.runner import create_job, run_foreground
from skysqueezer.util import read_json, write_json_atomic


class Table:
    """A fake /proc/mounts."""

    def __init__(self, path):
        self.path = path
        self.set()

    def set(self, *rows):
        self.path.write_text("".join(f"{src} {point} {fs} rw 0 0\n" for src, point, fs in (("/dev/a", "/", "ext4"), *rows)))


@pytest.fixture
def table(tmp_path, monkeypatch):
    t = Table(tmp_path / "mounts")
    monkeypatch.setattr(netstore, "MOUNTS", t.path)
    monkeypatch.setattr(netstore, "RETRY", 0.2)
    return t


def spec(fake, out):
    return JobSpec(dataset="fake", dataset_url=fake.url, variables=["t2m"], time=TimeSpec("2019-11-12", "2019-12-20", "none"),
                   area=AreaSpec("bbox", west=-60, east=60, south=-40, north=50),
                   output=OutputSpec(directory=str(out), name="n"),
                   download=DownloadSpec(key="test", connections=4, min_free_gb=0))


def test_mount_of_takes_the_deepest_and_latest_mount(table, tmp_path):
    table.set(("nas:/a", "/mnt/my\\040nas", "fuse.sshfs"), ("systemd-1", "/mnt/b", "autofs"), ("//nas/b", "/mnt/b", "cifs"))
    assert netstore.mount_of("/mnt/my nas/x")["source"] == "nas:/a"
    assert netstore.mount_of("/mnt/b/x")["fs"] == "cifs"
    assert netstore.mount_of("/mnt/bb")["point"] == "/"
    assert [m["point"] for m in netstore.needed(["/mnt/b/x", "/mnt/b/y", "/home/x"])] == ["/mnt/b"]


def test_an_idle_automount_is_not_missing(table):
    need = [{"point": "/mnt/b", "fs": "cifs", "source": "//nas/b"}]
    table.set(("systemd-1", "/mnt/b", "autofs"))
    assert not netstore.missing(need)
    table.set()
    assert netstore.missing(need) == need


def test_a_job_waits_for_its_storage_and_continues(home, fake_edh, table):
    nas = home / "nas"
    nas.mkdir()
    table.set(("me@nas:/data", nas, "fuse.sshfs"))
    d = create_job(spec(fake_edh, nas / "out"))
    assert [m["point"] for m in runner.status(d)["storage"]] == [str(nas)]
    table.set()  # not mounted: nothing may be written there
    got = []
    t = threading.Thread(target=lambda: got.append(netstore_run(d)), daemon=True)
    t.start()
    wait_for(lambda: runner.status(d)["status"] == "waiting_storage")
    time.sleep(0.5)
    assert not (nas / "out").exists()
    assert runner.status(d)["alive"]
    table.set(("me@nas:/data", nas, "fuse.sshfs"))
    t.join(60)
    assert got == ["completed"]


def netstore_run(d):
    """run_foreground in a thread: Python sets signal handlers only in the main one."""
    import signal

    real, signal.signal = signal.signal, lambda *a: None
    try:
        return run_foreground(d)
    finally:
        signal.signal = real


def wait_for(cond, timeout=20):
    t = time.time()
    while not cond():
        assert time.time() - t < timeout, "timed out"
        time.sleep(0.05)


def test_storage_lost_during_the_download(home, fake_edh, table, monkeypatch):
    from skysqueezer.engine import Engine

    nas = home / "nas"
    nas.mkdir()
    row = ("me@nas:/data", nas, "fuse.sshfs")
    table.set(row)
    d = create_job(spec(fake_edh, nas / "out"))
    real, calls = Engine._open_repo, []

    def flaky(self):
        calls.append(1)
        if len(calls) < 3:
            raise OSError(107, "Transport endpoint is not connected")
        return real(self)

    monkeypatch.setattr(Engine, "_open_repo", flaky)
    assert run_foreground(d) == "completed"
    assert len(calls) == 3


def test_storage_unmounted_between_two_units(home, fake_edh, table, monkeypatch):
    """Committed units are kept, nothing is written while it is away, and the job finishes by itself."""
    from skysqueezer.engine import Engine

    nas = home / "nas"
    nas.mkdir()
    row = ("me@nas:/data", nas, "fuse.sshfs")
    table.set(row)
    s = spec(fake_edh, nas / "out")
    s.download.memory_gb = 0.5
    d = create_job(s)
    real, seen = Engine._process_unit, []

    def unit(self, u, pool):
        real(self, u, pool)
        seen.append(u.index)
        if len(seen) == 1:
            table.set()
            self.control_stop()
            threading.Timer(1.0, lambda: table.set(row)).start()

    monkeypatch.setattr(Engine, "_process_unit", unit)
    assert run_foreground(d) == "completed"
    st = runner.status(d)
    assert len(st["units_done"]) == len(set(st["units_done"])) == st["units_total"] >= 2
    assert len(seen) == len(set(seen))  # no unit processed twice
    assert "the storage is back" in (d / "log.txt").read_text()


def test_only_a_dead_sshfs_mount_is_replaced(home, table, monkeypatch):
    monkeypatch.setattr(netstore, "unsupported", lambda: None)
    monkeypatch.setattr(netstore, "_run", lambda *a, **k: pytest.fail("nothing may be unmounted"))
    table.set(("//nas/b", "/mnt/b", "cifs"))
    with pytest.raises(netstore.StorageError, match="something else mounted"):
        netstore.connect("nas", "me", 0, "/b", "x", point="/mnt/b")


def test_a_storage_that_keeps_failing_ends_the_job(home, fake_edh, table, monkeypatch):
    from skysqueezer.engine import Engine

    nas = home / "nas"
    nas.mkdir()
    table.set(("me@nas:/data", nas, "fuse.sshfs"))
    d = create_job(spec(fake_edh, nas / "out"))
    monkeypatch.setattr(runner, "STORAGE_TRIES", 2)
    monkeypatch.setattr(netstore, "RETRY", 0.01)

    def broken(self):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(Engine, "_open_repo", broken)
    assert run_foreground(d) == "failed"
    assert "Input/output error" in runner.status(d)["error"]


def test_other_errors_still_fail_at_once(home, fake_edh, table, monkeypatch):
    from skysqueezer.engine import Engine

    nas = home / "nas"
    nas.mkdir()
    table.set(("me@nas:/data", nas, "fuse.sshfs"))
    d = create_job(spec(fake_edh, nas / "out"))

    def broken(self):
        raise ValueError("bad plan")

    monkeypatch.setattr(Engine, "_open_repo", broken)
    assert run_foreground(d) == "failed"


@pytest.mark.parametrize(("action", "status"), [("pause", "paused"), ("cancel", "cancelled")])
def test_pause_and_cancel_while_waiting(home, fake_edh, table, action, status):
    nas = home / "nas"
    nas.mkdir()
    table.set(("me@nas:/data", nas, "fuse.sshfs"))
    d = create_job(spec(fake_edh, nas / "out"))
    table.set()
    got = []
    t = threading.Thread(target=lambda: got.append(netstore_run(d)), daemon=True)
    t.start()
    wait_for(lambda: runner.status(d)["status"] == "waiting_storage" and runner.status(d).get("pid"))
    runner.set_control(d, action=action)
    t.join(20)
    assert got == [status]
    assert runner.status(d)["status"] == status


def test_jobs_without_network_storage_are_not_guarded(home, fake_edh, table):
    d = create_job(spec(fake_edh, home / "out"))
    assert runner.status(d)["storage"] == []
    meta = read_json(d / "job.json")
    del meta["storage"]  # a job from before this existed
    write_json_atomic(d / "job.json", meta)
    assert runner.status(d)["storage"] == []
    assert run_foreground(d) == "completed"


def test_a_job_cannot_start_on_a_storage_that_is_not_connected(home, fake_edh, table):
    nas = home / "nas"
    nas.mkdir()
    write_json_atomic(home / "cfg" / "storages.json",
                      [{"host": "nas", "user": "me", "port": 0, "folder": "/data", "point": str(nas)}])
    with pytest.raises(ValueError, match="storage nas is not connected"):
        service.job_start(spec(fake_edh, nas / "out").to_dict())
    assert not (nas / "out").exists()


def test_jobs_list_survives_a_dead_mount(home, fake_edh, monkeypatch):
    """Path.exists raises for a path on a dead mount (ENOTCONN); one such job must not hide all others."""
    import os

    d = create_job(spec(fake_edh, home / "out"))
    write_json_atomic(d / "state.json", {"status": "completed", "outputs": ["/dead/nas/x.zarr"], "units_done": []})
    real = os.stat

    def stat(p, *a, **k):
        if str(p).startswith("/dead/nas"):
            raise OSError(107, "Transport endpoint is not connected")
        return real(p, *a, **k)

    monkeypatch.setattr(os, "stat", stat)
    assert service.jobs_list()[0]["outputs_exist"] == []


@pytest.mark.parametrize("bad", [{"host": "-oProxyCommand=x"}, {"host": "a b"}, {"host": ""},
                                 {"host": "nas", "user": "-x"}, {"host": "nas", "port": 70000},
                                 {"host": "nas", "folder": "/a\nb"}])
def test_logins_that_could_inject_options_are_refused(home, bad, monkeypatch):
    monkeypatch.setattr(netstore, "_run", lambda *a, **k: pytest.fail("nothing may run"))
    with pytest.raises(netstore.StorageError):
        service.storage_connect(**bad)


def test_an_unknown_host_key_is_asked_for_and_then_recorded(home, monkeypatch):
    monkeypatch.setenv("HOME", str(home))
    key = ["nas ssh-ed25519 AAAA\n", "256 SHA256:abc nas (ED25519)"]
    monkeypatch.setattr(netstore, "_knock", lambda *a: "Host key verification failed.")
    monkeypatch.setattr(netstore, "_new_host_key", lambda *a: tuple(key))
    assert netstore.check_host("nas", "", 0) == key[1]
    assert netstore.check_host("nas", "", 0, accept="256 SHA256:other") == key[1]  # changed since it was shown
    assert not (home / ".ssh/known_hosts").exists()
    assert netstore.check_host("nas", "", 0, accept=key[1]) is None
    assert (home / ".ssh/known_hosts").read_text() == key[0]


def test_a_changed_host_key_is_refused(monkeypatch):
    monkeypatch.setattr(netstore, "_knock", lambda *a: "REMOTE HOST IDENTIFICATION HAS CHANGED!\nHost key verification failed.")
    with pytest.raises(netstore.StorageError, match="impersonating"):
        netstore.check_host("nas", "", 0)


def test_the_login_of_a_lost_mount(home):
    m = {"point": "/mnt/x", "source": "me@nas:/data/a", "fs": "fuse.sshfs"}
    assert netstore.target_of(m) == {"host": "nas", "user": "me", "port": 0, "folder": "/data/a", "point": "/mnt/x"}
    assert netstore.target_of({**m, "source": "nas:/d"})["user"] == ""


def test_job_card_says_what_to_do():
    s = {"status": "waiting_storage", "storage": [{"point": "/mnt/nas", "fs": "fuse.sshfs"}]}
    assert "continues by itself" in job_note(s, 1, 2) and "/mnt/nas" in job_note(s, 1, 2)
    assert "admin" in job_note({**s, "storage": [{"point": "/mnt/nas", "fs": "cifs"}]}, 1, 2)
    assert job_status_label("waiting_storage") == "Waiting for storage"
    assert job_group("waiting_storage") == 0
