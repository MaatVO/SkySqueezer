"""Max workers: the CPU cores a job may use, set for a new job, a running one or a paused one."""

import logging
import os
import threading
import time

import pytest

from skysqueezer import cpulimit, runner, service
from skysqueezer.job import AreaSpec, DownloadSpec, JobSpec, OutputSpec, TimeSpec
from skysqueezer.util import read_json, write_json_atomic

linux = pytest.mark.skipif(not cpulimit.HARD or len(os.sched_getaffinity(0)) < 4, reason="needs Linux and 4 cores")


def _spec(fake, home, name, **dl):
    return JobSpec(dataset="fake", dataset_url=fake.url, variables=["t2m", "tp"],
                   time=TimeSpec("2019-11-05", "2019-12-15", "none"), area=AreaSpec("global"),
                   output=OutputSpec(directory=str(home / "out"), name=name, keepbits=None),
                   download=DownloadSpec(key="test", connections=2, min_free_gb=0.1, **dl))


def _cores_per_thread(pid: int) -> set[int]:
    """How many cores each thread of a process may run on."""
    out = set()
    for t in os.listdir(f"/proc/{pid}/task"):
        try:
            out.add(len(os.sched_getaffinity(int(t))))
        except ProcessLookupError:
            pass
    return out


def _until(check, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        if check():
            return True
        time.sleep(0.1)
    return False


def _log(job):
    p = job / "log.txt"
    return p.read_text() if p.exists() else ""


def _watch_to_the_end(job, pid: int) -> set[int]:
    """Wait for a detached worker to end; the core counts its threads had from when the limit was announced until the
    job was complete (the process releases its cores as it exits)."""
    assert _until(lambda: "max workers: " in _log(job))
    seen = set()
    while True:
        try:
            if os.waitpid(pid, os.WNOHANG)[0]:
                return seen
            now = _cores_per_thread(pid)
            if "INFO completed" not in _log(job):
                seen |= now
        except (ChildProcessError, FileNotFoundError):
            return seen
        time.sleep(0.02)


@linux
def test_new_job_keeps_every_thread_within_its_limit(home, fake_edh):
    job = runner.create_job(_spec(fake_edh, home, "new", max_workers=2))
    assert _watch_to_the_end(job, runner.launch(job)) == {2}
    assert runner.status(job)["status"] == "completed"


@linux
def test_paused_job_from_an_older_version_resumes_with_a_limit(home, fake_edh, monkeypatch):
    """The job was made before the option existed: nothing in job.json or control.json names it."""
    from skysqueezer import engine

    job = runner.create_job(_spec(fake_edh, home, "old"))
    meta = read_json(job / "job.json")
    del meta["spec"]["download"]["max_workers"]
    write_json_atomic(job / "job.json", meta)
    write_json_atomic(job / "control.json", {"connections": 2})
    orig = engine.Engine._process_unit

    def stop_after_one(self, u, pool):
        orig(self, u, pool)
        self.request_stop("pause")

    monkeypatch.setattr(engine.Engine, "_process_unit", stop_after_one)
    assert runner.run_foreground(job) == "paused"
    assert "max workers" not in _log(job)
    runner.set_control(job, action="pause")  # as the Pause button leaves it

    service.job_max_workers(job.name, 3)
    assert runner.status(job)["max_workers"] == 3
    r = service.job_resume(job.name)
    assert _watch_to_the_end(job, r["pid"]) == {3}
    assert runner.status(job)["status"] == "completed"


@linux
def test_limit_changes_while_running(home):
    job = runner.create_job(JobSpec(variables=["t2m"]))
    me, every = os.getpid(), len(os.sched_getaffinity(0))
    stop = threading.Event()
    threads = [threading.Thread(target=stop.wait) for _ in range(20)]
    [t.start() for t in threads]
    try:
        with cpulimit.CpuLimit(job, logging.getLogger("test")):
            for n in (3, 1, 4, None, 2):
                service.job_max_workers(job.name, n)
                assert _until(lambda n=n: _cores_per_thread(me) == {n or every}, 10), (n, _cores_per_thread(me))
                late = []
                t = threading.Thread(target=lambda: late.append(len(os.sched_getaffinity(0))))
                t.start()
                t.join()
                assert late == [n or every]
        assert _cores_per_thread(me) == {every}
    finally:
        stop.set()


def test_lowering_keeps_some_cores_and_raising_adds_idle_ones(monkeypatch):
    ticks = iter([{c: (0, 0) for c in range(8)}, {c: (90 if c < 4 else c, 100) for c in range(8)}])
    monkeypatch.setattr(cpulimit, "_busy", lambda: next(ticks))
    every = set(range(8))
    assert cpulimit.choose(every, {1, 2, 5}, 2, 0) == {1, 2}
    assert cpulimit.choose(every, {1}, 3, 0) == {1, 4, 5}


def test_limit_survives_resume_and_can_be_removed(home):
    job = runner.create_job(JobSpec(variables=["t2m"], download=DownloadSpec(max_workers=4)))
    assert runner.status(job)["max_workers"] == 4
    service.job_max_workers(job.name, 2)
    runner.set_control(job, action="pause")
    assert cpulimit.wanted(job) == 2
    service.job_max_workers(job.name, None)  # no limit, although the job was created with one
    assert cpulimit.wanted(job) is None


@pytest.mark.parametrize("bad", [0, -3])
def test_useless_limits_are_refused(home, bad):
    job = runner.create_job(JobSpec(variables=["t2m"]))
    with pytest.raises(ValueError):
        service.job_max_workers(job.name, bad)


@pytest.mark.parametrize("junk", ["many", [], -1, 0, None, float("inf")])
def test_junk_in_a_job_file_means_no_limit(junk):
    assert cpulimit.parse(junk) is None


def test_failure_to_bind_does_not_stop_the_job(home, monkeypatch, caplog):
    job = runner.create_job(JobSpec(variables=["t2m"], download=DownloadSpec(max_workers=1)))

    def refuse(cores):
        raise OSError("not permitted")

    monkeypatch.setattr(cpulimit, "bind", refuse)
    with caplog.at_level(logging.WARNING), cpulimit.CpuLimit(job, logging.getLogger("test")):
        pass
    if cpulimit.HARD:
        assert "could not limit" in caplog.text


def test_worker_environment_where_cores_cannot_be_bound(monkeypatch):
    monkeypatch.setattr(cpulimit, "HARD", False)
    assert cpulimit.pool_env(3)["TOKIO_WORKER_THREADS"] == "3" and cpulimit.pool_env(None) == {}


def test_command_line_sets_the_limit(home, capsys, monkeypatch):
    from skysqueezer import cli

    job = runner.create_job(JobSpec(variables=["t2m"]))
    cli.main(["workers", job.name, "5"])
    assert cpulimit.wanted(job) == 5 and "applies when the job is resumed" in capsys.readouterr().out
    monkeypatch.setattr(runner, "launch", lambda d: 1)
    cli.main(["resume", job.name, "--max-workers", "0"])
    assert cpulimit.wanted(job) is None
    with pytest.raises(SystemExit):
        cli.main(["workers", job.name, "-1"])
