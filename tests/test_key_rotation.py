"""download.rotate_keys: when the job's key runs out, it continues with the next key that has requests left."""

import asyncio
import json
import signal
import threading
import time
from collections import Counter

import pytest
from aiohttp import web

from skysqueezer import engine, http, keys, quota, runner
from skysqueezer.job import AreaSpec, DownloadSpec, JobSpec, OutputSpec, TimeSpec

SECRETS = {"a": "key-a", "b": "key-b", "c": "key-c"}


class MultiKey:
    """The fake dataset, accepting several keys; ``budget[secret]``: requests answered before HTTP 403."""

    def __init__(self, root):
        self.root, self.budget, self.served, self.hits = root, {}, Counter(), []
        ready = threading.Event()

        async def handler(request):
            p = request.match_info["tail"]
            secret = request.headers.get("Authorization", "").removeprefix("Bearer ")
            if secret not in SECRETS.values():
                return web.Response(status=401)
            self.served[secret] += 1
            if self.budget.get(secret) is not None and self.served[secret] > self.budget[secret]:
                return web.Response(status=403)
            self.hits.append((secret, p))
            f = self.root / p
            return web.Response(body=f.read_bytes()) if f.is_file() else web.Response(status=404)

        def run():
            loop = asyncio.new_event_loop()
            app = web.Application()
            app.router.add_get("/ds.zarr/{tail:.*}", handler)
            r = web.AppRunner(app)
            loop.run_until_complete(r.setup())
            site = web.TCPSite(r, "127.0.0.1", 0)
            loop.run_until_complete(site.start())
            self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/ds.zarr"
            ready.set()
            loop.run_forever()

        threading.Thread(target=run, daemon=True).start()
        ready.wait(10)

    def chunks(self, secret=None):
        return [p for s, p in self.hits if "/c/" in p and (secret is None or s == secret)]


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(http, "backoff", lambda attempt: 0.02)


@pytest.fixture
def multi(fake_edh):
    return MultiKey(fake_edh.root)


def _keys(quota_a=100_000, quota_b=100_000, quota_c=None):
    keys.remove_key("test")  # the fixture's key: this server does not know it
    keys.add_key("a", SECRETS["a"], quota=quota_a, make_default=True)
    keys.add_key("b", SECRETS["b"], quota=quota_b)
    if quota_c:
        keys.add_key("c", SECRETS["c"], quota=quota_c)


def _spec(srv, home, rotate=True, wait=False, pool=None):
    return JobSpec(dataset="fake", dataset_url=srv.url, variables=["t2m", "tp"],
                   time=TimeSpec("2019-11-05", "2019-11-30", "none"), area=AreaSpec("global"),
                   output=OutputSpec(directory=str(home / "out"), name="rot", keepbits=None),
                   download=DownloadSpec(key="a", connections=4, min_free_gb=0.1, quota_safety=1.0,
                                         wait_for_quota=wait, rotate_keys=rotate, rotate_pool=pool or []))


def _run(job, timeout=90):
    class Hung(BaseException):
        pass

    def alarm(*_):
        raise Hung()

    old = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(timeout)
    try:
        return runner.run_foreground(job)
    except Hung:
        return "HUNG"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _meta(job):
    return json.loads((job / "job.json").read_text())


def _no_duplicates(srv):
    c = Counter(srv.chunks())
    assert not [p for p, n in c.items() if n > 1]


def test_rotation_is_off_by_default():
    assert DownloadSpec().rotate_keys is False
    assert JobSpec.from_dict({"dataset": "x"}).download.rotate_keys is False


def test_without_rotation_the_job_stops_at_its_keys_limit(home, multi):
    _keys(quota_a=30)
    job = runner.create_job(_spec(multi, home, rotate=False))
    assert _run(job) == "paused_quota"
    assert not multi.chunks(SECRETS["b"])


def test_local_limit_switches_to_the_next_key(home, multi):
    _keys(quota_a=30)
    job = runner.create_job(_spec(multi, home))
    assert _run(job) == "completed", (job / "log.txt").read_text()[-2000:]
    assert quota.used(keys.fingerprint(SECRETS["a"])) <= 30
    assert multi.chunks(SECRETS["a"]) and multi.chunks(SECRETS["b"])
    _no_duplicates(multi)
    meta = _meta(job)
    assert meta["spec"]["download"]["key"] == "b"
    assert meta["runs"][-1]["key"] == "b" and "limit" in meta["runs"][-1]["auto"]
    st = runner.status(job)
    assert [(s["from"], s["to"]) for s in st["key_switches"]] == [("a", "b")]
    assert "continuing with key 'b'" in (job / "log.txt").read_text()


def test_key_refused_by_the_server_switches_and_is_remembered(home, multi):
    _keys()
    multi.budget[SECRETS["a"]] = 25  # e.g. used up from another computer: the local count does not know
    job = runner.create_job(_spec(multi, home))
    assert _run(job) == "completed", (job / "log.txt").read_text()[-2000:]
    _no_duplicates(multi)
    st = runner.status(job)
    assert keys.fingerprint(SECRETS["a"]) in st["keys_refused"]
    assert _meta(job)["spec"]["download"]["key"] == "b"
    # a later run this month never goes back to the refused key, even when told to
    runner.record_key(job, "a")
    eng = engine.Engine(job)
    eng.key = keys.get_key("a")
    assert not eng._usable(eng.key) and eng._next_key().name == "b"


def test_every_key_out_pauses_with_wait_off(home, multi):
    _keys(quota_a=20, quota_b=20)
    job = runner.create_job(_spec(multi, home))
    assert _run(job) == "paused_quota"
    st = runner.status(job)
    assert [(s["from"], s["to"]) for s in st["key_switches"]] == [("a", "b")]
    assert len(set(multi.chunks())) == len(multi.chunks())


def test_every_key_refused_fails_with_the_servers_answer(home, multi):
    _keys()
    multi.budget.update({SECRETS["a"]: 10, SECRETS["b"]: 10})
    job = runner.create_job(_spec(multi, home))
    assert _run(job) == "failed"
    assert "403" in runner.status(job)["error"]


def test_pool_chooses_the_keys_and_their_order(home, multi):
    _keys(quota_a=30, quota_c=100_000)
    job = runner.create_job(_spec(multi, home, pool=["c"]))
    assert _run(job) == "completed"
    assert not multi.chunks(SECRETS["b"]) and multi.chunks(SECRETS["c"])
    assert _meta(job)["spec"]["download"]["key"] == "c"


def test_a_key_with_the_same_secret_is_not_another_key(home, multi):
    _keys(quota_a=30)
    keys.remove_key("b")
    keys.add_key("a-copy", SECRETS["a"], quota=100_000)  # same account under two names: same requests
    job = runner.create_job(_spec(multi, home))
    assert _run(job) == "paused_quota"


def test_a_key_already_out_is_replaced_before_the_run_starts(home, multi):
    _keys(quota_a=30)
    quota.add(keys.fingerprint(SECRETS["a"]), 30)
    job = runner.create_job(_spec(multi, home))
    assert _run(job) == "completed"
    assert not multi.chunks(SECRETS["a"])


def test_a_waiting_job_continues_with_a_key_added_later(home, multi, monkeypatch):
    _keys(quota_a=30)
    keys.remove_key("b")
    monkeypatch.setattr(engine, "ROTATE_RECHECK_S", 0)
    job = runner.create_job(_spec(multi, home, wait=True))

    def add_later():
        for _ in range(300):
            if runner.status(job).get("status") == "waiting_quota":
                keys.add_key("b", SECRETS["b"], quota=100_000)
                return
            time.sleep(0.1)

    t = threading.Thread(target=add_later, daemon=True)
    t.start()
    assert _run(job, timeout=120) == "completed", (job / "log.txt").read_text()[-2000:]
    assert multi.chunks(SECRETS["b"]) and _meta(job)["spec"]["download"]["key"] == "b"
    _no_duplicates(multi)
