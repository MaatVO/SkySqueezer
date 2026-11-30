import asyncio

from skysqueezer import backend, bundle
from skysqueezer.job import AreaSpec, JobSpec, TimeSpec


def test_plan_and_jobs_through_the_backend(home, fake_edh):
    be = backend.Local()

    async def go():
        info = {"id": "fake", "title": "Fake", "url": fake_edh.url}
        ds = await be.call("dataset_load", info=info, key="test")
        assert {v["name"] for v in ds["variables"]} >= {"t2m", "tp"}
        spec = JobSpec(dataset="fake", dataset_url=fake_edh.url, variables=["t2m"],
                       time=TimeSpec("2019-11-10", "2019-11-12", "day"), area=AreaSpec("global"))
        spec.output.directory = str(home / "out")
        spec.download.key = "test"
        res = await be.call("plan", spec=spec.to_dict(), connections=4, follow=True)
        assert res["ok"] and res["summary"]["periods"] == 3 and res["key"]["name"] == "test"
        assert res["struct"]["data"][0]["name"] == "t2m"
        bad = JobSpec(**{**spec.__dict__, "time": TimeSpec("2030-01-01", "2030-01-02", "day")})
        assert not (await be.call("plan", spec=bad.to_dict(), connections=4, follow=False))["ok"]
        job = await be.call("job_start", spec=spec.to_dict())
        assert any(j["id"] == job["id"] for j in await be.call("jobs_list"))
        try:
            await be.call("job_start", spec=spec.to_dict())  # output may exist, or the job may already run
        except backend.BackendError:
            pass

        # Inspect non-existent path
        r_miss = await be.call("store_inspect", path=str(home / "nonexistent.icechunk"))
        assert r_miss["ok"] is False

    asyncio.run(go())


def test_agent_bundle_is_small_and_deterministic():
    a, b = bundle.build(), bundle.build()
    assert a == b and len(a[0]) < 400_000


def test_list_dirs_for_the_folder_picker(tmp_path):
    from skysqueezer import service

    (tmp_path / "b_out").mkdir()
    (tmp_path / "A_out").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "file.txt").write_text("x")
    r = service.list_dirs(str(tmp_path))
    assert r["path"] == str(tmp_path)
    assert r["dirs"] == ["A_out", "b_out"]  # folders only, no dotfolders, sorted ignoring case
    assert r["parent"] == str(tmp_path.parent)
    # a folder that does not exist yet opens at its nearest existing parent
    assert service.list_dirs(str(tmp_path / "new" / "deeper"))["path"] == str(tmp_path)
    assert service.list_dirs("")["path"] == r["home"]
    assert service.list_dirs("/")["parent"] is None


def test_a_selection_is_planned_once_for_every_layout(home, fake_edh, monkeypatch):
    """Choosing a chunk layout, an encoding or a format reuses the selection's plan; another selection, or
    another memory limit (it groups the tiles), plans again."""
    from skysqueezer import planner, service

    built = []
    orig = planner.Plan.__init__

    def counting(self, spec, ds):
        built.append(spec.time.end)
        orig(self, spec, ds)

    monkeypatch.setattr(planner.Plan, "__init__", counting)
    monkeypatch.setattr(service, "_PLAN_CACHE", type(service._PLAN_CACHE)())
    service.dataset_load({"id": "fake", "title": "Fake", "url": fake_edh.url}, "test")
    spec = JobSpec(dataset="fake", dataset_url=fake_edh.url, variables=["t2m"],
                   time=TimeSpec("2019-11-10", "2019-11-20", "none"), area=AreaSpec("global"))
    spec.output.directory, spec.download.key = str(home / "out"), "test"
    shapes = {}
    for lay in ("auto", "timeseries", "maps"):
        d = spec.to_dict()
        d["output"]["chunk_layout"] = lay
        r = service.plan(d, 4, False)
        assert r["ok"] and r["layout"] == lay
        periods = r["summary"]["periods"]
        shapes[lay] = r["struct"]["data"][0]["chunks"]
    d["output"].update(sharding=True, compressor="zstd", export_zarr=False)
    assert service.plan(d, 4, False)["ok"]
    assert len(built) == 1 and len({str(v) for v in shapes.values()}) == 3  # one plan, three layouts

    d["time"]["end"] = "2019-11-15"
    assert service.plan(d, 4, False)["summary"]["periods"] < periods
    d["download"]["memory_gb"] = 1
    assert service.plan(d, 4, False)["ok"]
    assert len(built) == 3
