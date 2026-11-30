"""The app's log: errors, slow calls and hard crashes end up on disk; a busy machine does not quit the app."""

import asyncio
import os
import subprocess
import sys
import textwrap

import numpy as np

from skysqueezer import sample, service
from skysqueezer.gui import connect


def _run(home, code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "SKS_DL_DATA_DIR": str(home / "data")}
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True,
                          timeout=60, check=False)


def test_log_records_errors_slow_calls_and_crashes(home):
    r = _run(home, """
        import threading, time
        from skysqueezer import applog
        f = applog.setup("app")
        applog.SLOW_CALL_S = 0.05
        with applog.timed("plan"):
            time.sleep(0.1)
        try:
            with applog.timed("sample_run"):
                raise ValueError("no such variable")
        except ValueError:
            pass
        t = threading.Thread(target=lambda: 1 / 0, name="worker")
        t.start(); t.join()
        import faulthandler; faulthandler._sigsegv()
    """)
    assert r.returncode != 0  # the segfault
    log = (home / "data" / "logs" / "app.log").read_text()
    assert "start app" in log and "plan took" in log
    assert "sample_run failed" in log and "no such variable" in log
    assert "uncaught exception in thread worker" in log and "ZeroDivisionError" in log
    crash = (home / "data" / "logs" / "app.crash.log").read_text()
    assert "Segmentation fault" in crash or "Fatal Python error" in crash


def test_a_stalled_app_does_not_quit_before_the_page_can_come_back():
    pages = connect.STATE["pages"]
    pages.clear()

    async def go():
        waiting = asyncio.create_task(connect._gone_for(1.0))
        await asyncio.sleep(0.1)
        import time
        time.sleep(1.5)  # noqa: ASYNC251 - the event loop is busy: the browser cannot reconnect, this time does not count
        await asyncio.sleep(0.2)
        pages.add("back")  # the page reconnects soon after
        return await waiting

    assert asyncio.run(go()) is False
    pages.clear()
    assert asyncio.run(connect._gone_for(0.3)) is True  # nobody comes back: quit


def test_slabs_keep_time_order_and_scale():
    a = np.arange(1000 * 40 * 60, dtype=np.float32).reshape(1000, 40, 60)
    b = sample._slabs(a)
    assert b.size <= sample.ENCODE_CAP and b.shape[1:] == a.shape[1:]
    assert b[0, 0, 0] == a[0, 0, 0] and b[-1, 0, 0] == a[-1, 0, 0]  # the first and the last steps are in
    small = a[:10]
    assert sample._slabs(small) is small
    assert sample._encoded(None, a) == a.nbytes


def test_combined_errors_add_in_quadrature():
    e1 = {"download": 300.0, "raw": 1.0, "zarr": 100.0, "download_measured": True, "zarr_measured": True,
          "ratios": {}, "eta_s": 1, "download_err": 0.1, "zarr_err": 0.1}
    e2 = {**e1, "download": 400.0, "download_err": 0.1, "zarr_err": None}
    m = service._merge_est([e1, e2])
    assert m["download"] == 700 and abs(m["download_err"] - 50 / 700) < 1e-12  # sqrt(30² + 40²) = 50
    assert m["zarr_err"] is None  # one part without a measure: no range


def test_gui_sample_size_follows_the_estimator():
    from skysqueezer.gui import app

    assert app.SAMPLE_REQUESTS == sample.DEFAULT_REQUESTS
