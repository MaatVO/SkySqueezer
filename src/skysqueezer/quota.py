"""Local request accounting per API key and calendar month (UTC).

Earth Data Hub does not expose the remaining quota to API-key clients, so the app counts every request it
makes. The user can *calibrate* the count with the "used" number shown on the EDH quota page, which also
accounts for requests made by other tools. Counts are shared by all jobs through a locked JSON file.
"""

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone

from . import oscompat
from .paths import data_dir
from .util import read_json, write_json_atomic


def month_key(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now.year:04d}-{now.month:02d}"


def next_reset(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    y, m = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    return datetime(y, m, 1, tzinfo=timezone.utc)


@contextmanager
def _locked():
    """The counts, under a lock and written back whole: a full disk or a kill leaves the previous file, never an empty
    one (which would forget what the keys have used). The lock is another file, as this one is replaced."""
    path = data_dir() / "usage.json"
    fd = os.open(path.with_name("usage.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        oscompat.lock(fd)
        try:
            data = read_json(path, {}, dict)
            before = json.dumps(data)
            yield data
            if json.dumps(data) != before:
                write_json_atomic(path, data, mode=0o600)
        finally:
            oscompat.unlock(fd)
    finally:
        os.close(fd)


def _entry(data: dict, fp: str, month: str) -> dict:
    months = data.get(fp)
    if not isinstance(months, dict):
        months = data[fp] = {}
    e = months.get(month)
    if not isinstance(e, dict):
        e = months[month] = {}
    e.setdefault("app", 0)
    e.setdefault("offset", 0)
    e.setdefault("calibrated_at", None)
    return e


def add(fp: str, n: int) -> int:
    """Record ``n`` requests for key fingerprint ``fp``; returns this month's total estimate."""
    month = month_key()
    with _locked() as data:
        e = _entry(data, fp, month)
        e["app"] += int(n)
        return e["app"] + e["offset"]


def used(fp: str) -> int:
    month = month_key()
    with _locked() as data:
        e = _entry(data, fp, month)
        return e["app"] + e["offset"]


def info(fp: str) -> dict:
    month = month_key()
    with _locked() as data:
        e = dict(_entry(data, fp, month))
    e["used"] = e["app"] + e["offset"]
    e["month"] = month
    e["resets"] = next_reset().isoformat()
    return e


def calibrate(fp: str, used_on_portal: int) -> None:
    """Align the local estimate with the number shown on the EDH quota page right now."""
    if int(used_on_portal) < 0:
        raise ValueError("the number of requests used cannot be negative")
    month = month_key()
    with _locked() as data:
        e = _entry(data, fp, month)
        e["offset"] = int(used_on_portal) - e["app"]
        e["calibrated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
