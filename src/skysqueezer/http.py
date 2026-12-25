"""HTTP access to Zarr stores with retries: Earth Data Hub (with a key, requests counted) and public ones."""

import asyncio
import random
import re
import threading

import aiohttp

from . import quota


READ_TIMEOUT_S = 60  # no byte for this long: the connection hangs, and the chunk is requested again
CONNECT_TIMEOUT_S = 30
REFUSED_TRIES = 4  # HTTP 403 and 429: one can be a hiccup of the server, so only an answer that persists counts


class Fatal(Exception):
    """An error retrying cannot fix (bad key, access denied, quota exhausted on the server)."""


class QuotaReached(Exception):
    """The local safety limit for this month's quota was reached (``fp``: the key's fingerprint)."""

    def __init__(self, msg: str, fp: str | None = None):
        super().__init__(msg)
        self.fp = fp


class KeyRefused(Fatal):
    """Earth Data Hub refused the key: rejected (HTTP 401) or, try after try, no access (HTTP 403).
    ``secret``: the key the request was sent with."""

    def __init__(self, msg: str, status: int, secret: str):
        super().__init__(msg)
        self.status, self.secret = status, secret


class QuotaUsedUp(KeyRefused):
    """Earth Data Hub kept answering HTTP 429: the account's requests for this month are used up."""


def backoff(attempt: int) -> float:
    """Seconds to wait after try number ``attempt`` failed."""
    return min(300, 3 * 2 ** attempt) * (0.75 + random.random() / 2)


async def _answer(r: aiohttp.ClientResponse, secret: str) -> str:
    """What the server wrote with a refusal, as one short line for the log ('' when nothing readable)."""
    try:
        text = (await r.content.read(4000)).decode("utf-8", "replace")
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
        text = ""
    text = " ".join(re.sub(r"<[^>]*>", " ", text).split())
    if secret:
        text = text.replace(secret, "***")
    retry = r.headers.get("Retry-After")
    said = (f"; server said: {text[:300]}" if text else "") + (f"; Retry-After: {retry[:40]}" if retry else "")
    return said


class RequestCounter:
    """Counts requests for one key; flushes to the shared usage file in batches."""

    def __init__(self, fingerprint: str, limit: int | None = None, flush_every: int = 50):
        self.fp = fingerprint
        self.limit = limit
        self.flush_every = flush_every
        self._pending = 0
        self._lock = threading.Lock()
        self.month = quota.month_key()
        self.month_used = quota.used(fingerprint)

    def reserve(self) -> None:
        if quota.month_key() != self.month:  # a new month while the job runs: its quota starts again
            self.flush()  # the few requests not yet written count in the new month
            with self._lock:
                self.month = quota.month_key()
                self.month_used = quota.used(self.fp) + self._pending
        with self._lock:
            if self.limit is not None and self.month_used + 1 > self.limit:
                raise QuotaReached(f"local quota limit {self.limit} reached ({self.month_used} used this month)",
                                   self.fp)
            self.month_used += 1
            self._pending += 1
            flush = self._pending >= self.flush_every
        if flush:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            n, self._pending = self._pending, 0
        if n:
            total = quota.add(self.fp, n)
            with self._lock:
                # other jobs may have used requests meanwhile: resync
                self.month_used = max(self.month_used, total + self._pending)


def proxy_from_env(host: str | None = None) -> str | None:
    """The HTTPS proxy of the environment, unless ``NO_PROXY`` excludes ``host`` (default: Earth Data Hub)."""
    import os
    from urllib.parse import urlparse

    if any(h.strip() and (host or DATA_HOST).endswith(h.strip().lstrip("*.")) for h in
           (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").split(",")):
        return None
    p = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    return p if p and urlparse(p).scheme else None


DATA_HOST = "data.earthdatahub.destine.eu"


def key_allowed(url: str) -> bool:
    """Whether the API key may be sent to ``url``: only to Earth Data Hub, over HTTPS. A dataset URL comes from a
    job file, which in a shared jobs folder any group member can edit; without this check a job pointed at another
    server would hand it the key of whoever resumes the job. ``SKS_DL_TRUSTED_HOSTS`` (comma-separated host names)
    adds hosts, for tests and mirrors."""
    from urllib.parse import urlsplit

    from .paths import env

    sp = urlsplit(url)
    host = (sp.hostname or "").lower()
    if host == DATA_HOST and sp.scheme == "https":
        return True
    return host in {h.strip().lower() for h in (env("TRUSTED_HOSTS") or "").split(",") if h.strip()}


class NoCounter(RequestCounter):
    """For sources without a quota: counts nothing."""

    def __init__(self):
        self.fp, self.limit, self.month_used = "", None, 0

    def reserve(self) -> None:
        pass

    def flush(self) -> None:
        pass


class EDHClient:
    def __init__(self, secret: str | None, counter: RequestCounter | None = None, connections: int = 8,
                 timeout: float = 300, retries: int = 6):
        self.secret = secret
        self.counter = counter
        self.connections = connections
        self.timeout = timeout
        self.retries = retries
        self.session: aiohttp.ClientSession | None = None
        self.bytes = 0
        self.on_retry = None  # optional callback(msg)

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            headers={"User-Agent": "skysqueezer"},  # the key is added per request, see key_allowed
            timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=CONNECT_TIMEOUT_S,
                                          sock_read=READ_TIMEOUT_S),
            connector=aiohttp.TCPConnector(limit=max(1, self.connections), ttl_dns_cache=600),
            trust_env=False,  # True would also inject ~/.netrc auth and clash with the Bearer header
        )
        self._proxies: dict[str, str | None] = {}
        return self

    async def __aexit__(self, *exc):
        if self.session:
            await self.session.close()
        if self.counter:
            self.counter.flush()

    def proxy(self, url: str) -> str | None:
        from urllib.parse import urlsplit

        host = urlsplit(url).hostname or ""
        if host not in self._proxies:
            self._proxies[host] = proxy_from_env(host)
        return self._proxies[host]

    async def get(self, url: str, missing_ok: bool = True) -> bytes | None:
        """GET ``url``. Returns ``None`` for 404 when ``missing_ok`` (absent Zarr chunk = fill value)."""
        r = await self._get(url, missing_ok, {})
        return None if r is None else r[0]

    async def get_range(self, url: str, start: int, stop: int, version: str | None = None
                        ) -> tuple[bytes, int | None, str | None] | None:
        """Bytes ``start`` to ``stop`` (exclusive; fewer at the end) of ``url``, its full size and version; None when
        it is absent. The size is None when the server ignored the range and sent everything. With the ``version`` of
        an earlier part, raises ``partial.Changed`` when the object was replaced since."""
        from .partial import Changed

        r = await self._get(url, version is None, {"Range": f"bytes={start}-{stop - 1}"})
        if r is None:
            return None
        data, status, headers = r
        now = headers.get("x-goog-generation") or headers.get("ETag")
        if version is not None and now != version:
            raise Changed(url)
        if status != 206:
            if version is not None:
                raise Changed(url)
            return data, None, now
        total = int(headers["Content-Range"].rpartition("/")[2])
        if len(data) != min(stop, total) - start:
            raise Fatal(f"{url} sent {len(data)} bytes of the {min(stop, total) - start} asked for")
        return data, total, now

    async def _get(self, url: str, missing_ok: bool, extra: dict):
        """(body, status, headers), or None for a 404 when ``missing_ok``."""
        for attempt in range(1, self.retries + 1):
            counter, secret = self.counter, self.secret  # both change together when the job switches keys
            if counter:
                counter.reserve()
            try:
                auth = {"Authorization": f"Bearer {secret}"} if secret and key_allowed(url) else {}
                async with self.session.get(url, proxy=self.proxy(url), headers={**auth, **extra}) as r:
                    if r.status == 404 and missing_ok:
                        return None
                    if r.status == 404:
                        raise Fatal(f"HTTP 404 for {url}: not found")
                    if r.status in (401, 403) and not auth:  # no key was sent: nothing to say about one
                        raise Fatal(f"HTTP {r.status} for {url}: access denied")
                    if r.status == 401:
                        raise KeyRefused(f"HTTP 401 for {url}: API key rejected", 401, secret)
                    if r.status in (403, 429):
                        said = await _answer(r, secret)
                        if auth and attempt >= min(REFUSED_TRIES, self.retries):
                            if r.status == 429:
                                raise QuotaUsedUp(f"HTTP 429 for {url}: this month's requests are used up, says "
                                                  f"Earth Data Hub{said}", 429, secret)
                            raise KeyRefused(f"HTTP 403 for {url}: access denied, {attempt} times in a row{said}", 403,
                                             secret)
                        raise aiohttp.ClientResponseError(r.request_info, r.history, status=r.status,
                                                          message=(r.reason or "") + said)
                    if r.status >= 500:
                        raise aiohttp.ClientResponseError(r.request_info, r.history, status=r.status,
                                                          message=r.reason or "")
                    r.raise_for_status()
                    data = await r.read()
                    self.bytes += len(data)
                    return data, r.status, r.headers
            except (Fatal, QuotaReached):
                raise
            except Exception as e:
                if attempt == self.retries:
                    raise Fatal(f"giving up on {url} after {attempt} attempts: {type(e).__name__} {e}") from e
                wait = backoff(attempt)
                if self.on_retry:
                    self.on_retry(f"retry {attempt}/{self.retries - 1} in {wait:.0f}s for {url}: "
                                  f"{type(e).__name__} {getattr(e, 'status', '')} {e}")
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")
