"""The "How the summary works" pop-up: what the numbers of the Summary mean and how ``sample`` estimates them, in
pictures. The two sources are explained apart: only Earth Data Hub can be measured on a sample."""

from functools import lru_cache
from math import pi

import numpy as np

from ..landmask import on_grid
from .pictures import RAMP, Figure, W, arrow, new_cell, rect, show_pictures, svg, text
from .theme import ACCENT, ERR, MUTED, OK, SELECTED, SURFACE, SURFACE_2, TEXT, WARN

SAMPLED = 40  # chunks of a sample (sample.DEFAULT_REQUESTS)
# typical compressed / uncompressed sizes: planner.DEFAULT_COMPRESSION, chunking.compression_ratio
DOWNLOAD, HOURLY, DAILY = 0.165, 0.2, 0.55
DASH = 'stroke-dasharray="7 5"'


# ---------------------------------------------------------------- the numbers
def _requests() -> str:
    c, x0, y0 = 44, 2, 12
    cells = "".join(rect(x0 + j * c, y0 + i * c, c, c, SELECTED if i < 2 and 1 <= j <= 3 else SURFACE_2)
                    for i in range(3) for j in range(5))
    return svg("A box that touches 6 chunks of the dataset takes 6 requests",
               cells + rect(72, 30, 90, 58, "none", ACCENT, 3, DASH)
               + text(250, 62, "6", anchor="start", size=34) + text(278, 62, "requests", anchor="start", size=16)
               + f'<path d="M250 92h24" stroke="{ACCENT}" stroke-width="3" {DASH}/>'
               + text(284, 96, "your box", MUTED, "start")
               + rect(254, 110, 16, 16, SELECTED) + text(284, 123, "chunk", MUTED, "start"))


def _ring(x, share: float, color: str, value: str, note: str) -> str:
    r, y = 38, 62
    full = 2 * pi * r
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{SURFACE_2}" stroke-width="13"/>'
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{color}" stroke-width="13" '
            f'stroke-dasharray="{full * min(1, share):.1f} {full:.1f}" transform="rotate(-90 {x} {y})"/>'
            + text(x, y + 6, value, size=16) + text(x, 138, note, MUTED))


def _quota() -> str:
    return svg("A quarter of what is left: green. 80%: amber. Twice what is left: red",
               _ring(64, 0.25, OK, "25%", "fits well") + _ring(190, 0.8, WARN, "80%", "nearly all")
               + _ring(316, 2, ERR, "2×", "needs next month"))


def _cut() -> str:
    c, y = 44, 30
    got = "".join(rect(2 + j * c, y + i * c, c, c, SELECTED) for i in range(2) for j in range(3))
    return svg("Six whole chunks are downloaded, only your box is kept",
               got + rect(26, y + 18, 90, 58, ACCENT, "none") + arrow(150, y + c, 214, y + c)
               + rect(238, y + 18, 90, 58, ACCENT, "none")
               + text(68, 144, "download", MUTED) + text(283, 144, "on disk", MUTED))


def _peak() -> str:
    u, base, out = 46, 126, ""
    for x, name, n in ((36, "downloading", 1), (150, "rechunking", 2), (264, "done", 1)):
        for k in range(n):
            out += rect(x, base - (k + 1) * u, 80, u - 3, RAMP[3] if k == 0 else ACCENT, "none")
        out += text(x + 40, base + 20, name, MUTED)
    return svg("The store takes twice its size while it is rechunked, then one copy is freed",
               out + f'<path d="M4 {base - 2 * u - 3}H346" stroke="{TEXT}" stroke-width="1.5" {DASH}/>'
               + text(346, base - 2 * u - 10, "peak", anchor="end"))


# ---------------------------------------------------------------- the estimate
def _typical(download: bool) -> str:
    rows = [("uncompressed", 1.0)] + [("download", DOWNLOAD)] * download + [
        ("hourly, on disk", HOURLY), ("daily, on disk", DAILY)]
    step, out = 148 / len(rows), ""
    for k, (name, share) in enumerate(rows):
        y = 6 + k * step
        out += text(106, y + 19, name, MUTED, "end") + rect(116, y, 216 * share, 28, ACCENT if k else RAMP[3], "none")
        out += text(124 + 216 * share, y + 19, f"{100 * share:.0f}%", anchor="start")
    return svg("Typical sizes compared with the uncompressed data", out)


@lru_cache
def _spread() -> str:
    """Chunks over the whole globe, the sampled ones picked with the sequence of ``sample.pick`` for 4 variables."""
    rows, cols, c = 10, 24, 15.6
    g = 1.22074408460575947536
    picked, i = set(), 0
    while len(picked) < SAMPLED:
        v, k = i % 4, i // 4 + 1
        i += 1
        picked.add((int((0.5 + 0.38196601 * v + k / g) % 1 * rows), int((0.5 + 0.38196601 * v + k / g ** 2) % 1 * cols)))
    x0, d = (W - cols * c) / 2, 2.5
    lat, lon = np.arange(90 - d / 2, -90, -d), np.arange(-180 + d / 2, 180, d)
    kx, ky = cols * c / len(lon), rows * c / len(lat)
    land = "".join(f"M{x0 + j * kx:.1f} {2 + k * ky:.1f}h{kx + .3:.1f}v{ky + .3:.1f}h-{kx + .3:.1f}z"
                   for k, j in np.argwhere(on_grid(lat, lon)))
    grid = "".join(rect(x0 + j * c, 2 + k * c, c, c, "none", SURFACE, 1) for k in range(rows) for j in range(cols))
    hit = "".join(rect(x0 + j * c, 2 + k * c, c, c, ACCENT, TEXT, 1.2) for k, j in sorted(picked))
    return svg(f"A world map cut into chunks, {SAMPLED} of them picked all over it",
               rect(x0, 2, cols * c, rows * c, SURFACE_2, "none") + f'<path d="{land}" fill="{RAMP[3]}"/>' + grid + hit)


def _scale() -> str:
    base, k, out = 122, 24, ""
    sizes = (3, 2, 0, 4, 3)
    mean = sum(sizes) / len(sizes)
    for i, v in enumerate(sizes):
        x = 4 + i * 36
        out += rect(x, base - v * k, 28, max(v * k, 2), RAMP[4], "none") + text(x + 14, base - 8, v)
    return svg("Five sampled chunks of 3, 2, 0, 4 and 3 MB average 2.4 MB; times 5,000 chunks that is 12 GB",
               out + f'<path d="M0 {base - mean * k}H184" stroke="{TEXT}" stroke-width="2" {DASH}/>'
               + text(90, 146, "MB in each sampled chunk", MUTED)
               + text(200, 56, f"{mean:g} MB average", anchor="start", size=16)
               + text(200, 84, "× 5,000 chunks", anchor="start", size=16)
               + text(200, 118, f"= {mean * 5:g} GB", anchor="start", size=22))


def _weights() -> str:
    s, y = 70, 28
    out = (f'<defs><pattern id="sh-none" width="7" height="7" patternUnits="userSpaceOnUse" '
           f'patternTransform="rotate(45)"><rect width="7" height="7" fill="{SURFACE}"/>'
           f'<path d="M0 0V7" stroke="{MUTED}" stroke-width="1.6"/></pattern></defs>')
    for k, (name, share, label) in enumerate((("full", 1, "1"), ("grid's edge", 0.5, "½"), ("coast", 0.5, "½"),
                                              ("open sea", 0, "0"))):
        x = 6 + k * 98
        out += rect(x, y, s, s, "url(#sh-none)", "none")
        if name == "coast":
            out += f'<path d="M{x} {y}h{s}L{x} {y + s}z" fill="{ACCENT}"/>'
        else:
            out += rect(x, y, s, s * share, ACCENT, "none")
        out += new_cell(x, y, s, s) + text(x + s / 2, y - 10, name, MUTED) + text(x + s / 2, y + s + 26, label, size=18)
    return svg("For land data, a full chunk counts 1, one half past the edge of the grid or half sea ½, open sea 0", out)


def _range() -> str:
    """Twenty jobs measured the same way: where their true size fell, in % of the estimate."""
    off = (2, -5, 7, -1, 4, -8, 0, 13, -3, 6, -6, 1, 9, -2, 3, -4, 5, -7, -1, 2)
    k, mid, out = 11, W / 2, ""
    out += rect(mid - 10 * k, 22, 20 * k, 92, SELECTED, "none")
    out += f'<path d="M{mid} 22V114" stroke="{TEXT}" stroke-width="2"/>'
    for i, v in enumerate(off):
        inside = abs(v) <= 10
        out += (f'<circle cx="{mid + v * k}" cy="{33 + i % 5 * 17.5}" r="5" fill="{ACCENT if inside else SURFACE}" '
                f'stroke="{TEXT}" stroke-width="1.2"/>')
    out += text(mid, 14, "estimate") + text(mid - 10 * k, 132, "−10%", MUTED) + text(mid + 10 * k, 132, "+10%", MUTED)
    return svg("Of 20 jobs measured as plus or minus 10%, the true size of 19 is in the range and of one is outside",
               out + text(mid, 152, "measured ±10%"))


def _encode() -> str:
    y = 62

    def stack(x, s, n, fill):
        return "".join(rect(x + 7 * k, y - s / 2 - 7 * k + 7, s, s, fill, TEXT, 1) for k in reversed(range(n)))

    out = stack(2, 58, 3, SELECTED) + stack(120, 36, 3, RAMP[4]) + stack(222, 36, 1, RAMP[5]) + stack(322, 18, 1, ACCENT)
    for a, b in ((80, 112), (176, 214), (266, 312)):
        out += arrow(a, y + 4, b, y + 4)
    for x, name in ((38, "chunk"), (145, "your area"), (240, "daily mean"), (331, "compressed")):
        out += text(x, 130, name, MUTED)
    return svg("A sampled chunk is cut to your area, averaged by day and compressed, as the job will do", out)


def _speed() -> str:
    out = rect(4, 58, 54, 12, RAMP[4], "none") + rect(62, 58, 54, 12, RAMP[4], "none")
    for k in range(18):
        out += rect(132, 10 + k * 6, 50 + 31 * (k * 7 % 5) / 4, 4, ACCENT, "none")
    return svg("First one chunk at a time, then 18 at once: the speed gives the time",
               out + text(60, 144, "one at a time", MUTED) + text(172, 144, "18 at once", MUTED)
               + arrow(224, 64, 252, 64) + text(262, 50, "12 GB", anchor="start", size=16)
               + text(262, 72, "÷ 20 MB/s", anchor="start", size=16) + text(262, 102, "= 10 min", anchor="start", size=20))


def _reuse() -> str:
    c, out = 18, ""
    for k in range(60):
        out += rect(6 + k % 12 * c, 8 + k // 12 * c, c - 3, c - 3, ACCENT if k < 12 else SURFACE_2, "none")
    return svg("The chunks of the sample are already there when the job starts; it downloads the others",
               out + rect(244, 10, 14, 14, ACCENT, "none") + text(268, 22, "measured", anchor="start")
               + rect(244, 46, 14, 14, SURFACE_2, "none") + text(268, 58, "still to download", MUTED, "start"), 108)


# ---------------------------------------------------------------- Climate Data Store
def _fields() -> str:
    c, out = 25, ""
    for v, name in enumerate(("temperature", "wind")):
        x0 = 56 + v * 168
        out += text(x0 + 2 * c, 18, name)
        for i in range(3):
            for j in range(4):
                out += rect(x0 + j * c, 30 + i * c, c - 3, c - 3, RAMP[4], "none")
        out += text(x0 + 2 * c, 126, "4 time steps", MUTED)
    out += "".join(text(48, 46 + i * c, f"{p} hPa", MUTED, "end", 12) for i, p in enumerate((850, 500, 250)))
    return svg("2 variables at 3 levels and 4 time steps are 24 fields", out + text(190, 152, "2 × 3 × 4 = 24 fields", size=16))


def _packed() -> str:
    c, out = 22, ""
    for r in range(2):
        x0 = 4 + r * 112
        for k in range(16):
            out += rect(x0 + 4 + k % 4 * c, 18 + k // 4 * c, c - 3, c - 3, RAMP[4] if k < 12 else SURFACE_2, "none")
        out += new_cell(x0, 14, 4 * c + 5, 4 * c + 5) + text(x0 + 46, 138, f"request {r + 1}", MUTED)
    return svg("24 fields in two requests of 12, with room for 16 each: 75% of the limit",
               out + _ring(310, 0.75, OK, "75%", "of the limit"))


def _grib() -> str:
    c, out = 12, ""
    for i in range(8):
        for j in range(12):
            out += rect(4 + j * c, 18 + i * c, c, c, RAMP[2 + (i * 2 + j) % 3], SURFACE)
    return svg("A field of 721 by 1440 values, at 2 bytes each, is 2.1 MB",
               out + text(76, 136, "721 × 1440 values", MUTED) + text(176, 58, "× 2 bytes", anchor="start", size=16)
               + text(176, 94, f"= {721 * 1440 * 2 / 1e6:.1f} MB a field", anchor="start", size=20))


# ---------------------------------------------------------------- the pop-up
def sections(source: str, plan: dict | None = None) -> list[tuple[str, list[Figure]]]:
    """The pictures for a source ("edh" or "cds"), with the request count of the plan shown, if there is one."""
    n = plan["summary"]["requests"] if plan else 0
    yours = f" Your selection: {n:,} request{'s' if n != 1 else ''}." if n else ""
    if source == "cds":
        return [("What the numbers mean", [
            Figure("Fields: what you ask for", _fields(), "One map of one variable, at one level and time."),
            Figure("Requests: fields packed together", _packed(), f"The ring shows how full the largest one is.{yours}"),
        ]), ("How sizes are estimated", [
            Figure("Download: 2 bytes a value", _grib(), "Times the number of fields."),
            Figure("On disk: a typical compression", _typical(False), "Daily values compress less than hourly ones."),
        ])]
    return [("What the numbers mean", [
        Figure("Requests: one per chunk", _requests(), f"Counted exactly.{yours}"),
        Figure("The ring: your monthly quota", _quota(), "This job's share of the requests you have left."),
        Figure("Download is more than you keep", _cut(), "Chunks arrive whole; the rest is cut away."),
        Figure("Peak: room needed on the way", _peak(), "Some stores need more space until the job ends."),
    ]), ("How sizes and time are estimated", [
        Figure("Before measuring: a typical size", _typical(True), "For the download, 100% is the whole chunks."),
        Figure("Measure on a sample", _spread(), f"Downloads up to {SAMPLED} of your chunks, spread all over."),
        Figure("Their average stands for the rest", _scale(), "An empty chunk counts as 0 MB."),
        Figure("Only cells with data count", _weights(), "Here for data that exists on land only."),
        Figure("± is how far off it may be", _range(), "About 19 times in 20, the true size is in the range."),
        Figure("On disk: your settings, tried out", _encode(), "Change them: estimated again, with no new requests."),
        Figure("Time: size divided by speed", _speed(), "The speed test also suggests the connections."),
        Figure("The sample is not wasted", _reuse(), "Launch within 2 days: the job reuses those chunks."),
    ])]


DETAILS_EDH = """
- **A chunk** holds one variable, over an area and a stretch of time, at one level. More variables, levels or years
  take more requests.
- **Exact:** requests, time steps and grid. **Estimated:** download, size on disk and time.
- **Usual range** with 40 chunks: about ±5% for ERA5, ±10–15% for ERA5-Land and ocean waves.
- **Measure again** after adding a variable: a sample only covers the variables it downloaded. Each dataset keeps its
  latest sample.
- **Regridded stores** are not measured: their size on disk stays an estimate. The download is still measured.
- **Zarr + Icechunk** keeps two copies, so it counts twice.
- **Time** is the download alone, at the chosen connections. Waiting for the monthly quota is not included.
"""

DETAILS_CDS = """
- **No sample.** Every request waits in the Climate Data Store's queue, so there is nothing quick to measure.
- **No time estimate.** It depends on how busy the queue is.
- **The limit** is the dataset's own, checked with the CDS for free. Without a key, the app counts by itself.
- **Not GRIB?** The size is known once the first file arrives.
- **Peak** is the most space the job needs while it runs: some stores are written twice before one copy is freed.
"""


def show(host, source: str, plan: dict | None) -> None:
    show_pictures(host, "How the summary works", sections(source, plan),
                  DETAILS_CDS if source == "cds" else DETAILS_EDH)
