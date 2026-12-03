"""The "How regridding works" pop-up: what ``regrid`` does, in pictures, for readers who are not weather experts.

Every drawing is ``W`` units wide, so two fit side by side and one fills a phone. In all of them a white outline is a
cell of the new grid, and brighter blue is a higher value."""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, pi, radians, sin

import numpy as np
from nicegui import ui

from ..regrid import Regridder, target_axes
from .theme import ACCENT, MUTED, SELECTED, SURFACE, SURFACE_2, TEXT

W, H = 380, 160
FINE = 0.25  # the example's source grid: ERA5
RAMP = ("#232b37", "#26364f", "#294368", "#2f5488", "#3868ad", "#427cd6", "#4c8dff", "#86b2ff", "#c9dcff")

CSS = """<style>
.rg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 36px 32px; width: 100%; }
.rg-fig { margin: 0; min-width: 0; }
.rg-fig svg { display: block; width: 100%; height: auto; }
.rg-fig h3 { font-size: var(--edh-fs-md); font-weight: 500; line-height: 1.4; letter-spacing: normal; margin: 0 0 12px; }
.rg-fig figcaption { color: var(--edh-muted); font-size: var(--edh-fs-sm); line-height: 1.5; margin-top: 10px; }
.rg-fig code { font-family: 'Roboto Mono', monospace; color: var(--edh-text); overflow-wrap: anywhere; }
</style>"""


@dataclass
class Figure:
    title: str
    drawing: str
    caption: str

    def html(self) -> str:
        return (f'<figure class="rg-fig"><h3>{self.title}</h3>{self.drawing}'
                f'<figcaption>{self.caption}</figcaption></figure>')


# ---------------------------------------------------------------- drawing helpers
def _svg(label: str, body: str, h: float = H) -> str:
    return (f'<svg viewBox="0 0 {W} {h:g}" role="img" aria-label="{label}" font-size="13" fill="{TEXT}">{body}</svg>')


def _rect(x, y, w, h, fill=SURFACE_2, stroke=MUTED, width=0.6, more="") -> str:
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" {more}/>')


def _new(x, y, w, h, fill="none") -> str:
    """A cell of the new grid."""
    return _rect(x, y, w, h, fill, TEXT, 2.5)


def _text(x, y, s, fill=TEXT, anchor="middle", size=13, more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" {more}>{s}</text>'


def _arrow(x0, y0, x1, y1) -> str:
    n = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1)
    dx, dy = 7 * (x1 - x0) / n, 7 * (y1 - y0) / n
    return (f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}M{x1 - dx + dy * .7:.1f} {y1 - dy - dx * .7:.1f}L{x1:.1f} {y1:.1f}'
            f'L{x1 - dx - dy * .7:.1f} {y1 - dy + dx * .7:.1f}" fill="none" stroke="{MUTED}" stroke-width="1.5"/>')


# ---------------------------------------------------------------- the drawings
def _storm(lat, lon) -> np.ndarray:
    """A made-up tropical storm (mm of rain) around 15° N, 60° W."""
    y, x = np.meshgrid(lat - 15.0, lon - 300.0, indexing="ij")
    r, a = np.hypot(x, y * 1.15), np.arctan2(y, x)
    arms = np.clip(np.cos(2 * (a - 1.5 * np.log(r + 0.3))), 0, None) ** 2 * np.exp(-((r - 2.6) / 2.6) ** 2)
    return (95 * np.exp(-((r - 0.8) / 0.45) ** 2) + 48 * arms).astype(np.float32)


def _field(values, lat, lon, step: float, line: str = "") -> str:
    """Cells of a field on the window 10-20° N, 70-50° W, one path per shade."""
    k = W / 20
    shade = np.clip((np.sqrt(np.clip(values, 0, None) / 125) * len(RAMP)).astype(int), 0, len(RAMP) - 1)
    paths = [""] * len(RAMP)
    for i, la in enumerate(lat):
        j = 0
        while j < len(lon):
            n = j + 1
            while not line and n < len(lon) and shade[i, n] == shade[i, j]:
                n += 1
            x, y, w = (lon[j] - step / 2 - 290) * k, (20 - la - step / 2) * k, (n - j) * step * k
            if x < W and x + w > 0 and y < W / 2 and y + step * k > 0:
                h, w = (step * k, w) if line else (step * k + 0.6, w + 0.6)  # overlap: no seams between cells
                paths[shade[i, j]] += f"M{x:.4g} {y:.4g}h{w:.4g}v{h:.4g}h-{w:.4g}z"
            j = n
    return "".join(f'<path d="{d}" fill="{c}" {line}/>' for c, d in zip(RAMP, paths) if d)


@lru_cache
def _storms(step: float) -> tuple[str, str, float, float]:
    """The storm on the source grid and on the new one, regridded for real, and the highest value of each."""
    lat, lon = np.arange(28, 1.9, -FINE), np.arange(282, 318.1, FINE)
    fine = _storm(lat, lon)
    new_lat, new_lon = target_axes(step)
    rg = Regridder(lat, lon, new_lat, new_lon, step)
    new = rg.apply(fine)
    return (_svg("A storm on the fine grid, with sharp detail", _field(fine, lat, lon, FINE), W / 2),
            _svg("The same storm on the new grid, in larger cells",
                 _field(new, rg.lat, rg.lon, step, f'stroke="{SURFACE}" stroke-width="1"'), W / 2),
            float(fine.max()), float(new.max()))


def _average() -> str:
    c, x0, y0 = 20, 2, 10
    cells = "".join(_rect(x0 + j * c, y0 + i * c, c, c, ACCENT if (i, j) == (1, 4) else SURFACE_2)
                    for i in range(7) for j in range(7))
    return _svg("36 mm of rain in one small cell: keeping only the centre value gives 0 mm, averaging gives 1 mm",
                cells + _text(x0 + 4.5 * c, y0 + 1.5 * c + 4, "36", SURFACE, size=12, more='font-weight="700"')
                + f'<circle cx="{x0 + 3.5 * c}" cy="{y0 + 3.5 * c}" r="4" fill="{TEXT}"/>'
                + _new(x0 + c / 2, y0 + c / 2, 6 * c, 6 * c)
                + _arrow(152, 62, 190, 42) + _arrow(152, 98, 190, 118)
                + _new(202, 14, 52, 52, RAMP[0]) + _text(266, 37, "0 mm", anchor="start", size=16)
                + _text(266, 55, "centre only", MUTED, "start")
                + _new(202, 94, 52, 52, RAMP[2]) + _text(266, 117, "1 mm", anchor="start", size=16)
                + _text(266, 135, "average", MUTED, "start"))


def _shared() -> str:
    c, x0, y, h = 28, 8, 50, 56
    a, b = SELECTED, "#3868ad"
    left, mid, right = x0 + c / 2, x0 + 6.5 * c, x0 + 12.5 * c
    body = _rect(x0, y, 13 * c, h, SURFACE_2, "none") + _rect(left, y, mid - left, h, a, "none") \
        + _rect(mid, y, right - mid, h, b, "none")
    for k in range(13):
        body += _rect(x0 + k * c, y, c, h, "none")
        if k in (0, 6, 12):
            for side in {0: (0.75,), 6: (0.25, 0.75), 12: (0.25,)}[k]:
                body += _text(x0 + (k + side) * c, y + h / 2 + 5, "½", size=12)
        else:
            body += _text(x0 + (k + 0.5) * c, y + h / 2 + 5, "1")
    return _svg("Two new cells side by side: the small cell on their border counts half in each",
                body + _new(left, y - 7, mid - left, h + 14) + _new(mid, y - 7, right - mid, h + 14)
                + _text((left + mid) / 2, 30, "new cell") + _text((mid + right) / 2, 30, "its neighbour"))


def _globe() -> str:
    cx, cy, r, tilt = 100, 80, 76, radians(28)

    def at(lat, lon):
        p, q = radians(lat), radians(lon)
        return (cx + r * cos(p) * sin(q), cy - r * (cos(tilt) * sin(p) - sin(tilt) * cos(p) * cos(q)),
                sin(tilt) * sin(p) + cos(tilt) * cos(p) * cos(q) >= 0)

    def line(points):
        d, pen = "", "M"
        for x, y, seen in (at(*p) for p in points):
            d += f"{pen}{x:.1f} {y:.1f}" if seen else ""
            pen = "L" if seen else "M"
        return d

    def cell(lat, fill):
        edge = [(lat - 7.5, q) for q in np.linspace(-7.5, 7.5, 7)] + [(lat + 7.5, q) for q in np.linspace(7.5, -7.5, 7)]
        return f'<path d="{line(edge)}z" fill="{fill}" stroke="{TEXT}" stroke-width="2"/>'

    grid = "".join(line([(la, q) for q in range(-180, 181, 5)]) for la in np.arange(-82.5, 90, 15))
    grid += "".join(line([(la, lo) for la in np.arange(-82.5, 83, 5)]) for lo in np.arange(-172.5, 180, 15))
    out = (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{SURFACE_2}" stroke="{MUTED}"/>'
           f'<path d="{grid}" fill="none" stroke="{MUTED}" stroke-width=".6"/>' + cell(60, ACCENT) + cell(0, ACCENT))
    for lat, share, where in ((60, "½", "at 60° north"), (0, "1", "at the equator")):
        x, y, _ = at(lat, 8)
        out += (f'<path d="M{x + 3:.1f} {y:.1f}H204" stroke="{TEXT}" stroke-width="1" stroke-dasharray="3 3"/>'
                + _text(212, y + 6, f"counts {share}", anchor="start", size=16) + _text(212, y + 24, where, MUTED, "start"))
    return _svg("On the globe, a cell at 60 degrees north has half the area of one at the equator, and counts half", out)


def _gaps(min_valid: float) -> str:
    s, gap, y = 62, 16, 26
    out = (f'<defs><pattern id="rg-none" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           f'<rect width="7" height="7" fill="{SURFACE}"/><path d="M0 0V7" stroke="{MUTED}" stroke-width="1.6"/></pattern></defs>')
    for k, share in enumerate((100, 75, 50, 25, 10)):
        x, ok = 3 + k * (s + gap), share >= min_valid
        out += _rect(x, y, s, s, "url(#rg-none)", "none")
        # a wavy shore over one whole wave: exactly this share of the cell is sea
        amp = min(4, s * share / 100, s * (100 - share) / 100)
        shore = "".join(f"L{x + s * share / 100 + amp * sin(2 * pi * t / 16):.1f} {y + s * t / 16:.1f}" for t in range(17))
        out += f'<path d="M{x} {y}{shore}L{x} {y + s}z" fill="{ACCENT if ok else SELECTED}"/>' + _new(x, y, s, s)
        out += _text(x + s / 2, y - 10, f"{share}%", MUTED)
        out += _text(x + s / 2, y + s + 24, "15 °C" if ok else "NaN", TEXT if ok else MUTED, size=15)
    out += _rect(3, 138, 14, 14, ACCENT, "none") + _text(24, 150, "sea at 15 °C", MUTED, "start")
    out += _rect(130, 138, 14, 14, "url(#rg-none)", "none") + _text(151, 150, "no data", MUTED, "start")
    return _svg(f"Cells with less than {min_valid:g}% of their area holding data become NaN, the others get 15 °C", out)


def _day() -> str:
    c, out = 42, ""
    for y, hour, a, b in ((28, "09:00", 8, 0), (94, "15:00", 0, 6)):
        out += _text(0, y + 26, hour, MUTED, "start")
        for k, v in enumerate((a, b)):
            out += _rect(50 + k * c, y, c, c, RAMP[v // 2]) + _text(50 + (k + 0.5) * c, y + 26, v, size=15)
        m = (a + b) // 2
        out += _arrow(142, y + c / 2, 172, y + c / 2) + _new(182, y, c, c, RAMP[m // 2]) + _text(182 + c / 2, y + 26, m, size=15)
        out += _arrow(234, y + c / 2, 292, 82 + (-8 if y < 60 else 8))
    out += _new(304, 61, c, c, RAMP[2]) + _text(304 + c / 2, 87, "4", size=15)
    out += _text(92, 16, "small cells", MUTED) + _text(203, 16, "average", MUTED) + _text(325, 49, "daily max", MUTED)
    return _svg("Averages of 4 and 3 at two hours give a daily maximum of 4, although one small cell reached 8", out)


def _nearest() -> str:
    c, y, out = 36, 14, ""

    def compass(x, y, deg):
        dx, dy = 12 * sin(radians(deg)), -12 * cos(radians(deg))
        return _arrow(x - dx, y - dy, x + dx, y + dy).replace(MUTED, TEXT)

    soil = ((3, 3, 3), (3, 5, 5), (3, 5, 5))
    waves = ((350, 345, 340), (355, 10, 350), (5, 15, 20))
    for x0, values, name in ((2, soil, "soil type"), (204, waves, "wave direction")):
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                x, yy = x0 + j * c, y + i * c
                out += _rect(x, yy, c, c, RAMP[3] if v == 5 and name == "soil type" else SURFACE_2)
                out += _text(x + c / 2, yy + 23, v) if values is soil else compass(x + c / 2, yy + c / 2, v)
        out += _rect(x0 + c, y + c, c, c, "none", ACCENT, 3)
        x = x0 + 3 * c + 30
        out += _arrow(x0 + 3 * c + 5, y + 1.5 * c, x - 4, y + 1.5 * c)
        out += _new(x, y + c, c, c, RAMP[3] if values is soil else SURFACE_2)
        out += _text(x + c / 2, y + c + 23, 5) if values is soil else compass(x + c / 2, y + 1.5 * c, 10)
        out += _text(x0 + 1.5 * c, y + 3 * c + 24, name, MUTED)
    return _svg("For soil types and directions the new cell takes the value of the small cell at its centre", out)


def _box() -> str:
    c, x0, y0 = 38, 2, 4
    bx0, by0, bx1, by1 = 50, 30, 208, 128  # the box drawn by the user
    cells, kept = "", ""
    for i in range(4):
        for j in range(6):
            x, y = x0 + j * c, y0 + i * c
            inside = bx0 <= x + c / 2 <= bx1 and by0 <= y + c / 2 <= by1
            cells += "" if inside else _rect(x, y, c, c)
            kept += _new(x, y, c, c, SELECTED) if inside else ""
            kept += f'<circle cx="{x + c / 2}" cy="{y + c / 2}" r="2.5" fill="{TEXT if inside else MUTED}"/>'
    return _svg("New cells whose centre is inside the box are saved whole", cells + kept
                + _rect(bx0, by0, bx1 - bx0, by1 - by0, "none", ACCENT, 3, 'stroke-dasharray="7 5"')
                + f'<path d="M252 58h24" stroke="{ACCENT}" stroke-width="3" stroke-dasharray="7 5"/>'
                + _text(286, 62, "your box", anchor="start")
                + _new(255, 84, 18, 18, SELECTED) + _text(286, 98, "saved", anchor="start"))


def _stores(step: float) -> str:
    lat, lon = target_axes(step)
    big = 124.0
    small = big * (len(lat) * len(lon) / (721 * 1440)) ** 0.5
    return _svg("Two squares, as large as the two grids: the new one is much smaller",
                _rect(40, 6, big, big, RAMP[3], "none") + _text(40 + big / 2, 151, f"{FINE:g}°", MUTED)
                + _new(270 - small / 2, 130 - small, small, small, RAMP[3]) + _text(270, 151, f"{step:g}°", MUTED))


# ---------------------------------------------------------------- the pop-up
def figures(step: float, min_valid: float) -> list[Figure]:
    """The pictures, with the grid spacing (degrees) and minimum valid data (%) chosen."""
    lat, lon = target_axes(step)
    fine, new, top, new_top = _storms(step)
    fewer = 721 * 1440 / (len(lat) * len(lon))
    suffix = f"_{step:g}deg".replace(".", "p")
    enough = f"You set {min_valid:g}%: with less data than that, the cell is NaN." if min_valid else \
        "You set 0%: any data at all is enough."
    return [
        Figure(f"Before: {FINE:g}°", fine, f"ERA5: 721 × 1440 cells for the globe. Storm peak: {top:.0f} mm."),
        Figure(f"After: {step:g}°", new, f"{len(lat)} × {len(lon)} cells. Same rain in total, lower peak: {new_top:.0f} mm."),
        Figure("Each new cell is an average", _average(), "Every small cell counts, so no rain is lost."),
        Figure("Cells on a border are shared", _shared(), "Half counts here, half next door (0.25° to 1.5°)."),
        Figure("Cells count by their real area", _globe(), "They get narrower towards the poles."),
        Figure("Gaps are left out", _gaps(min_valid), f"They never count as zero. {enough}"),
        Figure("First the average, then the daily value", _day(), "The daily maximum is 4, not the local 8."),
        Figure("Types and directions are not averaged", _nearest(), "The new cell copies the small cell at its centre."),
        Figure("Boxes keep whole cells", _box(), "A cell is saved when its centre is in your box."),
        Figure("The store gets smaller", _stores(step), f"About {fewer:.0f}× fewer values; the download stays the same. If you "
               f"save both grids, the new one's name ends in <code>{suffix}</code>."),
    ]


DETAILS = """
- **Coasts.** Fields with values everywhere, such as ERA5 air temperature, mix land and sea in a coastal cell. Download
  the land-sea mask (`lsm`) too if you need to tell them apart.
- **Totals with gaps.** Where part of a cell is missing, its value describes only the part with data. Multiplying it by
  the area of the whole cell gives too much.
- **Extremes.** Averaging lowers maxima and raises minima. To study them, save the original grid too.
- **Wind** is averaged as its east and north components. A speed computed from them afterwards is a bit lower than the
  average speed.
- **Boxes.** The data the saved cells need just outside your box is downloaded too.
- **Not available** for points, for grids without straight rows and columns of latitude and longitude (such as CERRA),
  for a grid as fine as the source or finer, and for both grids at once when extending a store.
- **The *Grid* setting of the Climate Data Store** (Area step) is different: the CDS estimates values between points
  before sending them. The download is smaller, but totals are not kept.
- **Method.** First-order conservative remapping, by
  [Jones (1999)](https://doi.org/10.1175/1520-0493(1999)127%3C2204:FASOCR%3E2.0.CO;2), as done in
  [WeatherBench 2](https://github.com/google-research/weatherbench2). The minimum valid data is an addition of this app.
"""


def show(host, step: float, min_valid: float) -> None:
    with host, ui.dialog() as dlg, ui.card().classes("edh-card gap-3").style("width:min(880px,94vw);max-width:94vw"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            ui.label("How regridding works").classes("edh-title").props("role=heading aria-level=2")
            ui.button(icon="close", on_click=dlg.close).props('flat round aria-label="Close"')
        with ui.scroll_area().classes("w-full h-[76vh]"), ui.column().classes("w-full gap-6 pr-3"):
            ui.html(CSS + '<div class="rg-grid">' + "".join(f.html() for f in figures(step, min_valid)) + "</div>",
                    sanitize=False).classes("w-full")
            with ui.expansion("Details and exceptions").classes("w-full"):
                ui.markdown(DETAILS).style("max-width:70ch")
    dlg.on("hide", lambda: dlg.delete())
    dlg.open()
