# The cell bounds, overlaps and normalisation follow weatherbench2/regridding.py of WeatherBench 2
# (https://github.com/google-research/weatherbench2), Copyright 2023 Google LLC, licensed under the Apache License,
# Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Changes: NumPy instead of JAX, weights applied to parts
# of a field, regional grids in any order.
"""First-order conservative regridding between rectangular latitude/longitude grids (Jones 1999, as in WeatherBench 2).

A cell of the new grid is the average of the source cells it covers, weighted by the area they share. On such grids
that area is a longitude overlap times a difference of sin(latitude), so the weights are two small matrices. Missing
values are left out of the average; a cell with too little valid area (``min_valid``) is missing.

Codes and directions cannot be averaged (soil type 3 and 5 do not make 4; 350° and 10° do not make 180°): those
variables take the source cell nearest to the new cell's centre.
"""

import numpy as np

STEPS = (0.5, 1.0, 1.5, 2.5, 5.0)  # offered spacings, in degrees; all reach both poles
# soil type, low/high vegetation type, precipitation type; the orientation of hills, an angle in radians
CODES = {"slt", "tvl", "tvh", "ptype", "anor"}
DIRECTION_UNITS = {"degree true", "degrees true", "degree", "degrees", "deg"}
SLAB_VALUES = 1 << 24  # source values regridded at once (64 MB of float32)


def averages(name: str, attrs: dict) -> bool:
    """Whether a variable can be averaged over an area (not a code or a direction)."""
    return (attrs.get("GRIB_shortName") or attrs.get("GRIB_cfVarName") or name) not in CODES and name not in CODES \
        and str(attrs.get("units", "")).strip().lower() not in DIRECTION_UNITS


def target_axes(step: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres of the global grid with this spacing: north to south from pole to pole, 0° eastwards (1.5°:
    121 × 240, the grid of WeatherBench 2 and of the Climate Data Store)."""
    n = round(180 / step)
    return np.round(90 - np.arange(n + 1) * step, 6), np.round(np.arange(2 * n) * step, 6)


def spacing(x) -> float:
    """Typical distance between neighbouring coordinates, in degrees."""
    x = np.sort(np.asarray(x, dtype="f8"))
    return float(np.median(np.diff(x))) if len(x) > 1 else 0.0


def _lat_bounds(lat) -> tuple[np.ndarray, np.ndarray]:
    """South and north edge of each cell: halfway between centres, the pole for the outermost cells reaching it."""
    order = np.argsort(lat)
    x = np.asarray(lat, dtype="f8")[order]
    mid = (x[1:] + x[:-1]) / 2
    d0, d1 = x[1] - x[0], x[-1] - x[-2]
    first = -90.0 if x[0] + 90 < 0.99 * d0 else x[0] - d0 / 2
    last = 90.0 if 90 - x[-1] < 0.99 * d1 else x[-1] + d1 / 2
    lo, hi = np.empty(len(x)), np.empty(len(x))
    lo[order], hi[order] = np.r_[first, mid], np.r_[mid, last]
    return lo, hi


def _lon_bounds(lon) -> tuple[np.ndarray, np.ndarray]:
    """West and east edge of each cell, increasing eastwards from the western end of the grid (so possibly past
    360°). A column given twice (-180° and 180°) gets an empty cell the second time."""
    lon = np.asarray(lon, dtype="f8") % 360.0
    x, keep = np.unique(np.round(lon, 6), return_index=True)
    gaps = np.diff(np.r_[x, x[0] + 360.0])
    k, step = int(np.argmax(gaps)), float(np.median(gaps))
    around = gaps[k] < 1.5 * step
    if not around:  # regional: start after the gap
        x, keep = np.r_[x[k + 1:], x[:k + 1] + 360.0], np.r_[keep[k + 1:], keep[:k + 1]]
    mid = (x[1:] + x[:-1]) / 2
    if around:
        seam = (x[-1] + x[0] + 360.0) / 2
        edges = np.r_[seam - 360.0, mid, seam]
    else:
        edges = np.r_[x[0] - (x[1] - x[0]) / 2, mid, x[-1] + (x[-1] - x[-2]) / 2]
    lo, hi = np.zeros(len(lon)), np.zeros(len(lon))
    lo[keep], hi[keep] = edges[:-1], edges[1:]
    return lo, hi


def _overlap(lo, hi, src_lo, src_hi, measure=lambda x: x) -> np.ndarray:
    """Shared length of every (new cell, source cell) pair."""
    a, b = np.maximum(lo[:, None], src_lo[None]), np.minimum(hi[:, None], src_hi[None])
    return np.where(b > a, measure(b) - measure(a), 0.0)


def _sin(deg):
    return np.sin(np.radians(deg))


def _one_hot(dist: np.ndarray) -> np.ndarray:
    w = np.zeros(dist.shape, dtype=np.float32)
    w[np.arange(len(dist)), dist.argmin(axis=1)] = 1
    return w


def _taps(w: np.ndarray) -> list[tuple]:
    """A weight matrix as a few (source position, weight) per new cell: nearly all of it is zeros."""
    n = int((w > 0).sum(axis=1).max())
    at = np.argsort(w <= 0, axis=1, kind="stable")[:, :n]
    return list(zip(at.T, np.take_along_axis(w, at, axis=1).T))


def _weigh(x: np.ndarray, rows: list, cols: list) -> np.ndarray:
    """Weighted sums of the fields ``x``: along the latitudes, then along the longitudes."""
    y = sum(x[:, at] * w[:, None] for at, w in rows)
    return sum(y[..., at] * w for at, w in cols)


class Regridder:
    """Weights from a source grid (1-D centres, any order) to the cells centred on ``lat`` × ``lon``. Cells the source
    does not cover completely are dropped: ``lat`` and ``lon`` are what is left. A cell is missing where less than
    ``min_valid`` (0-1) of its area has data; 0: only where nothing has."""

    def __init__(self, src_lat, src_lon, lat, lon, step: float, min_valid: float = 0.0):
        self.min_valid = min_valid
        src_lat, src_lon = np.asarray(src_lat, dtype="f8"), np.asarray(src_lon, dtype="f8")
        lat, lon = np.asarray(lat, dtype="f8"), np.asarray(lon, dtype="f8")
        lo, hi = np.maximum(lat - step / 2, -90), np.minimum(lat + step / 2, 90)
        wy = _overlap(lo, hi, *_lat_bounds(src_lat), _sin)
        full = np.isclose(wy.sum(axis=1), _sin(hi) - _sin(lo), rtol=1e-3, atol=0)
        lat, wy = lat[full], wy[full]
        e = lon % 360.0
        west, east = _lon_bounds(src_lon)
        wx = sum(_overlap(e - step / 2 + k, e + step / 2 + k, west, east) for k in (-360, 0, 360))
        full = np.isclose(wx.sum(axis=1), step, rtol=1e-3, atol=0)
        lon, wx = lon[full], wx[full]
        self.step, self.lat, self.lon = step, lat, lon
        self.mean = tuple((w / w.sum(axis=1, keepdims=True)).astype(np.float32) for w in (wy, wx))
        if not len(lat) or not len(lon):
            self.rows = self.cols = np.array([], dtype=int)
            return
        self.nearest = (_one_hot(np.abs(lat[:, None] - src_lat[None])),
                        _one_hot(np.abs((lon[:, None] - src_lon[None] + 180) % 360 - 180)))
        self.rows = np.flatnonzero(wy.any(axis=0))  # source rows and columns the new cells need
        self.cols = np.flatnonzero(wx.any(axis=0))

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.lat), len(self.lon)

    def part(self, a: np.ndarray, rows, cols, average: bool = True):
        """What the source cells ``rows`` × ``cols`` (values ``a``, with any leading dimensions) add to the new cells:
        (new rows, new columns, weighted sum, weight of the valid values), or None when they touch none."""
        wy, wx = self.mean if average else self.nearest
        wy, wx = wy[:, rows], wx[:, cols]
        i, j = np.flatnonzero(wy.any(axis=1)), np.flatnonzero(wx.any(axis=1))
        if not len(i) or not len(j):
            return None
        wy, wx = wy[i], wx[j]
        ty, tx = _taps(wy), _taps(wx)
        flat = a.reshape(-1, *a.shape[-2:])
        total = np.empty((len(flat), len(i), len(j)), dtype=np.float32)
        weight = np.empty_like(total)
        every = wy.sum(axis=1)[:, None] * wx.sum(axis=1)[None]
        n = max(1, SLAB_VALUES // max(1, flat[0].size))
        for s in range(0, len(flat), n):
            x = flat[s:s + n]
            bad = np.isnan(x)
            if bad.any():
                total[s:s + n] = _weigh(np.where(bad, np.float32(0), x), ty, tx)
                weight[s:s + n] = _weigh((~bad).astype(np.float32), ty, tx)
            else:
                total[s:s + n] = _weigh(x, ty, tx)
                weight[s:s + n] = every
        shape = (*a.shape[:-2], len(i), len(j))
        return i, j, total.reshape(shape), weight.reshape(shape)

    def apply(self, a: np.ndarray, average: bool = True) -> np.ndarray:
        """Whole source fields ``(..., lat, lon)`` on the new grid."""
        ny, nx = a.shape[-2:]
        out = Accumulator(self, [np.arange(ny)], len(self.lat), a.shape[:-2])
        return next(values for _, values in out.add(0, self.part(a, np.arange(ny), np.arange(nx), average)))


class Accumulator:
    """New rows of one field, built from parts of the source and handed out in blocks of ``block`` rows as soon as
    the last part that touches them is in. ``parts``: the source rows of each part, in the order they are added."""

    def __init__(self, rg: Regridder, parts: list, block: int, lead: tuple = ()):
        self.rg, self.lead, self.buf = rg, lead, {}
        # a row of either weight set: the nearest cell is always one of the averaged ones
        last = np.zeros(len(rg.lat), dtype=int)
        for k, rows in enumerate(parts):
            last[rg.mean[0][:, rows].any(axis=1)] = k
        self.blocks = [(s, min(s + block, len(last))) for s in range(0, len(last), block)]
        self.due = [int(last[s:e].max()) for s, e in self.blocks]

    def add(self, k: int, part):
        """Add part ``k``; yields (rows, values) of every block it completes."""
        if part is not None:
            i, j, total, weight = part
            for b, (s, e) in enumerate(self.blocks):
                m = (i >= s) & (i < e)
                if not m.any():
                    continue
                if b not in self.buf:
                    shape = (*self.lead, e - s, len(self.rg.lon))
                    self.buf[b] = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
                at = (..., (i[m] - s)[:, None], j[None, :])
                self.buf[b][0][at] += total[..., m, :]
                self.buf[b][1][at] += weight[..., m, :]
        for b, (s, e) in enumerate(self.blocks):
            if self.due[b] == k and b in self.buf:
                total, weight = self.buf.pop(b)
                with np.errstate(invalid="ignore", divide="ignore"):
                    total /= weight
                total[weight < self.rg.min_valid - 1e-5] = np.nan  # float32 weights: exactly the minimum is enough
                yield slice(s, e), total
