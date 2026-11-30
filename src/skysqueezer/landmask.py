"""Where the land is: a 0.25° land/sea mask for the sample size estimates (``sample.py``).

Land-only fields (ERA5-Land) and sea-only fields (ocean waves) leave the other cells empty, and Earth Data Hub stores
no chunk that is entirely empty. A chunk's size then follows its land (or sea) cells rather than its total cells, so
knowing where the land is lets a sample of a few chunks stand for the whole selection.

The data is the ERA5 land-sea mask (``lsm`` > 0.5) on its 721 x 1440 grid (90 to -90 N, 0 to 359.75 E), one bit per
cell, zlib-compressed. Generated using Copernicus Climate Change Service information (ERA5).
"""

import base64
import zlib
from functools import lru_cache

import numpy as np

NLAT, NLON, STEP = 721, 1440, 0.25
_DATA = (
    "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"
)


@lru_cache(maxsize=1)
def mask() -> np.ndarray:
    """(721, 1440) bool, True on land; row 0 is 90 N, column 0 is 0 E."""
    bits = np.frombuffer(zlib.decompress(base64.b64decode("".join(_DATA))), dtype=np.uint8)
    return np.unpackbits(bits)[:NLAT * NLON].reshape(NLAT, NLON).astype(bool)


def on_grid(lat, lon) -> np.ndarray:
    """Land (True) at each cell of a lat/lon grid, shape (len(lat), len(lon)): the nearest mask cell."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float) % 360.0
    i = np.clip(np.round((90.0 - lat) / STEP).astype(int), 0, NLAT - 1)
    j = np.round(lon / STEP).astype(int) % NLON
    return mask()[i][:, j]
