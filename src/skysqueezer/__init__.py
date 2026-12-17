"""SkySqueezer: plan, download and store weather and climate dataset subsets (Earth Data Hub, Copernicus CDS)."""

import os

# NumPy reads this once, when it is first imported. Its huge pages (on by default on Linux) make the kernel compact
# memory inside every large allocation when little memory is free: on a busy shared server one unit of a job then took
# over 19 minutes instead of 90 s. Set NUMPY_MADVISE_HUGEPAGE=1 to have them back.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

try:
    from ._version import __version__  # written by packaging/build.sh (CI sets the release number)
except ImportError:
    __version__ = "1.0.0"
