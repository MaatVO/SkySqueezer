# ARCO-ERA5 pipeline

[ARCO-ERA5](https://github.com/google-research/arco-era5) is ERA5 as Zarr on Google Cloud Storage, prepared by
Google Research. It is public: no key, no quota. The pipeline is the one of
[Earth Data Hub](earth-data-hub.md) (same planner, engine and processor); this page covers what is different.

## Datasets

The bucket has no catalogue, so the app lists its datasets itself, in
[sources/arco.py](../src/skysqueezer/sources/arco.py).

| Dataset | Content | Chunk |
|---|---|---|
| `arco-era5-single-and-pressure-levels` | 262 surface variables, and 11 variables on 37 pressure levels | 1 hour × all 37 levels × globe |
| `arco-era5-model-levels` | 14 variables on the 137 model levels | 1 hour × 18 levels × globe |

Both are hourly on the 0.25° grid from 1940. Not offered: the older versions of these stores, and the raw stores
(`co/`), whose spectral and reduced Gaussian fields are not on a latitude/longitude grid.

## When to use it

A chunk is one hour of the whole globe, so the cost follows the number of hours, not the size of the area.

- **Good for** many variables or levels, large areas, short periods, model levels, and working without a key.
- **Slow for** long series of a small area: each hour is a download of its own. A year of one surface variable is
  8,760 chunks and up to about 20 GB, however small the area. Earth Data Hub, whose chunks are long in time, needs
  far less for that.

## Metadata

The stores are Zarr v2. `arco.to_v3` translates their `.zmetadata` into the Zarr v3 form the rest of the app reads;
the chunks keep their v2 names (`temperature/1012086.0.0.0`). It also adds what the store does not say:

- the GRIB parameter id of each variable ([arco_params.py](../src/skysqueezer/sources/arco_params.py)), for the
  variable's description;
- which variables are totals over the past hour (precipitation, radiation…), so that their default daily or monthly
  statistic is the sum.

**Time axis.** It runs from 1900 to 2050, mostly without data. The attributes `valid_time_start`, `valid_time_stop`
and `valid_time_stop_era5t` say which days hold data. `Dataset` cuts the axis after the last of them and starts
selections at the first. Days after `valid_time_stop` are preliminary (ERA5T): the plan warns when a period
includes them.

## Reading a part of a chunk

A chunk of 37 levels is about 85 MB, and a job often wants one level. Its bytes are one Blosc frame: a header, a
table of offsets, and blocks of 512 kB compressed independently, in the order level, latitude, longitude.
[partial.py](../src/skysqueezer/partial.py) uses that:

1. The planner lists the bytes of the uncompressed chunk that the selected levels and rows cover
   (`Plan.slices`), when that leaves out at least 1 MB.
2. The engine reads the header and table with an HTTP range request, then only the blocks that hold those bytes.
   One level costs about 2.5 MB.
3. The blocks are kept in the temporary folder as a smaller, valid Blosc frame with a note of which blocks they
   are. The processor decodes only the rows it is working on, from whole and partial chunks alike.

If the server ignores ranges, or most of the chunk is needed, the whole chunk is downloaded. If Google replaces a
chunk between two range requests (its `x-goog-generation` changes), that chunk is started over, so old and new
bytes are never mixed.

## Units and memory

With Earth Data Hub, a unit follows the source's time chunks. Here that would mean one commit per hour, so a unit
holds up to 720 hours, fewer (never under 24) when that would download more than about 4 GB. Its size depends on
the variables, levels and area only.

A monthly mean of the globe needs all its hours at once, which does not fit in memory. The processor then works in
bands of rows (`VarPlan.band`), sized to the job's memory budget. A period with many levels can also need much
temporary disk space, since its hours are all downloaded before it is averaged: the plan warns when that exceeds
**Max temporary (GB)**.

## Estimates

Without a sample, the download is estimated as 56% of the uncompressed blocks. **Measure on a sample** replaces that
with a measurement; it downloads up to 40 chunks, fewer when they are large (about 300 MB in all), and the job
reuses them.

The values are ERA5's own, bit for bit. Earth Data Hub rounds to 13 significant bits, so the same selection
compresses less here: turn off **Lossless** in Output for smaller files.
