<div align="center">

<img src="docs/logo.svg" alt="A man sitting on the Earth squeezes the sun; its juice falls as pixels into a glass jar that fills up as a heatmap" width="200">

# SkySqueezer

### Squeeze the weather out of the sky, straight into a dataset.

**SkySqueezer** is a resumable downloader for weather and climate datasets from **Earth Data Hub**, the **Copernicus Climate Data Store** and **ARCO-ERA5** on Google Cloud. Pick the variables, the period, the area and the grid; get an analysis-ready **Icechunk** or **Zarr v3** store, through a web interface or the command line.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Zarr](https://img.shields.io/badge/Zarr-v3-orange)](https://zarr.dev/)
[![Icechunk](https://img.shields.io/badge/Storage-Icechunk-blue)](https://icechunk.io/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Build](https://img.shields.io/github/actions/workflow/status/MaatVO/SkySqueezer/build.yml?label=build)](.github/workflows/build.yml)
[![GitHub Release](https://img.shields.io/github/v/release/MaatVO/SkySqueezer)](https://github.com/MaatVO/SkySqueezer/releases)

[Sources](#data-sources) · [Features](#features) · [Installation](#installation) · [Getting Started](#getting-started) · [Climate Data Store](#climate-data-store) · [ARCO-ERA5](#arco-era5) · [CLI](#command-line-interface) · [Output](#output-formats) · [Architecture](#architecture) · [How it works](docs/README.md)

</div>

---

## Overview

**SkySqueezer** turns "I need these variables, over this region and period, at this resolution" into an analysis-ready dataset on your disk or your server, without pulling whole archives and without wasting your API allowance or your place in a queue.

It provides an interactive web interface, a command-line interface and a remote execution workflow over SSH.

Rather than downloading entire datasets, you define exactly what you need, see what it will cost before starting, select spatial and temporal subsets, configure aggregation and choose how the data is stored.

Downloads run as independent background jobs. They can be interrupted, resumed or monitored without keeping the browser open or keeping an SSH connection alive.

### Why?

Getting weather data for an analysis is rarely just "downloading a file". Each provider has its own API, its own limits and its own formats: Earth Data Hub counts every chunk against a monthly quota, the Climate Data Store queues every request and slows down clients that send too many. On top of that you need the right variables, a spatial subset, a time resolution, and a layout that is fast to read in Xarray.

SkySqueezer handles the provider side (requests, quotas, queues, retries, resuming) so you only describe the data you want.

## Data sources

Choose the source first; the catalogue, the API key and the download strategy follow it.

| | Earth Data Hub | Copernicus Climate Data Store | ARCO-ERA5 (Google Cloud) |
|---|---|---|---|
| Datasets | ERA5 single and pressure levels, ERA5-Land, daily and monthly products | Every CDS dataset: ERA5, ERA5-Land, CERRA, CARRA, derived products, CMIP6 and more | ERA5 hourly from 1940: surface, 37 pressure levels, 137 model levels |
| Access | Direct reads of Zarr chunks | Queued requests, produced by the CDS, then downloaded | Direct reads of public Zarr chunks, no key |
| Limit | 500,000 requests per month | A cost limit per request, and throttling of busy clients | None |
| Strategy | Fetch only the chunks the selection touches; track the quota | Pack the selection into the fewest requests the limits allow; never send one twice | Read only the needed levels and latitudes of each hourly chunk |
| Formats | Zarr | GRIB and NetCDF | Zarr |
| Best for | Long series, small areas | Everything else the CDS has | Many variables or levels, large areas, short periods |

## Features

### 🌍 Dataset discovery and selection

- Browse the Earth Data Hub, Climate Data Store and ARCO-ERA5 datasets from the same screen.
- Discover variables and pressure levels from live metadata (STAC and Zarr for Earth Data Hub, the dataset forms and constraints for the CDS).
- ERA5 single and pressure levels, ERA5-Land, CERRA, CARRA, daily and monthly statistics, projections and other derived products.
- Inspect available temporal and spatial coordinates before downloading.
- Combine several Earth Data Hub datasets into one store. In **Dataset**, add more datasets under *Combine with other datasets*; only datasets with the same projection, domain and resolution are accepted. **Variables** lists all their variables in one table with a *Dataset* column. In **Time**, a common period and time step sit on top, and each dataset has its own block: its period (the common one by default) and its statistics. A warning appears when the period reaches beyond a dataset's data; those steps stay empty (NaN) in the store. A variable present in two datasets gets the dataset's name as a suffix (`z_pressure_levels`). In a job file, list the datasets under `"parts"`.

### 📅 Flexible temporal selection

- Define custom start and end dates.
- Retrieve data at its original temporal resolution or resample it.
- Supported output frequencies:
  - Original resolution
  - Every N hours
  - Daily
  - Monthly
  - Yearly
- Configure aggregation independently for each variable:
  - Mean
  - Minimum
  - Maximum
  - Sum
  - First value
- Configure the day boundary using a custom UTC offset.

### 🗺️ Spatial subsetting

Choose exactly which geographical data you need:

- **Global:** download the entire spatial domain.
- **Bounding box:** select a latitude/longitude region.
- **Interactive map:** draw the geographical selection directly on the map.
- **Point extraction:** retrieve the nearest grid cell for a list of geographical coordinates.

Bounding-box selection is antimeridian-safe, making it suitable for regions crossing the ±180° longitude boundary.

### 🧮 Regridding

Save a coarser grid (0.5°, 1°, 1.5°, 2.5° or 5°) instead of the original one, or beside it as a second store. Each new cell is the average of the area it covers, so totals such as rainfall are kept (first-order conservative regridding, as in [WeatherBench 2](https://github.com/google-research/weatherbench2)). Available for rectangular latitude/longitude grids; see [storage](docs/storage.md#regridding).

### 📊 Download planning and cost estimation

Understand the cost of a download before starting it.

The planning engine estimates:

- Number of API requests (source chunks on Earth Data Hub, queued requests on the CDS).
- Expected download size.
- Expected output size.
- Remaining monthly API quota (Earth Data Hub).
- The cost of each CDS request against the dataset's limit, priced for free by the CDS itself.
- Estimated storage requirements.

For Earth Data Hub and ARCO-ERA5 jobs, an optional sampling operation downloads a selection of real source chunks to measure actual transfer speeds, compression ratios and output sizes, and recommends a number of parallel connections. On Earth Data Hub it uses real API requests and requires explicit confirmation.

### ⚡ Resumable background downloads

Downloads are designed to be robust, even when working with large datasets or unreliable connections.

- Jobs execute independently of the web interface.
- Close your browser or disconnect from SSH without stopping a download.
- Pause, resume and cancel running jobs.
- Monitor progress, transfer rates, estimated completion time and API usage.
- Dynamically change the number of parallel connections.
- Recover interrupted jobs without downloading already committed chunks again.

Each download is organized into processing units aligned with the source data's chunk structure (Earth Data Hub, ARCO-ERA5) or with the requests sent (CDS).

Every completed unit is committed to Icechunk, providing a reliable checkpoint for recovery.

### 🧊 Modern scientific storage

SkySqueezer uses [Icechunk](https://icechunk.io/) as its transactional storage layer and supports exporting datasets to standard [Zarr v3](https://zarr.dev/) stores.

Features include:

- Chunk-aligned downloads.
- Transactional commits.
- Resumable processing.
- Configurable chunk layouts.
- Optional sharding.
- Multiple compression codecs.
- Float32 and Float64 output.
- Optional bit-rounding for reduced storage requirements.
- Consolidated metadata for convenient Xarray access.

### 🔌 Remote execution over SSH

Run the application on a remote Linux server and access it through your local browser.

The integrated SSH workflow provides:

- SSH key, agent and password authentication.
- Compatibility with existing `~/.ssh/config` aliases.
- Support for `ProxyJump`, custom ports and certificates.
- Automatic SSH tunnelling and port selection.
- Remote background job management.
- Independent execution on multiple servers.

The interface runs locally on your computer, while computation, API keys, downloads and output files remain on the remote machine.

### 🖥️ Cross-platform standalone application

SkySqueezer can be distributed as a standalone executable.

Pre-built releases are provided through GitHub Releases for:

- Linux
- macOS
- Windows

The packaged application checks for new releases at start-up and asks before installing one; release checksums are verified before installation.

---

## Installation

### Option 1 — Standalone application (recommended)

Download the latest executable for your operating system from:

**[GitHub Releases](https://github.com/MaatVO/SkySqueezer/releases)**

Launch the application:

```bash
./sks-dl
```

On Windows, launch the downloaded executable.

The command is `sks-dl` (`edh-dl` before the SkySqueezer rename). Existing installs keep their `edh-dl` folders, so jobs, keys and servers keep working.

The application opens a connection page in your browser, where you can select a remote server or run everything locally.

### Option 2 — Install from source

Requirements:

- Python 3.12 or newer.
- [uv](https://docs.astral.sh/uv/).

Clone the repository:

```bash
git clone https://github.com/MaatVO/SkySqueezer.git

cd SkySqueezer
```

Install dependencies:

```bash
uv sync
```

Start the application:

```bash
uv run sks-dl serve
```

### Option 3 — Install as a Python tool

If you already have the repository locally:

```bash
uv tool install /path/to/SkySqueezer
```

Then launch it using:

```bash
sks-dl
```

---

## Getting Started

The first time you open the application, it offers a short guided tour of the whole procedure, from the SSH connection to the download. You can skip it, and replay it at any time from **Tour** in the top bar.

### 1. Configure your API keys

Obtain an API key from [Earth Data Hub](https://earthdatahub.destine.eu/), the [Climate Data Store](https://cds.climate.copernicus.eu/), or both. ARCO-ERA5 needs no key: skip this step if you only use that source.

You can configure it through the application's **Keys** tab or using the CLI:

```bash
sks-dl keys add my-key
```

Keys are stored locally in:

```text
~/.config/sks-dl/keys.json
```

The application also supports reading credentials from `~/.netrc`:

```text
machine data.earthdatahub.destine.eu
login YOUR_USERNAME
password YOUR_API_KEY
```

API keys are never written into job specifications or output metadata. Only the associated key name is recorded.

Keys for the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) (CDS) can be added the same way, in their own group of the **Keys** tab or with `sks-dl keys add NAME --source cds`. The app also reads the token from `~/.cdsapirc` (the file the `cdsapi` package uses). Checking a CDS key is free. See [Climate Data Store](#climate-data-store) for how CDS downloads differ.

### 2. Select your dataset

Choose the source first, at the top of the **Dataset** section: **Earth Data Hub**, **Climate Data Store** or **ARCO-ERA5**. The catalogue, the selected dataset and the API key in the top bar then follow that source; each source remembers its own selection.

Browse the datasets of that source.

Select the dataset and the variables you want to retrieve.

For pressure-level products, you can also select the required pressure levels.

### 3. Configure your selection

Define:

- Temporal range.
- Temporal resolution and aggregation.
- Spatial domain.
- Output variables and pressure levels.

The application will retrieve the necessary catalogue metadata and prepare a download plan.

### 4. Review the download plan

Before starting, inspect:

- Estimated number of requests.
- Expected download size.
- Expected output size.
- API quota consumption.

Optionally run a sampling operation to benchmark actual transfer performance.

### 5. Configure storage

Select your preferred output format and configure:

- Chunk layout.
- Compression codec.
- Compression level.
- Sharding.
- Data type.
- Optional bit-rounding.
- Additional global metadata.

### 6. Start and monitor the job

Start the download and monitor its progress through the **Jobs** tab.

You can pause, resume, cancel or adjust the parallel connections of a running job. **Max workers** limits the CPU cores a job may use (running or paused), for servers shared with other work.

Jobs remain available when you reconnect to the application.

---

## Remote Execution

SkySqueezer supports two approaches to remote execution.

### A. Using the desktop application

The recommended workflow is to run the standalone application on your local computer.

1. Launch `sks-dl`.
2. Open the connection page.
3. Select an SSH host or enter a server address.
4. Authenticate using your SSH key, agent or password.
5. Start working through the browser interface.

The first connection automatically prepares the required Python environment on the remote server.

The server does not need a manually installed copy of the application.

The application creates an environment under:

```text
~/.local/share/sks-dl
```

It installs the required dependencies once and subsequently transfers only the application code when updates are necessary.

Existing SSH configuration is respected, including aliases, users, ports, keys and ProxyJump settings.

### B. Using the SSH launcher

For environments where you prefer not to run the desktop application, the application provides a lightweight SSH launcher.

On macOS, Linux or WSL:

```bash
ssh me@server '/path/to/sks-dl launcher sh' > edh-connect

chmod +x edh-connect

./edh-connect
```

You can also specify another SSH destination:

```bash
./edh-connect other@host
```

On Windows 10/11:

```powershell
ssh me@server "/path/to/sks-dl launcher ps1" > edh-connect.ps1

powershell -ExecutionPolicy Bypass -File edh-connect.ps1
```

The launcher automatically:

- Establishes the SSH tunnel.
- Starts the remote web interface.
- Selects available local and remote ports.
- Transfers a fresh access token through the SSH connection.
- Opens the application in your browser.

No manual port forwarding is required.

Closing the launcher terminates the connection and remote interface, but **does not terminate running download jobs**.

---

## Earth Data Hub Quota

Earth Data Hub provides free API access with a monthly allowance of **500,000 requests**.

Each source chunk retrieved counts as one request.

The application includes its own quota accounting system to help manage consumption.

Usage is tracked per API key and calendar month in:

```text
~/.local/share/sks-dl/usage.json
```

The application:

- Tracks requests across download jobs.
- Calculates remaining quota based on locally recorded usage.
- Supports manual calibration against the official quota page.
- Allows configuring a maximum quota utilization threshold.
- Can pause jobs or wait for the next monthly reset when the threshold is reached.

The default stopping threshold is 90%.

**Important:** Earth Data Hub does not expose the remaining quota directly to API-key clients. Consequently, the application maintains its own usage records. Requests made by other tools are not automatically accounted for.

You can calibrate usage using the official [Earth Data Hub quota page](https://earthdatahub.destine.eu/).

---

## Climate Data Store

The [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) works differently from Earth Data Hub. Nothing is read directly: every request is placed in a queue, waits its turn (from seconds to hours), is produced by the CDS, and only then can be downloaded. Each request is bounded by a cost limit, and users who send many requests are slowed down. The number of requests therefore decides how long a job takes, and the application takes care of it: you choose the dataset, variables, time range, area, grid and storage, and the job decides how to ask.

### Fewest requests

- **Packing.** Whole months are packed into one request, then several months of a year, then whole years, as long as the request stays under the dataset's cost limit (e.g. 121,000 fields for ERA5 single levels, 60,000 for ERA5 pressure levels), under the **Largest request** size and under what fits in the job's memory. Only when one month alone is too big is it split by variables, then by levels, then by days. Twenty-one years of five ERA5 variables over Europe become 11 requests instead of 252 monthly ones. **One month each** is available for ECMWF's general advice on tape-archived data.
- **Free checks before launch.** The plan is priced against the CDS's own costing endpoint, checked against the dataset's constraints (combinations of values that do not exist) and against the licences your account has accepted. None of these checks enters the queue.
- **Cutting on the CDS side.** The area is sent with the request (snapped to the grid), and the **Grid** setting lets the CDS regrid before delivery, so only what you need is downloaded. Time statistics, UTC offsets and point selection are computed locally.
- **Never twice.** Every request is recorded in the job folder (`requests.json`) before it is sent. A paused, crashed or cancelled job finds its requests again when resumed, including one whose submission was cut short. Identical requests are served by the CDS cache without waiting.

### The queue

**Requests waiting on the CDS** (4 by default, changeable while the job runs from the job card's **Queue** menu) sets how many requests may wait in the queue at once. When the CDS refuses new requests, the job halves this number and raises it again after a few successes. Results are downloaded as soon as they are ready, two at a time, resuming interrupted transfers; results that expired on the CDS are requested again. Cancelling a job also removes its waiting requests from the CDS.

The job card shows the requests downloaded, how many are waiting or running on the CDS, and the longest wait so far.

### What can be downloaded

Every CDS dataset can be browsed. What the application does with it depends on what the CDS delivers:

| Dataset kind | Examples | Result |
|---|---|---|
| GRIB fields | ERA5, ERA5-Land, CERRA, CARRA | Full pipeline: area, statistics, Icechunk and Zarr |
| NetCDF products | most derived and projection datasets (ERA5 daily statistics, CMIP6 …) | Full pipeline once every file is downloaded: the files' own variable names, times and levels. Files that are not a grid one store can hold (station tables, two products for the same time) are kept as delivered, in `<name>.files/` with a `manifest.json` that says why |
| Time series | ERA5 time series at a point | One file per point, in `<name>.files/` |
| In-situ tables | station observations | Not available |

Regional datasets on a projected grid, such as CERRA (Lambert conformal, 1069 × 1069), are always delivered over their whole domain; the area is cut locally, and the output keeps the 2-D latitude and longitude of each cell together with the projection attributes.

### Licences

Most CDS datasets require accepting a licence once, on the dataset's page on the CDS website. The application shows whether your key has accepted it, links to the page, and refuses to start a job that would be rejected.

### GRIB and NetCDF support

GRIB is decoded with [ecCodes](https://confluence.ecmwf.int/display/ECC). It is included in the standalone application and installed with the package (`eccodes` and, on Linux and macOS, the `eccodeslib` wheel: glibc 2.28 or newer on Linux, macOS 15 or newer). On a server where ecCodes cannot be installed, Earth Data Hub jobs still work; CDS jobs on GRIB datasets stop with an error explaining that ecCodes is missing.

NetCDF is read with [netCDF4](https://unidata.github.io/netcdf4-python/) (NetCDF3 and NetCDF4 files; zip and tar results are unpacked first). It is installed with the package and on servers in the same way, separately from ecCodes. Times in other calendars (`noleap`, `360_day`, as CMIP6 uses) are stored on the standard calendar. NetCDF products are converted only once all their files are there, because the time axis and the variable names come from the files; the Output section shows the input format and what the job makes of it.

---

## ARCO-ERA5

[ARCO-ERA5](https://github.com/google-research/arco-era5) is ERA5 as public Zarr on Google Cloud Storage, prepared by Google Research. There is no key, quota or queue. Two hourly datasets on the 0.25° grid are available, from 1940:

- **single and pressure levels**: 262 surface variables and 11 variables on 37 pressure levels, in one dataset, so one job can take both;
- **model levels**: 14 variables on the 137 model levels.

Each source chunk is one hour of the whole globe. The application downloads only the parts of it that hold your levels and latitudes (one pressure level is about 2.5 MB of an 85 MB chunk), but the number of downloads follows the number of hours whatever the area: a year of one surface variable is 8,760 chunks and up to about 20 GB. For long series of a small area, Earth Data Hub is much lighter.

The most recent months are preliminary (ERA5T) and can still change; the plan warns when your period includes them. See the [documentation](docs/arco-era5.md) for how it works.

---

## Command-Line Interface

In addition to the web interface, the application provides a CLI for scripting, automation and headless workflows.

### Dataset discovery

List available datasets:

```bash
sks-dl datasets
```

Inspect the variables, pressure levels and temporal range of a dataset:

```bash
sks-dl variables era5-pressure-levels
```

List Climate Data Store datasets, optionally of one product type:

```bash
sks-dl datasets --source cds
sks-dl datasets --source cds --collection Reanalysis
```

List the ARCO-ERA5 datasets, and the variables of one (no key needed):

```bash
sks-dl datasets --source arco
sks-dl variables arco-era5-single-and-pressure-levels --source arco
```

### Download planning

Create a job specification through the web interface and save it as `job.json`.

Estimate the cost of the operation:

```bash
sks-dl plan job.json
```

Optionally benchmark the download using real source chunks:

```bash
sks-dl plan job.json --sample
```

On Earth Data Hub this uses API requests and asks for confirmation.

For a CDS job, `sks-dl plan` lists the requests the job will send, their cost against the dataset's limit and any constraint or licence problem. It is free and does not enter the queue.

### Execute downloads

Start a detached download:

```bash
sks-dl run job.json --detach
```

### Job management

The CLI supports the following operations:

```bash
sks-dl jobs

sks-dl status ID

sks-dl log ID

sks-dl pause ID

sks-dl resume ID

sks-dl resume ID --connections 8

sks-dl resume ID --max-workers 4

sks-dl workers ID 4

sks-dl cancel ID

sks-dl export ID
```

### Development and local server

Start the web interface:

```bash
sks-dl serve
```

Generate a standalone executable:

```bash
packaging/build.sh
```

---

## Output Formats

SkySqueezer supports two complementary storage formats, whatever the source.

### Icechunk

Icechunk is the default storage backend for CLI downloads.

A typical output directory contains:

```text
output/
└── dataset.icechunk/
```

Icechunk provides transactional commits and allows the downloader to process datasets incrementally.

Each completed processing unit is committed independently, making interrupted jobs resumable without repeating completed downloads.

### Zarr v3

The application can also export the resulting dataset into a standard Zarr v3 store:

```text
output/
├── dataset.icechunk/
└── dataset.zarr/
```

The exported Zarr store can be accessed directly using Xarray.

The export process supports configurable chunking, sharding, compression and data types.

When Zarr export is selected, the temporary Icechunk repository is removed after successful export.

If only Icechunk output is selected, the repository is retained, in the chosen chunk layout and sharding.

### Reading the output with Xarray

```python
import xarray as xr

ds = xr.open_zarr("~/sks-data/dataset.zarr")

print(ds)
```

### Reading directly from Icechunk

```python
import icechunk
import xarray as xr

storage = icechunk.local_filesystem_storage(
    "~/sks-data/dataset.icechunk"
)

repo = icechunk.Repository.open(storage)

session = repo.readonly_session("main")

ds = xr.open_zarr(
    session.store,
    consolidated=False
)

print(ds)
```

### Dataset structure

Depending on the selected dataset and extraction strategy, the output contains:

| Dimension / Coordinate | Description |
|---|---|
| `valid_time` | Time coordinate; period start for aggregated data |
| `latitude` | Latitude coordinate |
| `longitude` | Longitude coordinate |
| `isobaricInhPa` | Optional pressure-level dimension |
| `point` | Optional dimension for point extraction |
| `point_name` | Optional coordinate identifying extracted points |

Data values are stored as `float32` by default.

The application also records the original selection and processing configuration in the root attributes:

- `edh_job`
- `edh_plan`

This provides useful provenance information for downstream scientific workflows.

---

## Chunking and Compression

Choosing an appropriate chunk layout is important when working with large multidimensional datasets.

The application includes a chunk-layout comparison step that evaluates four strategies:

| Strategy | Recommended use |
|---|---|
| Time Series | Point data or small spatial areas over long periods |
| Maps | Large geographical areas over relatively few time steps |
| Automatic | General-purpose workloads |
| Custom | User-defined chunk dimensions |

The comparison includes:

- Chunk dimensions and sizes.
- Total number of chunks.
- Estimated cost of reading a complete grid-cell time series.
- Estimated cost of reading a geographical map.

While downloading, the Icechunk repository always uses the Automatic download-aligned layout.

This ensures each source-aligned chunk is written only once, so parallel downloads and resuming stay safe.

Any other layout, and sharding, is applied at the end through a local, memory-bounded rechunking pass:

- Zarr output: the export is written in the chosen layout.
- Kept Icechunk repository ("Icechunk only" or "Zarr + Icechunk"): the repository is rechunked in place. The
  rewrite happens on a side branch and is committed about every minute, so pausing or a crash resumes where it
  stopped. `main` keeps the download layout, still readable, until the new copy is verified identical; then
  `main` moves to it.
- By default the download-layout copy and its per-unit commit history are then removed, which frees about half
  the disk. Turn off "Free the download copy after rechunking" to keep both.
- Extending a rechunked store keeps its layout: the new period is downloaded in the download layout, then merged
  into the store once, one block per shard or chunk.

### Supported compression codecs

- Blosc + Zstandard
- Blosc + LZ4
- Blosc + LZ4HC
- Blosc + zlib
- Zstandard
- gzip
- No compression

Additional options include compression levels, shuffle filters, optional sharding and configurable floating-point precision.

---

## Architecture

The [documentation](docs/README.md) explains every part in detail, with diagrams: the [architecture](docs/architecture.md), [jobs](docs/jobs.md), the [Earth Data Hub](docs/earth-data-hub.md), [Climate Data Store](docs/climate-data-store.md) and [ARCO-ERA5](docs/arco-era5.md) pipelines, [storage](docs/storage.md), [remote use](docs/remote.md), [keys and quota](docs/keys-and-quota.md) and [releases](docs/releases.md).

SkySqueezer is organized around a modular download and processing pipeline. Each source plugs in its own catalogue, planner and engine; everything from decoding onwards is shared.

```text
                  ┌──────────────────────┐
                  │    User Interface    │
                  │      CLI / Web       │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │   Catalog (source)   │
                  │ EDH: STAC + Zarr     │
                  │ CDS: forms + limits  │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │   Planner (source)   │
                  │ EDH: chunk indices   │
                  │ CDS: fewest requests │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │   Engine (source)    │
                  │ EDH: async chunks    │
                  │ CDS: queue + ledger  │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │      Processor       │
                  │ Decode (Zarr, GRIB,  │
                  │ NetCDF) / Cut /      │
                  │ Aggregate / Write    │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │       Icechunk       │
                  │ Transactional Store  │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │        Export        │
                  │      Zarr v3         │
                  └──────────────────────┘
```

### Main components

| Component | Responsibility |
|---|---|
| `sources` | Registry of data sources: what each one can browse and download. |
| `catalog` | Reads Earth Data Hub STAC catalogue information and consolidated Zarr metadata. |
| `planner` | Translates user selections into source chunk indices and processing units. |
| `engine` | Downloads source chunks asynchronously using configurable parallel connections. |
| `sources.cds` | Climate Data Store catalogue, request planner, request ledger and queue, GRIB and NetCDF decoding. |
| `sources.arco`, `partial` | ARCO-ERA5 datasets and metadata (Zarr v2); reading parts of large chunks. |
| `processor` | Decodes, subsets, aggregates and writes data into Icechunk. |
| `store` | Handles storage operations and Zarr export. |
| `runner` | Launches and manages detached background workers. |

The download engine uses bounded temporary storage and prefetches a limited number of processing units ahead of the processor.

This allows large downloads to run without requiring the entire dataset to fit in memory.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Core application |
| [NiceGUI](https://nicegui.io/) | Interactive web interface |
| [aiohttp](https://docs.aiohttp.org/) | Asynchronous HTTP requests |
| [AsyncSSH](https://asyncssh.readthedocs.io/) | SSH connections and remote execution |
| [Icechunk](https://icechunk.io/) | Transactional scientific data storage |
| [Zarr](https://zarr.dev/) | Chunked multidimensional array storage |
| [Xarray](https://docs.xarray.dev/) | Multidimensional scientific data |
| [NumPy](https://numpy.org/) | Numerical operations |
| [Pandas](https://pandas.pydata.org/) | Tabular data operations |
| [Numcodecs](https://numcodecs.readthedocs.io/) | Compression and encoding |
| [uv](https://docs.astral.sh/uv/) | Dependency and environment management |
| [PyInstaller](https://pyinstaller.org/) | Standalone executable packaging |
| [pytest](https://docs.pytest.org/) | Automated testing |

---

## Testing

The project includes automated tests against a local mock Earth Data Hub, a local fake Climate Data Store and a local fake Google Cloud bucket.

Run the test suite with:

```bash
uv run pytest
```

Tests do not consume Earth Data Hub API quota. CDS jobs are tested end to end against a local fake CDS (queue, throttling, failures, expired results, real GRIB files, CMIP6-like NetCDF files and zips), so no test sends a request to the Climate Data Store.

For offline development, set:

```bash
export SKS_DL_OFFLINE=1
```

This prevents the application from performing uncached metadata requests, making it useful when developing the interface without accessing the remote catalogue.

---

## Notes and Limitations

- Supported Zarr layouts include `(time, lat, lon)`, `(time, level, lat, lon)` with a level chunk size of 1 (any size on ARCO-ERA5), and static `(lat, lon)` arrays.
- One download job writes to its own Icechunk repository (two when it saves both grids). Do not run multiple jobs targeting the same output repository.
- Daily sums of accumulated ERA5 variables use the observations whose `valid_time` falls within the selected day. This corresponds to hours 00–23 UTC, adjusted for the configured UTC offset. ECMWF daily totals conventionally use hours 01–24, so an appropriate offset should be applied when reproducing that convention.
- CDS queue waits are outside the application's control and vary from seconds to hours for the same request, so the application does not forecast how long a CDS job takes; the job card shows the waits as they happen.
- CDS results stay available for a limited time (a few days). A job paused for longer requests them again, which is usually served by the CDS cache.
- CDS time-series datasets, in-situ tables and NetCDF files that are not a grid are saved as delivered files, not converted to Zarr.
- API quota tracking is maintained locally and cannot automatically account for requests made by external applications.
- The desktop application requires SSH access to remote servers. The remote environment needs no admin rights or installed packages: the app uses the server's `uv`, or puts its own copy in `~/.local/share/sks-dl/bin` (which also brings Python 3.12), with `python3 -m venv` as a last fallback.

## Logs

When something goes wrong, the app's log says what happened before. The app on your computer writes `app.log`; the server side of an SSH connection writes `agent.log` on that server. Both live in the `logs` folder of the data directory:

| System | Folder |
|---|---|
| Linux | `~/.local/share/sks-dl/logs/` |
| macOS | `~/.local/share/sks-dl/logs/` (or `$XDG_DATA_HOME/sks-dl/logs/`) |
| Windows | `%USERPROFILE%\.local\share\sks-dl\logs\` |

Older installs use `edh-dl` in place of `sks-dl`. The app prints the log's path when it starts.

The log records:

- errors, with their tracebacks;
- requests to the backend that fail or take longer than 5 seconds;
- pages that open and close, and why the app quit;
- times the app was too busy to answer the browser.

A hard crash writes every thread's stack to `app.crash.log`. To get that stack from an app that hangs, run `kill -USR1 <pid>` (Linux and macOS). No API keys or request contents are logged. Download jobs keep their own log, shown by `sks-dl log <job>` and in the job card.

---

## Credits and Acknowledgements

SkySqueezer builds upon the open scientific data ecosystem and the infrastructure provided by:

- **[Earth Data Hub](https://earthdatahub.destine.eu/)** — data access, catalogue services and underlying meteorological datasets.
- **[Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)** — catalogue and retrieve services for the Copernicus climate datasets.
- **[ARCO-ERA5](https://github.com/google-research/arco-era5)** — ERA5 on Google Cloud Storage (Carver & Merose, 2023).
- **[ecCodes](https://confluence.ecmwf.int/display/ECC)** — GRIB decoding.
- **[netCDF4](https://unidata.github.io/netcdf4-python/)** — NetCDF reading (CDS products without GRIB).
- **[Zarr](https://zarr.dev/)** — scalable storage for multidimensional scientific data.
- **[Icechunk](https://icechunk.io/)** — transactional storage and versioning for chunked scientific datasets.
- **[WeatherBench 2](https://github.com/google-research/weatherbench2)** — the conservative regridding method.
- **[Xarray](https://xarray.dev/)** — tools for working with labelled multidimensional arrays.

The project is independently developed and is not an official Earth Data Hub or Copernicus application.

## License

This project is distributed under the **Apache License 2.0**.

See [LICENSE](LICENSE) for the full license text.

---

<div align="center">

**Squeeze the sun. Keep the data.**

If you find SkySqueezer useful, consider giving the project a ⭐ on GitHub.

[Repository](https://github.com/MaatVO/SkySqueezer) · [Issues](https://github.com/MaatVO/SkySqueezer/issues) · [Releases](https://github.com/MaatVO/SkySqueezer/releases)

</div>
