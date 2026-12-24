"""ARCO-ERA5: ERA5 as public Zarr stores on Google Cloud Storage, kept by Google Research.

No key and no quota. The stores are Zarr v2 with one chunk per hour, each holding the whole globe (and every pressure
level, or 18 model levels), so jobs read parts of chunks (see ``partial``). Their time axis runs from 1900 to 2050:
the attributes ``valid_time_*`` say which part holds data (see ``catalog.Dataset``).

The bucket has no catalogue, so the datasets are listed here. Its other stores are left out: older versions of these
(``1959-2022-*``) and the raw spectral and reduced Gaussian fields (``co/``), which are not on a latitude/longitude grid.

This module translates their metadata to Zarr v3, so everything after it treats them as any other dataset.
"""

from .arco_params import PARAM_IDS

HOST = "storage.googleapis.com"
BUCKET = f"https://{HOST}/gcp-public-data-arco-era5"
HOME = "https://github.com/google-research/arco-era5"
COLLECTION = "arco-era5"
COMPRESSION = 0.56  # compressed / raw size of its chunks (lossless LZ4; measured on temperature, precipitation, wind)
PROVIDER = f"ARCO-ERA5, Google Research ({HOME})"
LICENSE = ("CC-BY-4.0 (Copernicus ERA5; contains modified Copernicus Climate Change Service information, "
           "redistributed by ARCO-ERA5)")

COLLECTIONS = [{"id": COLLECTION, "title": "ARCO-ERA5", "thumbnail": None,
                "description": "ERA5 on Google Cloud Storage: hourly, 0.25°, from 1940. Public, no key."}]
DATASETS = [
    {"id": "arco-era5-single-and-pressure-levels", "collection": COLLECTION,
     "title": "ERA5 hourly on single and 37 pressure levels, 0.25°",
     "url": f"{BUCKET}/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
     "abstract": "Every ERA5 surface variable, and 11 variables on 37 pressure levels, together in one dataset. "
                 "About a week behind today; the last three months or so are preliminary (ERA5T)."},
    {"id": "arco-era5-model-levels", "collection": COLLECTION,
     "title": "ERA5 hourly on 137 model levels, 0.25°",
     "url": f"{BUCKET}/ar/model-level-1h-0p25deg.zarr-v1",
     "abstract": "14 variables on ERA5's own 137 hybrid levels (1 is the top of the atmosphere, 137 the lowest, about "
                 "10 m above the ground). About three months behind today."},
]
for _d in DATASETS:
    _d.update(source="arco", size="", updated="", start=None, end=None, deprecated=False, bbox=[-180, -90, 180, 90],
              thumbnail=None)

LEVEL_ATTRS = {
    "level": {"units": "hPa", "long_name": "pressure level", "positive": "down", "standard_name": "air_pressure"},
    "hybrid": {"units": "1", "long_name": "hybrid model level (1: top of the atmosphere, 137: lowest)",
               "positive": "down"},
}

# Totals over the hour before the time step (the store does not say which variables are): they add up over a period.
# Not here: rates and mean fluxes, and the instantaneous vertical integrals.
ACCUMULATED = frozenset("""
boundary_layer_dissipation clear_sky_direct_solar_radiation_at_surface convective_precipitation convective_snowfall
downward_uv_radiation_at_the_surface eastward_gravity_wave_surface_stress eastward_turbulent_surface_stress evaporation
gravity_wave_dissipation large_scale_precipitation large_scale_precipitation_fraction large_scale_snowfall
northward_gravity_wave_surface_stress northward_turbulent_surface_stress potential_evaporation runoff snow_evaporation
snowfall snowmelt sub_surface_runoff surface_latent_heat_flux surface_net_solar_radiation
surface_net_solar_radiation_clear_sky surface_net_thermal_radiation surface_net_thermal_radiation_clear_sky
surface_runoff surface_sensible_heat_flux surface_solar_radiation_downward_clear_sky surface_solar_radiation_downwards
surface_thermal_radiation_downward_clear_sky surface_thermal_radiation_downwards toa_incident_solar_radiation
top_net_solar_radiation top_net_solar_radiation_clear_sky top_net_thermal_radiation top_net_thermal_radiation_clear_sky
total_precipitation total_sky_direct_solar_radiation_at_surface vertically_integrated_moisture_divergence
""".split())


def find(dataset_id: str) -> dict:
    for d in DATASETS:
        if d["id"] == dataset_id:
            return dict(d)
    raise KeyError(f"dataset {dataset_id!r} not found; ARCO-ERA5 has: {', '.join(d['id'] for d in DATASETS)}")


_DTYPES = {"f4": "float32", "f8": "float64", "i1": "int8", "i2": "int16", "i4": "int32", "i8": "int64",
           "u1": "uint8", "u2": "uint16", "u4": "uint32", "u8": "uint64"}


def _codecs(m: dict) -> list[dict]:
    out = [{"name": "bytes", "configuration": {"endian": "big" if m["dtype"][0] == ">" else "little"}}]
    if m.get("filters") or m.get("order", "C") != "C":  # none so far; the variable is then listed as unsupported
        return [{"name": "filters or Fortran order"}, *out]
    c = m.get("compressor")
    if c:
        out.append({"name": c["id"], "configuration": {k: v for k, v in c.items() if k != "id"}})
    return out


def to_v3(zmetadata: dict) -> dict:
    """A Zarr v2 store's ``.zmetadata`` as the ``zarr.json`` of the same store in Zarr v3 (its chunks keep their v2
    names, which v3 describes as the "v2" chunk key encoding), with the GRIB attributes the app uses added."""
    md = zmetadata["metadata"]
    arrays = {}
    for key, m in md.items():
        name, _, leaf = key.rpartition("/")
        if leaf != ".zarray" or m["dtype"][1:] not in _DTYPES:
            continue
        a = dict(md.get(f"{name}/.zattrs") or {})
        dims = a.pop("_ARRAY_DIMENSIONS", None)
        a.pop("GRIB_pv", None)  # 276 numbers repeated on every variable
        if a.get("short_name"):
            a.setdefault("GRIB_cfVarName", a.pop("short_name"))
        if name in PARAM_IDS:
            a.setdefault("GRIB_paramId", PARAM_IDS[name])
        if name in ACCUMULATED:
            a.setdefault("GRIB_stepType", "accum")
        arrays[name] = {
            "node_type": "array", "zarr_format": 3, "shape": m["shape"], "data_type": _DTYPES[m["dtype"][1:]],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": m["chunks"]}},
            "chunk_key_encoding": {"name": "v2", "configuration": {"separator": m.get("dimension_separator") or "."}},
            "fill_value": m["fill_value"], "codecs": _codecs(m), "attributes": a, "dimension_names": dims}
    return {"zarr_format": 3, "node_type": "group", "attributes": md.get(".zattrs") or {},
            "consolidated_metadata": {"kind": "inline", "must_understand": False, "metadata": arrays}}
