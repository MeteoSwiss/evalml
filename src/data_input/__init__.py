import json
import logging
import os
import re
import urllib.request
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Literal, Any

import earthkit.data as ekd
import earthkit.meteo.thermo as ekmt
import earthkit.meteo.vertical as ekdv
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from data_input import inca
from data_input.accumulation import accumulate_from_hourly

LOG = logging.getLogger(__name__)

# IFS shortNames that differ from ICON parameter names.
# Used when loading GRIB output from global models (e.g. AIFS-single) that write IFS names.
_IFS_TO_ICON = {
    "tp": "TOT_PREC",
    "msl": "PMSL",
    "10u": "U_10M",
    "10v": "V_10M",
    "2t": "T_2M",
    "2d": "TD_2M",
    "sp": "PS",
    "lsm": "FR_LAND",
    "tcc": "CLCT",
    "lcc": "CLCL",
    "mcc": "CLCM",
    "hcc": "CLCH",
    "skt": "SKT",
    # TODO: ssrd is treated as a plain per-step field (no de-accumulation),
    # which only holds because it's not currently listed in any
    # accumulate_from_start_of_forecast.accumulations in the inference
    # configs (unlike tp, see _tot_prec_handling). If ssrd/strd are ever
    # added there, this needs the same cumulative-since-start handling tp
    # gets, or verification/plots will silently be wrong.
    "ssrd": "SSRD",
    "z": "FIS",
}
_ICON_TO_IFS = {v: k for k, v in _IFS_TO_ICON.items()}
# Cloud cover is in percent in ICON/MeteoSwiss data, but a fraction (0-1) in
# ECMWF data (IFS shortNames in GRIB, aifs-* zarrs). evalml works in percent.
_CLOUD_PARAMS = {"CLCT", "CLCL", "CLCM", "CLCH"}


def _check_cloud_percent(param: str, vmax: float, source: str) -> None:
    if not 1 < vmax <= 100.5:
        LOG.warning(
            "%s from %s has maximum %.3g, expected percent (0-100): wrong unit?",
            param,
            source,
            vmax,
        )


def rename_ifs_to_icon(ds: xr.Dataset, mapping: dict[str, str]) -> xr.Dataset:
    """Rename IFS shortNames to ICON names, converting cloud cover to percent."""
    rename = {ifs: icon for ifs, icon in mapping.items() if ifs in ds.data_vars}
    ds = ds.rename(rename)
    for p in _CLOUD_PARAMS & set(ds.data_vars):
        if p in rename.values():
            ds[p] = ds[p] * 100
        _check_cloud_percent(p, float(ds[p].max()), "GRIB")
    return ds


XARRAY_ENGINE_PROFILE = {
    "ensure_dims": ["z", "number", "step", "forecast_reference_time"],
    "add_valid_time_coord": True,
    "global_attrs": [{"institution": "MeteoSwiss"}, {"Conventions": "CF-1.8"}],
}

ZERO_KELVIN = -273.15  # °C

# Base params whose GRIB representation is cumulative-from-start.
# Extend this frozenset to enable new accumulatable variables.
_ACCUMULATABLE_PARAMS: frozenset[str] = frozenset({"TOT_PREC", "TOT_SNOW"})

# Spatial/multi-field derivations: output param → required input params.
# A source that provides the param natively (e.g. the derive-diagnostic
# post-processor of anemoi-plugins-meteoswiss) is used as is; otherwise
# (e.g. ICON baselines) it is derived with the same formulas (earthkit-meteo).
DERIVED_PARAMS: dict[str, tuple[str, ...]] = {
    "SP_10M": ("U_10M", "V_10M"),
    "SP": ("U", "V"),
    "DD_10M": ("U_10M", "V_10M"),
    "RELHUM_2M": ("T_2M", "TD_2M"),
    "TW_2M": ("T_2M", "TD_2M", "PS"),
    # ICON's TOT_SNOW is SNOW_GSP + SNOW_CON; ICON-CH1/CH2 have no convective snow.
    "TOT_SNOW": ("SNOW_GSP",),
}

# Diagnostics on pressure levels: variable → components on the same level.
# They are always derived (never read from GRIB), so that every source and the
# truth use the same formulas (earthkit-meteo); e.g. ICON's native RELHUM is over
# water, the derived one over the mixed phase.
PRESSURE_LEVEL_DERIVED: dict[str, tuple[str, ...]] = {
    "SP": ("U", "V"),  # wind speed
    "DD": ("U", "V"),  # wind direction
    "RELHUM": ("T", "QV"),  # relative humidity
    "TD": ("QV",),  # dew point
    "GH": ("FI",),  # geopotential height
    "THETAE": ("T", "QV"),  # equivalent potential temperature
}
# Upper-air variables on pressure levels. They are named <VAR>_<hPa> (T_850, U_500,
# QV_700, ...), as earthkit names pressure-level GRIB fields and as anemoi datasets
# store them.
PRESSURE_LEVEL_VARS: frozenset[str] = frozenset(
    {"T", "U", "V", "QV", "FI", "OMEGA"} | set(PRESSURE_LEVEL_DERIVED)
)
# IFS shortNames of pressure-level variables (GRIB without the COSMO definitions,
# ERA5/AIFS zarrs: t_850, q_700, z_500, ...).
_IFS_TO_ICON_PL = {
    "t": "T",
    "u": "U",
    "v": "V",
    "q": "QV",
    "z": "FI",
    "w": "OMEGA",
    "r": "RELHUM",
}
_ICON_TO_IFS_PL = {v: k for k, v in _IFS_TO_ICON_PL.items()}


def parse_pressure_level_param(param: str) -> tuple[str, int] | None:
    """Decompose a pressure-level param name into (variable, level in hPa).

    'T_850'  → ('T', 850)
    'SP_500' → ('SP', 500)
    'T_2M'   → None (not a pressure level)
    """
    m = re.fullmatch(r"([A-Z]+)_(\d+)", param)
    if m and m.group(1) in PRESSURE_LEVEL_VARS:
        return m.group(1), int(m.group(2))
    return None


def derived_components(param: str) -> tuple[str, ...] | None:
    """Components of a derived param, or None if the param is not derived.

    Pressure-level diagnostics use components on the same level
    (PRESSURE_LEVEL_DERIVED): 'SP_850' → ('U_850', 'V_850').
    """
    pl = parse_pressure_level_param(param)
    if pl is not None:
        if pl[0] in PRESSURE_LEVEL_DERIVED:
            return tuple(f"{c}_{pl[1]}" for c in PRESSURE_LEVEL_DERIVED[pl[0]])
        return None
    return DERIVED_PARAMS.get(param)


def _icon_to_ifs_name(param: str) -> str:
    """IFS name of an ICON param, incl. pressure levels ('T_850' → 't_850')."""
    pl = parse_pressure_level_param(param)
    if pl is not None and pl[0] in _ICON_TO_IFS_PL:
        return f"{_ICON_TO_IFS_PL[pl[0]]}_{pl[1]}"
    return _ICON_TO_IFS.get(param, param)


def _rename_ifs_pressure_levels(ds: xr.Dataset) -> xr.Dataset:
    """Rename IFS-named pressure-level variables ('t_850' → 'T_850')."""
    rename = {}
    for name in ds.data_vars:
        m = re.fullmatch(r"([a-z]+)_(\d+)", str(name))
        if m and m.group(1) in _IFS_TO_ICON_PL:
            rename[name] = f"{_IFS_TO_ICON_PL[m.group(1)]}_{m.group(2)}"
    return ds.rename(rename)


def mask_below_ground(ds: xr.Dataset, params: list[str]) -> xr.Dataset:
    """Set pressure-level params to NaN where the level is below ground.

    A level is below ground where the surface pressure ``PS`` (Pa) of ``ds`` is
    lower than the level pressure. Analyses and models extrapolate there, so these
    points are left out of the verification. Without ``PS``, nothing is masked.
    """
    pl_params = {
        p: pl[1]
        for p in params
        if p in ds.data_vars and (pl := parse_pressure_level_param(p)) is not None
    }
    if not pl_params:
        return ds
    if "PS" not in ds.data_vars:
        LOG.warning(
            "No surface pressure (PS): below-ground points of %s are not masked.",
            sorted(pl_params),
        )
        return ds
    ds = ds.copy()
    for p, level in pl_params.items():
        ds[p] = ds[p].where(ds["PS"] >= level * 100.0)
        LOG.debug("Masked %s where PS < %d hPa (level below ground).", p, level)
    return ds


# ICON writes -999.9 where CIN is undefined; physical values are >= 0.
# Values at or below the threshold are treated as missing when loading forecasts.
_ICON_MISSING_VALUE_THRESHOLDS: dict[str, float] = {"CIN_MU": -999.0, "CIN_ML": -999.0}


def parse_aggregated_param(param: str) -> tuple[str, int | None]:
    """Decompose a param name into (base_param, agg_hours).

    Always returns a tuple; agg_hours is None for non-aggregated params.

    'TOT_PREC6' → ('TOT_PREC', 6)
    'T_2M'      → ('T_2M', None)
    'SP_10M'    → ('SP_10M', None)

    A param is aggregated when its name ends with a plain integer AND its prefix
    belongs to _ACCUMULATABLE_PARAMS. Extending _ACCUMULATABLE_PARAMS adds
    support for new base params; new aggregation periods need no code change
    (only a DWH_PARAM_MAP entry in load_obs_data_from_jretrieve).
    """
    m = re.fullmatch(r"([A-Z_]+?)(\d+)", param)
    if m and m.group(1) in _ACCUMULATABLE_PARAMS:
        return m.group(1), int(m.group(2))
    return param, None


def _apply_elementwise(func: Callable, *args: xr.DataArray) -> xr.DataArray:
    """Apply an earthkit-meteo thermo function element-wise to DataArrays of any shape.

    Some of these functions (e.g. the wet-bulb temperature) only handle 1-D arrays,
    so the inputs are flattened and the result is reshaped, block by block for dask.
    """

    def flat(*arrays: np.ndarray) -> np.ndarray:
        shape = np.broadcast_shapes(*(a.shape for a in arrays))
        flats = [np.broadcast_to(a, shape).ravel().astype(np.float64) for a in arrays]
        return np.asarray(func(*flats)).reshape(shape)

    return xr.apply_ufunc(flat, *args, dask="parallelized", output_dtypes=[np.float64])


def _compute_pressure_level_derived(
    ds: xr.Dataset, var: str, level: int
) -> xr.DataArray:
    """Diagnostic ``var`` on pressure level ``level`` (hPa) from its components
    on the same level (PRESSURE_LEVEL_DERIVED)."""

    def comp(name: str) -> xr.DataArray:
        return ds[f"{name}_{level}"]

    p = float(level) * 100.0  # Pa
    if var == "SP":
        da, units, name = (comp("U") ** 2 + comp("V") ** 2) ** 0.5, "m/s", "Wind speed"
    elif var == "DD":
        # Meteorological convention: direction the wind blows from, clockwise from North.
        da = np.mod(np.degrees(np.arctan2(-comp("U"), -comp("V"))), 360.0)
        units, name = "degrees", "Wind direction"
    elif var == "RELHUM":
        # Saturation over the mixed phase (water/ice), as in the IFS.
        da = _apply_elementwise(
            lambda t, q: ekmt.relative_humidity_from_specific_humidity(t, q, p),
            comp("T"),
            comp("QV"),
        )
        units, name = "%", "Relative humidity"
    elif var == "TD":
        da = _apply_elementwise(
            lambda q: ekmt.dewpoint_from_specific_humidity(q, p), comp("QV")
        )
        units, name = "K", "Dew point temperature"
    elif var == "GH":
        da = ekdv.geopotential_height_from_geopotential(comp("FI"))
        units, name = "m", "Geopotential height"
    elif var == "THETAE":
        da = _apply_elementwise(
            lambda t, q: ekmt.ept_from_specific_humidity(t, q, p),
            comp("T"),
            comp("QV"),
        )
        units, name = "K", "Equivalent potential temperature"
    else:
        raise ValueError(f"No recipe for derived variable '{var}_{level}'")
    da = da.copy()  # don't overwrite the attrs of a component
    da.attrs["parameter"] = {
        "shortName": f"{var}_{level}",
        "units": units,
        "name": f"{name} at {level} hPa",
    }
    return da


def compute_derived(ds: xr.Dataset, param: str) -> xr.DataArray:
    """Compute a spatial derived variable from its components already in ds.

    Used by ICON and INCA when the derived variable is not provided natively in the source.
    """
    if param == "SP_10M":
        da = (ds["U_10M"] ** 2 + ds["V_10M"] ** 2) ** 0.5
        da.attrs["parameter"] = {
            "shortName": "SP_10M",
            "units": "m/s",
            "name": "10m wind speed",
        }
        return da
    if param == "SP":
        da = (ds["U"] ** 2 + ds["V"] ** 2) ** 0.5
        da.attrs["parameter"] = {
            "shortName": "SP",
            "units": "m/s",
            "name": "Wind speed",
        }
        return da
    pl = parse_pressure_level_param(param)
    if pl is not None and pl[0] in PRESSURE_LEVEL_DERIVED:
        return _compute_pressure_level_derived(ds, *pl)
    if param == "DD_10M":
        # Meteorological convention: direction the wind blows from, clockwise from North.
        da = np.mod(np.degrees(np.arctan2(-ds["U_10M"], -ds["V_10M"])), 360.0)
        da.attrs["parameter"] = {
            "shortName": "DD_10M",
            "units": "degrees",
            "name": "10m wind direction",
        }
        return da
    if param == "RELHUM_2M":
        da = _apply_elementwise(
            ekmt.relative_humidity_from_dewpoint, ds["T_2M"], ds["TD_2M"]
        )
        da.attrs["parameter"] = {
            "shortName": "RELHUM_2M",
            "units": "%",
            "name": "2m relative humidity",
        }
        return da
    if param == "TW_2M":
        da = _apply_elementwise(
            ekmt.wet_bulb_temperature_from_dewpoint, ds["T_2M"], ds["TD_2M"], ds["PS"]
        )
        da.attrs["parameter"] = {
            "shortName": "TW_2M",
            "units": "K",
            "name": "2m wet-bulb temperature",
        }
        return da
    if param == "TOT_SNOW":
        da = ds["SNOW_GSP"].copy()  # copy: don't overwrite the attrs of SNOW_GSP
        da.attrs["parameter"] = {
            "shortName": "TOT_SNOW",
            "units": "kg m-2",
            "name": "Total snowfall",
        }
        return da
    raise ValueError(f"No recipe for derived variable '{param}'")


def get_base_params(params: list[str], native: Iterable[str] = ()) -> list[str]:
    """Expand derived/aggregated params to the native params needed for loading.

    'SP_10M'    → {'U_10M', 'V_10M'}
    'TOT_PREC6' → {'TOT_PREC'}
    'T_2M'      → {'T_2M'}
    'SP_850'    → {'U_850', 'V_850'}

    Two-step: resolve aggregated param names to base params, then resolve
    spatial derived params to their components. Derived params listed in
    ``native`` (provided as such by the source) are not expanded. Returns a
    deduplicated list.
    """
    native = set(native)
    bases = {parse_aggregated_param(p)[0] for p in params}
    return list(
        {
            c
            for p in bases
            for c in ((p,) if p in native else (derived_components(p) or (p,)))
        }
    )


def get_grib_load_params(params: list[str]) -> list[str]:
    """Params to select from GRIB files: derived params both as such and as components.

    A GRIB field that isn't in the files is simply not loaded, so a derived param
    written natively (e.g. by a post-processor) is used as is, and is otherwise
    derived from its components (see _disaggregated_and_derived_params).
    """
    bases = {parse_aggregated_param(p)[0] for p in params}
    # Pressure-level diagnostics are always derived (see PRESSURE_LEVEL_DERIVED).
    derived = [
        p
        for p in bases
        if derived_components(p) is not None and parse_pressure_level_param(p) is None
    ]
    return list(dict.fromkeys(get_base_params(params) + derived))


def get_steps(steps: list[int], params: list[str]) -> list[int]:
    """Compute all time steps needed to satisfy all aggregation windows.

    For each aggregated param (e.g. TOT_PREC6, agg_hours=6) and each requested
    step s, adds s-agg_hours if s-agg_hours >= 0 (needed as the lower bound of
    the accumulation diff window). Non-aggregated and spatial derived params
    require no extra steps.

    'TOT_PREC6', steps=[6,12,18]  → [0, 6, 12, 18]
    'TOT_PREC6', steps=[3,6,12]   → [0, 3, 6, 12]  # step 3: 3-6<0, not added
    'T_2M',      steps=[6,12]     → [6, 12]
    """
    extra = set()
    for p in params:
        _, n = parse_aggregated_param(p)
        if n is not None:
            for s in steps:
                if s - n >= 0:
                    extra.add(s - n)
    return sorted(set(steps) | extra)


_STAC_ASSETS_URL = (
    "https://data.geo.admin.ch/api/stac/v1/collections/{collection}/assets"
)
_ICON_STAC_COLLECTION = {
    "ICON-CH1-EPS": "ch.meteoschweiz.ogd-forecasting-icon-ch1",
    "ICON-CH2-EPS": "ch.meteoschweiz.ogd-forecasting-icon-ch2",
}
_ICON_HORIZ_CONST_ASSET = {
    "ICON-CH1-EPS": "horizontal_constants_icon-ch1-eps.grib2",
    "ICON-CH2-EPS": "horizontal_constants_icon-ch2-eps.grib2",
}
_ICON_CONST_CACHE = Path.home() / ".cache" / "evalml-lapse" / "icon-constants"


def _fetch_icon_const_grib(model: str) -> Path:
    """Return path to the ICON horizontal constants GRIB file.

    On first call the file is downloaded from the MeteoSwiss opendata STAC API
    and cached under ~/.cache/evalml-lapse/icon-constants/. Subsequent calls
    return the cached file immediately without hitting the network.
    The download URL is pre-signed and expires, so we always query the STAC API
    for a fresh URL — but only actually download when the cached file is absent.
    """
    _ICON_CONST_CACHE.mkdir(parents=True, exist_ok=True)
    asset_id = _ICON_HORIZ_CONST_ASSET[model]
    cached = _ICON_CONST_CACHE / asset_id
    if cached.exists():
        LOG.info("Using cached %s constants from %s", model, cached)
        return cached
    collection = _ICON_STAC_COLLECTION[model]
    url = _STAC_ASSETS_URL.format(collection=collection)
    LOG.info("Fetching %s constants download URL from %s", model, url)
    with urllib.request.urlopen(url) as resp:
        assets = json.load(resp)["assets"]
    for asset in assets:
        if asset["id"] == asset_id:
            href = asset["href"]
            break
    LOG.info("Downloading %s constants to %s", model, cached)
    tmp = cached.with_name(cached.name + f".{os.getpid()}.tmp")
    try:
        urllib.request.urlretrieve(href, tmp)
        tmp.rename(cached)
    except Exception:
        tmp.unlink(missing_ok=True)
        if cached.exists():
            # Another parallel job already downloaded and renamed successfully.
            return cached
        raise
    return cached


def _select_valid_times(ds, times: np.datetime64, strict: bool = False):
    # (handle special case where some valid times are not in the dataset, e.g. at the end)
    times_np = np.asarray(times, dtype="datetime64[ns]")
    times_included = np.isin(times_np, ds.time.values)
    if times_included.all():
        return ds.sel(time=times_np)
    elif times_included.any():
        missing = times_np[~times_included]
        if strict:
            raise ValueError(
                f"Some valid times are not included in the dataset:\n{missing}"
            )
        LOG.warning(
            "Some valid times are not included in the dataset: \n%s",
            missing,
        )
        return ds.sel(time=times_np[times_included])
    else:
        raise LookupError(
            "Valid times are not included in the dataset. "
            "Please check the valid times and the dataset."
        )


def parse_steps(steps: str) -> list[int]:
    # check that steps is in the format "start/stop/step"
    if "/" not in steps:
        raise ValueError(f"Expected steps in format 'start/stop/step', got '{steps}'")
    if len(steps.split("/")) != 3:
        raise ValueError(f"Expected steps in format 'start/stop/step', got '{steps}'")
    start, end, step = map(int, steps.split("/"))
    return list(range(start, end + 1, step))


def _load_icon_topography(const_grib: Path) -> np.ndarray:
    """Return HSURF [m] from an ICON constants GRIB file."""
    ds = load_from_grib_file(const_grib, {"parameter.variable": "HSURF"})
    return ds["HSURF"].values.astype(np.float32).ravel()


def _try_assign_elevation(ds: xr.Dataset) -> xr.Dataset:
    """Attempt to attach elevation from a known ICON grid NC file.

    Matches by comparing the size of the ``values`` dimension to the number of
    cells in each candidate grid file.  Silently returns the dataset unchanged
    when no match is found (e.g. non-ICON or custom grids).
    """
    if "values" not in ds.dims:
        return ds
    n = ds.sizes["values"]
    for model in _ICON_STAC_COLLECTION:
        try:
            const_grib = _fetch_icon_const_grib(model)
        except Exception as e:
            LOG.warning("Could not fetch %s constants: %s", model, e)
            continue
        topo = _load_icon_topography(const_grib)
        if len(topo) == n:
            LOG.info("Assigned elevation from %s (%d cells)", const_grib.name, n)
            return ds.assign_coords(elevation=("values", topo))
    LOG.warning(
        "Could not assign elevation: no ICON constants GRIB matches values=%d", n
    )
    return ds


def _open_analysis_zarr(root: Path, params: list[str]) -> xr.Dataset:
    """Open an anemoi analysis zarr lazily with variable selection and dataset preparation.

    Does everything _load_analysis_data_from_zarr does before the reftime-
    dependent time selection: opens the store, selects variables, recovers
    spatial shape, sets lat/lon coords, converts units, and derives elevation.
    Returns a dask-backed Dataset with a 'time' dimension spanning all dates.
    """
    # Always include FIS so we can derive an elevation coordinate below
    params_with_altitude = list(dict.fromkeys(params + ["FIS"]))

    USE_IFS_NAMES = {"-co2-", "-ea-", "ifsnames"}
    is_ifs = any(tag in root.name for tag in USE_IFS_NAMES)

    if is_ifs:
        zarr_names = {p: _icon_to_ifs_name(p) for p in params_with_altitude}
    else:
        zarr_names = {
            p: f"{p}_1H" if p in _ACCUMULATABLE_PARAMS else p
            for p in params_with_altitude
        }

    ds = xr.open_zarr(root, consolidated=False)
    ds = ds.set_index(time="dates")
    ds = ds.assign_coords({"variable": ds.attrs["variables"]})

    # Skip params the analysis does not provide (e.g. HZEROCL in KENDA), as for INCA.
    unavailable = [p for p in params if zarr_names[p] not in ds.attrs["variables"]]
    if unavailable:
        LOG.warning(
            "%s does not provide %s; these parameters are skipped.",
            root.name,
            unavailable,
        )
        params_with_altitude = [p for p in params_with_altitude if p not in unavailable]

    # select variables and squeeze ensemble dimension
    ds = ds.sel(variable=[zarr_names[p] for p in params_with_altitude]).squeeze(
        "ensemble", drop=True
    )

    # recover original 2D shape (not present for global Gaussian grids)
    if "field_shape" in ds.attrs and len(ds.attrs["field_shape"]) == 2:
        ny, nx = ds.attrs["field_shape"]
        y_idx, x_idx = np.unravel_index(np.arange(ny * nx), shape=(ny, nx))
        ds = ds.assign_coords({"y": ("cell", y_idx), "x": ("cell", x_idx)})
        ds = ds.set_index(cell=("y", "x"))
        ds = ds.unstack("cell")

    if "latitudes" in ds and "longitudes" in ds:
        ds = ds.rename({"latitudes": "latitude", "longitudes": "longitude"})
    if "latitude" in ds and "longitude" in ds:
        ds = ds.set_coords(["latitude", "longitude"])
    cloud_max = {
        p: float(ds["maximum"].sel(variable=zarr_names[p]))
        for p in _CLOUD_PARAMS & set(params_with_altitude)
    }
    ds = (
        ds["data"]
        .to_dataset("variable")
        .rename({v: k for k, v in zarr_names.items() if v in ds["variable"].values})
    )

    # Unit conversion: m -> mm for TOT_PREC (zarr stores in m)
    if "TOT_PREC" in ds:
        ds["TOT_PREC"] = ds["TOT_PREC"] * 1000
    # KENDA keeps ICON's missing-value marker for CIN
    ds = _mask_icon_missing_values(ds)

    is_ecmwf = root.name.startswith("aifs-")
    for p, vmax in cloud_max.items():
        if is_ecmwf:
            ds[p] = ds[p] * 100
        _check_cloud_percent(p, vmax * (100 if is_ecmwf else 1), root.name)

    # rename 'cell' dimension to 'values' (it's earthkit-data default for flattened spatial dim)
    if "cell" in ds.dims:
        ds = ds.rename({"cell": "values"})

    # Derive elevation from FIS (surface geopotential, m²/s²) and assign as coordinate.
    # FIS is constant in time, so drop the time dimension to get a purely spatial coord.
    if "FIS" in ds:
        elevation = ekdv.geopotential_height_from_geopotential(
            ds["FIS"].isel(time=0, drop=True)
        )
        ds = ds.assign_coords(elevation=elevation).drop_vars(["FIS"])

    # Drop grid points with undefined (NaN) coordinates. This can occur when
    # xarray opens a zarr dataset whose lat/lon arrays have fill_value=0.0: any
    # grid point sitting exactly on 0° longitude is masked to NaN by xarray even
    # though it is a valid point in the raw zarr (e.g. aifs-ea-an-oper o96 ERA5
    # dataset has 192 such points).
    if "values" in ds.dims and "latitude" in ds.coords and "longitude" in ds.coords:
        valid = np.isfinite(ds["latitude"].values) & np.isfinite(ds["longitude"].values)
        if not valid.all():
            LOG.warning(
                "Dropping %d grid point(s) with undefined lat/lon from truth dataset.",
                int((~valid).sum()),
            )
            ds = ds.isel(values=valid)

    return ds


def open_truth_zarr(root: Path, params: list[str]) -> xr.Dataset:
    """Open truth zarr lazily for repeated per-reftime selection.

    Use this before a reftime loop and pass the result as ``lazy_ds`` to
    ``load_truth_data`` to avoid re-opening the store on every iteration.
    Only supported for ``.zarr`` roots.
    """
    return _open_analysis_zarr(root, _analysis_load_params(params))


def _analysis_load_params(params: list[str]) -> list[str]:
    """Params to load from an analysis: the base params, plus surface pressure
    PS to mask below-ground pressure levels (see mask_below_ground)."""
    load_params = get_base_params(params)
    if any(parse_pressure_level_param(p) for p in params) and "PS" not in load_params:
        load_params.append("PS")
    return load_params


def _load_analysis_data_from_zarr(
    root: Path,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    lazy_ds: xr.Dataset | None = None,
) -> xr.Dataset:
    """Load analysis data from an anemoi-generated Zarr dataset.

    Returns a dataset with 'step' dimension (timedelta from reftime).
    Accumulatable params (e.g. TOT_PREC) are always 1H period-accumulated in
    analysis zarrs — ICON stores them as TOT_PREC_1H, IFS as tp. Both are
    converted to cumulative-from-start via accumulate_from_hourly so that
    _disaggregated_and_derived_params can disaggregate them uniformly.

    Pass a pre-opened ``lazy_ds`` (from ``open_truth_zarr``) to skip
    re-opening the zarr store on every call.
    """
    ds = lazy_ds if lazy_ds is not None else _open_analysis_zarr(root, params)
    params = [p for p in params if p in ds]  # unavailable params were skipped

    ref_np = np.datetime64(reftime, "ns")
    accum_params = [p for p in params if p in _ACCUMULATABLE_PARAMS]
    plain = [p for p in params if p not in accum_params]

    vars_out: dict[str, xr.DataArray] = {}

    # Plain params: select at steps and assign step coords
    if plain:
        plain_times = ref_np + np.asarray(steps, dtype="timedelta64[h]")
        ds_plain = _select_valid_times(ds[plain], plain_times)
        step_td = (ds_plain["time"].values - ref_np).astype("timedelta64[ns]")
        ds_plain = ds_plain.assign_coords(step=("time", step_td)).swap_dims(
            {"time": "step"}
        )
        vars_out.update({p: ds_plain[p] for p in plain if p in ds_plain})

    # Accum params (renamed to TOT_PREC): load all hourly data, then accumulate
    if accum_params:
        max_step = max(steps)
        hourly_times = ref_np + np.arange(1, max_step + 1, dtype="timedelta64[h]")
        ds_hourly = _select_valid_times(ds[accum_params], hourly_times)
        step_td = (ds_hourly["time"].values - ref_np).astype("timedelta64[ns]")
        ds_hourly = ds_hourly.assign_coords(step=("time", step_td)).swap_dims(
            {"time": "step"}
        )
        for p in accum_params:
            vars_out[p] = accumulate_from_hourly(ds_hourly[p], steps)

    return xr.Dataset(vars_out)


def _collect_ml_grib_files(root: Path, steps: list[int] | None = None) -> list[Path]:
    """Return GRIB files for an ML inference run (flat directory layout).

    When `steps` is provided, the discovered files are filtered to those whose
    name ends with ``_{step:03d}.grib``.
    """
    # TODO: this glob pattern is a dirty fix for anemoi-inference writing outputs
    # with wrong formatting. Eventually we will either have to have a fix upstream
    # or write a single output file.
    files = sorted(root.glob("20*.grib"))
    if steps is None:
        return files

    # again, two different patterns might be used for step formatting
    suffixes = {f"_{step:03d}.grib" for step in steps}
    suffixes |= {f"_{step}.grib" for step in steps}
    return [f for f in files if any(f.name.endswith(s) for s in suffixes)]


def _collect_icon_archive_files(
    root: Path,
    reftime: datetime,
    steps: list[int],
    member_id: str = "000",
    pressure_levels: bool = False,
) -> list[Path]:
    """Return surface GRIB files for one member of an ICON operational archive.

    `root` is the top-level ICON directory, e.g.
    ``/store_new/mch/msopr/osm/ICON-CH1-EPS``. The FCST<year> subdirectory
    is derived automatically from `reftime`. With `pressure_levels`, the
    pressure-level files (suffix ``p``, e.g. T/U/V/QV/FI at 500/700/850 hPa) are
    added where they exist; the archive has none for the median member.
    """
    fcst_root = root / f"FCST{reftime:%y}"
    reftime_dirs = sorted(fcst_root.glob(f"{reftime:%y%m%d%H}_*"))
    if not reftime_dirs:
        raise ValueError(
            f"No archive subdirectory found for {reftime:%y%m%d%H} in {fcst_root}"
        )
    reftime_dir = reftime_dirs[-1]
    LOG.info("Reading member %s from %s", member_id, reftime_dir)

    if "ICON-CH1-EPS" in root.parts:
        gribname = "i1eff"
    elif "ICON-CH2-EPS" in root.parts:
        gribname = "i2eff"
    else:
        raise ValueError(
            f"Cannot determine model from path (expected ICON-CH1-EPS or "
            f"ICON-CH2-EPS): {root}"
        )

    files = [
        reftime_dir / "grib" / f"{gribname}{lt // 24:02}{lt % 24:02}0000_{member_id}"
        for lt in steps
    ]
    if pressure_levels:
        pl_files = [f.with_name(f"{f.name}p") for f in files]
        missing = [f for f in pl_files if not f.exists()]
        if missing:
            LOG.warning(
                "%d of %d pressure-level files missing for member %s, e.g. %s",
                len(missing),
                len(pl_files),
                member_id,
                missing[0],
            )
        files += [f for f in pl_files if f.exists()]
    return files


def _discover_icon_member_ids(
    root: Path, reftime: datetime, steps: list[int]
) -> list[str]:
    """Return sorted list of numeric member IDs present in the ICON archive for `reftime`."""
    first_file = _collect_icon_archive_files(root, reftime, [steps[0]])[0]
    prefix = first_file.name.rsplit("_", 1)[0]
    return sorted(
        p.name.rsplit("_", 1)[1] for p in first_file.parent.glob(f"{prefix}_???")
    )


def load_from_grib_file(file: str | list[str], sel_kwargs: dict | list[dict]):
    """Load the fields matching ``sel_kwargs`` into a Dataset.

    ``sel_kwargs`` can be a list of selections (e.g. surface fields, and upper-air
    fields on given pressure levels); their fields are merged.
    """
    # Coerce Path objects to str: earthkit-data unwraps a single-element list
    # into one File source without converting, and then fails on non-str paths.
    if isinstance(file, (list, tuple)):
        file = [str(f) for f in file]
    else:
        file = str(file)
    fieldlist = ekd.from_source("file", file, lazily=True).to_fieldlist()
    if isinstance(sel_kwargs, dict):
        return fieldlist_to_xarray(fieldlist.sel(**sel_kwargs))
    # Merge the selections as datasets: `+` on earthkit fieldlists drops fields.
    return xr.merge(
        [fieldlist_to_xarray(fieldlist.sel(**kw)) for kw in sel_kwargs],
        compat="no_conflicts",
        combine_attrs="drop_conflicts",
        join="outer",
    )


def _grib_selections(params: list[str]) -> list[dict]:
    """GRIB selections for ``params``: one for single-level fields, and one per
    upper-air variable for the requested pressure levels ('T_850' → variable T
    at 850 hPa), each also matching the IFS shortName (2t, t, q, ...)."""
    plain: list[str] = []
    levels: dict[str, set[int]] = {}
    for p in params:
        pl = parse_pressure_level_param(p)
        if pl is None:
            plain.append(p)
        else:
            levels.setdefault(pl[0], set()).add(pl[1])
    selections = []
    if plain:
        names = list(
            dict.fromkeys(plain + [_ICON_TO_IFS[p] for p in plain if p in _ICON_TO_IFS])
        )
        selections.append({"parameter.variable": names})
    for var, lvls in levels.items():
        names = [var] + ([_ICON_TO_IFS_PL[var]] if var in _ICON_TO_IFS_PL else [])
        selections.append(
            {
                "parameter.variable": names,
                "vertical.level_type": "pressure",
                "vertical.level": sorted(lvls),
            }
        )
    return selections


def variable_name_profile(
    level_type: Literal[
        "height_above_ground_level",
        "mean_sea",
        "surface",
        "pressure",
        "entire_atmosphere",
        "isothermZero",
        "atmMU",
        "atmML",
        "pressure_layer",
    ],
) -> dict[str, Any]:
    """Resolve variable name profile based on the level type."""
    if level_type in [
        "height_above_ground_level",
        "mean_sea",
        "surface",
        "entire_atmosphere",
        # single-level ICON fields: HZEROCL, SNOWLMT, CAPE_*, CIN_*
        "isothermZero",
        "atmMU",
        "atmML",
        "pressure_layer",
    ]:
        return {}
    elif level_type == "pressure":
        return {
            "variable_key": "p_l",
            "remapping": {"p_l": "{parameter.variable}_{vertical.level}"},
        }
    else:
        raise ValueError(f"Unsupported level type: {level_type}")


def fieldlist_to_xarray(fieldlist) -> xr.Dataset:
    ds = xr.Dataset()
    if len(fieldlist) == 0:
        return ds
    for level_type_group in fieldlist.group_by("vertical.level_type"):
        # earthkit-data should return the group key...TODO: open issue?
        level_type = level_type_group.get("vertical.level_type")[0]
        profile = XARRAY_ENGINE_PROFILE | variable_name_profile(level_type)
        _ds = level_type_group.to_xarray(**profile, allow_holes=True)
        ds = ds.merge(
            _ds, compat="no_conflicts", combine_attrs="drop_conflicts", join="outer"
        )
    return ds


def _ensure_accum_ic(cumul: xr.DataArray, steps: list[int]) -> xr.DataArray:
    """Ensure a zero initial condition at step 0 in a cumulative-from-start field.

    Should be called before any disaggregation when 0 is in load_steps.
    Handles two modes:
      (a) step 0 is absent entirely → prepend a zero-filled slice
      (b) step 0 is present but all-NaN → fill with zeros
    Only acts when 0 is in steps; other steps are genuine data and
    must not be zero-filled.
    """
    if 0 not in steps:
        return cumul
    step0_td = np.timedelta64(0, "ns")
    step0_idx = np.where(cumul["step"].values == step0_td)[0]
    if step0_idx.size == 0:
        LOG.info("Step 0 of cumulative field missing; prepending zeros (IC = 0).")
        zero = xr.zeros_like(cumul.isel(step=[0])).assign_coords(step=[step0_td])
        cumul = xr.concat([zero, cumul], dim="step")
    elif cumul[{"step": int(step0_idx[0])}].isnull().all():
        LOG.info("Step 0 of cumulative field is all-NaN; filling with zeros (IC = 0).")
        cumul[{"step": int(step0_idx[0])}] = 0.0
    return cumul


def _disaggregate_accum(cumul: xr.DataArray, steps: list[int], n: int) -> xr.DataArray:
    """Compute n-hour period accumulations from a cumulative-from-start field.

    For each step s in steps where s >= n: result[s] = cumul[s] - cumul[s-n],
    clipped to 0. For steps s < n (window extends before model start), result is NaN.
    If cumul lacks any required step (e.g. 6-hourly source with n=1 requested), the
    corresponding result is NaN — no KeyError is raised.
    Raises ValueError if any valid window gives significantly negative values (data is
    not actually cumulative from start).
    """
    step_coords = [np.timedelta64(s, "h") for s in steps]
    valid_steps = [s for s in steps if s >= n]

    # Reindex cumul to cover every step we need (both s and s-n for valid windows).
    # Missing steps in the source become NaN, so a coarser-resolution cumul (e.g.
    # 6-hourly) naturally produces all-NaN results for a finer aggregation (e.g. n=1).
    needed = sorted(
        {np.timedelta64(s, "h") for s in steps}
        | {np.timedelta64(s - n, "h") for s in valid_steps}
    )
    cumul_r = cumul.reindex(
        step=needed
    )  # default fill: NaN for float, NaT for datetime

    result = xr.full_like(cumul_r.sel(step=step_coords), fill_value=np.nan)

    for s in valid_steps:
        s_td = np.timedelta64(s, "h")
        result.loc[{"step": s_td}] = cumul_r.sel(step=s_td) - cumul_r.sel(
            step=np.timedelta64(s - n, "h")
        )

    if valid_steps:
        valid_min = float(
            result.sel(step=[np.timedelta64(s, "h") for s in valid_steps])
            .min()
            .compute()
        )
        if valid_min < -0.1:
            raise ValueError(
                f"Disaggregated field has significantly negative values "
                f"(min={valid_min:.3e}); the source field may already be "
                "period-accumulated rather than cumulative-from-start."
            )
    return result.clip(min=0)  # clip leaves NaN intact


def _load_forecast_data_from_grib(files: list[Path], params: list[str]) -> xr.Dataset:
    """Load forecast data from a list of GRIB files. Returns raw fields as-is.

    External callers should use :func:`load_forecast_data`, which handles
    param expansion, step expansion, IC synthesis, and disaggregation.
    Cumulative-from-start fields (e.g. TOT_PREC) are returned without
    disaggregation — that is the caller's responsibility.
    """
    # Selections include IFS aliases so that global-model GRIB files (which use
    # IFS shortNames like "tp", "2t", "t") are also matched.
    ds = load_from_grib_file(files, _grib_selections(params))
    ds = _rename_ifs_pressure_levels(rename_ifs_to_icon(ds, _IFS_TO_ICON))
    return _mask_icon_missing_values(ds)


def _mask_icon_missing_values(ds: xr.Dataset) -> xr.Dataset:
    """Replace ICON's missing-value markers (see _ICON_MISSING_VALUE_THRESHOLDS) by NaN."""
    for p, threshold in _ICON_MISSING_VALUE_THRESHOLDS.items():
        if p in ds.data_vars:
            ds[p] = ds[p].where(ds[p] > threshold)
    return ds


def _jretrieve_df_to_xarray(df, short_names, catalog) -> xr.Dataset:
    """Pivot long-form jretrieve obs into a (time, values) cube aligned to the
    catalog, NaN-filled for missing cells."""
    station_to_idx = {sid: i for i, sid in enumerate(catalog.station_id)}
    if df.empty:
        time_index = pd.DatetimeIndex([])
    else:
        df = df.copy()
        df["time"] = pd.to_datetime(df["termin"].astype(str), format="%Y%m%d%H%M%S")
        time_index = pd.DatetimeIndex(sorted(df["time"].unique()))
    n_t, n_s = len(time_index), catalog.n
    coords = {
        "time": ("time", time_index.values.astype("datetime64[ns]")),
        "values": ("values", catalog.nat_abbr),
        "latitude": ("values", catalog.latitude),
        "longitude": ("values", catalog.longitude),
        "elevation": ("values", catalog.elevation),
    }
    data_vars: dict[str, tuple] = {}
    if df.empty:
        for p in short_names:
            data_vars[p] = (("time", "values"), np.full((n_t, n_s), np.nan, np.float32))
    else:
        time_to_idx = {t: i for i, t in enumerate(time_index)}
        df["_si"] = df["station"].map(station_to_idx)
        df["_ti"] = df["time"].map(time_to_idx)
        df = df.dropna(subset=["_si", "_ti"])
        df["_si"] = df["_si"].astype(int)
        df["_ti"] = df["_ti"].astype(int)
        for p in short_names:
            arr = np.full((n_t, n_s), np.nan, dtype=np.float32)
            if p in df.columns:
                arr[df["_ti"].to_numpy(), df["_si"].to_numpy()] = df[p].to_numpy(
                    dtype=np.float32
                )
            data_vars[p] = (("time", "values"), arr)
    return xr.Dataset(data_vars=data_vars, coords=coords)


# ICON parameter names -> DWH (SwissMetNet) short names.
DWH_PARAM_MAP = {
    "T_2M": "tre200s0",
    "TD_2M": "tde200s0",
    "PS": "prestas0",
    "PMSL": "pp0qffs0",
    "TOT_PREC1": "rre150h0",
    "TOT_PREC6": "rre006i0",
    "TOT_PREC12": "rre012i0",
    "TOT_PREC24": "rre024i0",
    "TOT_PREC48": "rre048i0",
    "TOT_PREC72": "rre072i0",
    "FF_10M": "fkl010z0",
    "SP_10M": "fkl010z0",
    "DD_10M": "dkl010z0",
    "VMAX_10M": "fkl010z1",
    "RELHUM_2M": "ure200s0",
}
# TW_2M is derived from these (DERIVED_PARAMS), as for ICON baselines.
DWH_TW_2M_INPUTS = ("tre200s0", "tde200s0", "prestas0")
DWH_WIND_SPEED = "fkl010z0"
DWH_WIND_DIR = "dkl010z0"
DWH_CELSIUS_TO_KELVIN = {"tre200s0", "tde200s0"}
DWH_HPA_TO_PA = {"prestas0", "pp0qffs0"}


def load_obs_data_from_jretrieve(
    root, reftime: datetime, steps: list[int], params: list[str]
) -> xr.Dataset:
    """Load SwissMetNet (SMN) surface observations from the DWH via jretrievedwh.

    ``root`` is a marker string selecting stations, e.g. ``jretrievedwh:SwissMetNet``
    (default group), ``jretrievedwh:locations=ARO,KLO``, or
    ``jretrievedwh:bbox=45.8,47.8,5.9,10.5`` (optionally ``;stage=devt``). Returns
    a Dataset with dims (time, values), values=nat_abbr, latitude/longitude coords,
    variables renamed to ICON names in SI units (T/TD in Kelvin, pressure in Pa).
    Only the requested hourly valid times are kept.
    """
    from data_input import jretrieve as jr

    stations, stage, seq_type, use_limitation, quality_info = jr.parse_selection(root)
    jr.check_prerequisites(stage)

    want_uv = "U_10M" in params or "V_10M" in params
    short_names: list[str] = [DWH_PARAM_MAP[p] for p in params if p in DWH_PARAM_MAP]
    if want_uv:
        short_names += [DWH_WIND_SPEED, DWH_WIND_DIR]
    if "TW_2M" in params:
        short_names += list(DWH_TW_2M_INPUTS)
    short_names = list(dict.fromkeys(short_names))
    if not short_names:
        raise ValueError(f"No DWH parameter mapping for requested params: {params}")

    start = reftime
    end = start + timedelta(hours=max(steps))
    if len(steps) > 1:
        end += timedelta(hours=steps[-1] - steps[-2])

    catalog = jr.StationCatalog.from_meta(
        jr.fetch_meta(
            stations=stations, params=short_names, seq_type=seq_type, stage=stage
        )
    )
    step_hours = (steps[1] - steps[0]) if len(steps) > 1 else 1
    df = jr.fetch_data(
        stations=stations,
        params=short_names,
        start=start,
        end=end,
        increment_minutes=step_hours * 60,
        seq_type=seq_type,
        stage=stage,
        use_limitation=use_limitation,
        quality_info=quality_info,
    )
    raw = _jretrieve_df_to_xarray(df, short_names, catalog)

    def _dwh_to_si(short: str) -> xr.DataArray:
        """DWH parameter ``short`` from ``raw`` in SI units (°C → K, hPa → Pa)."""
        var = raw[short]
        if short in DWH_CELSIUS_TO_KELVIN:
            return var - ZERO_KELVIN
        if short in DWH_HPA_TO_PA:
            return var * 100.0
        return var

    out = xr.Dataset(coords=raw.coords)
    for icon, short in DWH_PARAM_MAP.items():
        if icon in params and short in raw:
            out[icon] = _dwh_to_si(short)
    if want_uv and DWH_WIND_SPEED in raw and DWH_WIND_DIR in raw:
        ff = raw[DWH_WIND_SPEED]
        dd_rad = np.deg2rad(raw[DWH_WIND_DIR])
        if "U_10M" in params:
            out["U_10M"] = -ff * np.sin(dd_rad)
        if "V_10M" in params:
            out["V_10M"] = -ff * np.cos(dd_rad)
    if "TW_2M" in params and all(s in raw for s in DWH_TW_2M_INPUTS):
        t_2m, td_2m, ps = (_dwh_to_si(short) for short in DWH_TW_2M_INPUTS)
        out["TW_2M"] = compute_derived(
            xr.Dataset({"T_2M": t_2m, "TD_2M": td_2m, "PS": ps}), "TW_2M"
        )

    out = out.dropna("values", how="all")
    times = np.datetime64(reftime) + np.asarray(steps, dtype="timedelta64[h]")
    result = _select_valid_times(out, times, strict=True)

    # Per-variable station-coverage log, so ground-truth coverage can be compared
    # against what was actually available to nudge.
    n_total = result.sizes["values"]
    for name in result.data_vars:
        n_valid = int(result[name].notnull().any("time").sum())
        LOG.info("Stations with valid %s: %d / %d stations", name, n_valid, n_total)

    return result


def load_station_coords(
    stations: list[str], param: str, stage: str = "prod"
) -> xr.Dataset:
    """Coordinates of SwissMetNet stations, by nat_abbr, from the DWH metadata.

    Used to sample gridded data at stations when the truth itself carries no
    station coordinates (e.g. an analysis zarr). Stations are looked up through
    ``param``'s DWH parameter and 2m temperature, so stations without a sensor
    for ``param`` (e.g. no rain gauge) are still found. Returns an empty-variable
    Dataset on the ``values`` dimension with ``latitude``, ``longitude`` and
    ``elevation`` coords; stations unknown to the DWH are absent.
    """
    from data_input import jretrieve as jr

    jr.check_prerequisites(stage)
    params = list(dict.fromkeys([DWH_PARAM_MAP.get(param, "tre200s0"), "tre200s0"]))
    catalog = jr.StationCatalog.from_meta(
        jr.fetch_meta(
            stations={"locations": list(stations)}, params=params, stage=stage
        )
    )
    return xr.Dataset(
        coords={
            "values": catalog.nat_abbr.astype(str),
            "latitude": ("values", catalog.latitude),
            "longitude": ("values", catalog.longitude),
            "elevation": ("values", catalog.elevation),
        }
    )


def is_inca_archive(root) -> bool:
    """True for a path into the INCA-CH archive, i.e. one with an ``INCA`` directory."""
    return "INCA" in Path(root).parts


TruthType = Literal["anemoi_dataset", "jretrieve", "inca"]


def truth_type(root) -> TruthType:
    """Classify a ``truth.root`` value: an anemoi dataset (``.zarr``, e.g. KENDA),
    ``jretrievedwh:<selector>`` for DWH station observations, or the INCA archive.

    Any ``.zarr`` path is taken to be an anemoi dataset; other zarr layouts are
    not supported.
    """
    if Path(root).suffix == ".zarr":
        return "anemoi_dataset"
    if "jretrieve" in str(root):
        return "jretrieve"
    if is_inca_archive(root):
        return "inca"
    raise ValueError(
        f"Unsupported truth root: {root}. Expected an anemoi dataset ('.zarr'), "
        "'jretrievedwh:<selector>', or a path with an 'INCA' directory."
    )


def load_truth_data(
    root,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    lazy_ds: xr.Dataset | None = None,
) -> xr.Dataset:
    """Load truth data from an analysis (Zarr dataset or INCA archive) or from DWH
    observations via jretrieve.

    Handles derived and aggregated params transparently (same contract as
    load_forecast_data): SP_10M is computed from U_10M/V_10M (RELHUM_2M from
    T_2M/TD_2M, ...), unless INCA provides it; TOT_PREC6 is disaggregated from
    cumulative TOT_PREC; plain TOT_PREC is returned as-is.
    Returns a dataset with 'time' dimension (valid datetimes).

    Pass ``lazy_ds`` (from ``open_truth_zarr``) to reuse a pre-opened zarr
    store across multiple reftimes instead of reopening it on every call.

    Pressure-level params (T_850, ...) are NaN where the level is below ground,
    according to the analysed surface pressure (see mask_below_ground).
    """
    kind = truth_type(root)
    if kind == "anemoi_dataset":
        LOG.info("Loading ground truth from an analysis zarr dataset...")
        load_params = _analysis_load_params(params)
        load_steps = get_steps(steps, params)
        ds = _load_analysis_data_from_zarr(
            root, reftime, load_steps, load_params, lazy_ds=lazy_ds
        )
        # Mask the loaded fields, so that derived params (SP_850) are masked too.
        ds = mask_below_ground(ds, load_params)
        truth = _analysis_to_truth(ds, reftime, steps, params)
        if "PS" not in params:
            truth = truth.drop_vars("PS", errors="ignore")
    elif kind == "jretrieve":
        LOG.info("Loading ground truth from JRetrieve...")
        truth = load_obs_data_from_jretrieve(
            root=root,
            reftime=reftime,
            steps=steps,
            params=params,
        )
    elif kind == "inca":
        LOG.info("Loading ground truth from INCA analyses...")
        # INCA provides some derived params natively (e.g. DD_10M, TW_2M, TOT_SNOW).
        load_params = get_base_params(params, native=inca.SUPPORTED_PARAMS)
        load_steps = get_steps(steps, params)
        ds = inca.load_inca_analysis(root, reftime, load_steps, load_params)
        truth = _analysis_to_truth(ds, reftime, steps, params)
    return truth


def _analysis_to_truth(
    ds: xr.Dataset, reftime: datetime, steps: list[int], params: list[str]
) -> xr.Dataset:
    """Turn a gridded analysis with a 'step' dimension into truth data.

    Applies disaggregation and derived params, then replaces 'step' by the
    valid 'time' dimension.
    """
    ds = _disaggregated_and_derived_params(ds, steps, params)
    # Restore time dimension: convert step offsets back to valid datetimes.
    # Drop 'step' before returning — it's a non-dim coord indexed by 'time'
    # that conflicts with the 'step' dimension of fcst["valid_time"] when
    # truth is used as truth.sel(time=fcst["valid_time"]) downstream.
    ref_np = np.datetime64(reftime, "ns")
    time_vals = ref_np + ds["step"].values.astype("timedelta64[ns]")
    ds = ds.assign_coords(time=("step", time_vals)).swap_dims({"step": "time"})
    ds = ds.drop_vars("step")
    return ds.compute().chunk(
        {"time": 1, "y": -1, "x": -1}
        if "y" in ds.dims and "x" in ds.dims
        else {"time": 1, "values": -1}
    )


def _load_INCA_baseline_from_netcdf(
    root: Path,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    freq: str = "1h",
    fill_missing_files: bool = True,
) -> xr.Dataset:
    """Load INCA analysis/nowcast data from per-variable NetCDF files.

    Files are read from {root}/{year}/{month}/{VAR}_INCA_{YYYYmmddHHMM}.nc.
    Each INCA variable lives in a separate file and covers 6 hours from reftime.

    Args:
        root:    Base directory of the INCA archive, e.g.
                 Path("/store_new/mch/msclim/INCA"). Year and month
                 subdirectories are appended automatically.
        reftime: Reference time (forecast initialisation time). Used to locate
                 the source files and to build the output time coordinate.
        steps:   List of step indices interpreted as multiples of freq.
                 freq='1h'  : integers 0–6  (hours from reftime).
                 freq='10min': integers 0–36 (× 10 min from reftime).
                 freq='5min' : integers 0–72 (× 5 min from reftime).
        params:  List of output variable names. Supported values:

                   param     description               unit     freq       source    native   src unit  avail.from
                   --------  ------------------------  -------  ---------  --------  -------  --------  -------
                   T_2M      2 m temperature           K        1h/10min   TT        1h       °C        2022
                   TD_2M     2 m dewpoint temperature  K        1h/10min   TD        1h       °C        2022
                   TOT_PREC  total precipitation       kg m-2   1h/10min   RR        10min    mm/h      2022
                   TOT_PREC  total precipitation       kg m-2   5min       RP        5min     mm/h      2025-05
                   FF_10M    10 m wind speed           m/s      1h         FF        1h       m/s       2022
                   FF_10M    10 m wind speed           m/s      10min      FF_10min  10min    m/s       2025-05
                   DD_10M    10 m wind direction       °        1h         DD        1h       °         2022
                   DD_10M    10 m wind direction       °        10min      DD_10min  10min    °         2025-05
                   VMAX_10M  10 m wind gust            m/s      1h         WG        1h       m/s       2022
                   VMAX_10M  10 m wind gust            m/s      10min      WG_10min  10min    m/s       2025-05
                   CLCT      total cloud cover         %        1h/10min   CT        10min    %         2022
                   U_10M     10 m zonal wind           m/s      1h/10min   derived from DD_10M, FF_10M
                   V_10M     10 m meridional wind      m/s      1h/10min   derived from DD_10M, FF_10M

                 U_10M and V_10M use the meteorological convention: DD is
                 the direction the wind blows FROM, clockwise from North.
                 freq='5min' only supports TOT_PREC.
        freq:    Output time granularity: '1h' (default), '10min', or '5min'.
                 steps are interpreted as multiples of this interval.
                 Max step: 6 for '1h', 36 for '10min', 72 for '5min'.
                 freq='5min' only supports TOT_PREC (from RP, avail. since 2025-05-14).
                 At freq='10min', T_2M and TD_2M (hourly native) have NaN at
                 non-hourly timestamps.
        fill_missing_files: If True, missing files are filled with NaN arrays instead
                 of raising. Defaults to True.
    Returns:
        xr.Dataset with dimensions (step, y, x) and coordinates:
          x, y                     – Swiss CH1903 (EPSG:21781) easting/northing [m]
          latitude, longitude      – WGS84 latitude/longitude [°], shape (y, x),
                                     derived from CH1903 via pyproj
          elevation                – surface altitude [m], shape (y, x), from
                                     INCA1km_topography_parameters.nc (DEM variable)
          step                     – forecast lead time (timedelta64[ns])
          valid_time               – absolute timestamps (datetime64[ns])
          forecast_reference_time  – scalar reference time (datetime64[ns])
        in case one or more variables are missing return array(s) filled with NaNs
    """
    # INCA grid in CH1903/LV03 (EPSG:21781): 1 km spacing, 710 × 640 points
    # Used only as fallback dimensions for NaN-fill arrays when a file is missing.
    _INCA_CHX = np.arange(255500, 965500, 1000, dtype=np.float64)
    _INCA_CHY = np.arange(-159500, 480500, 1000, dtype=np.float64)

    def _chxy_to_latlon(x_1d, y_1d) -> dict:
        x_2d, y_2d = np.meshgrid(x_1d, y_1d)
        lon_2d, lat_2d = Transformer.from_crs(
            "EPSG:21781", "EPSG:4326", always_xy=True
        ).transform(x_2d, y_2d)
        return {
            "latitude": (
                ("y", "x"),
                lat_2d,
                {"units": "degrees_north", "long_name": "latitude"},
            ),
            "longitude": (
                ("y", "x"),
                lon_2d,
                {"units": "degrees_east", "long_name": "longitude"},
            ),
        }

    def _nan_array(units: str) -> xr.DataArray:
        return xr.DataArray(
            np.full(
                (len(valid_times), len(_INCA_CHY), len(_INCA_CHX)),
                np.nan,
                dtype=np.float32,
            ),
            dims=["valid_time", "y", "x"],
            coords={
                "valid_time": valid_times,
                "y": _INCA_CHY,
                "x": _INCA_CHX,
                **_chxy_to_latlon(_INCA_CHX, _INCA_CHY),
            },
            attrs={"units": units},
        )

    def _open_convert(rt: datetime, pfx: str) -> tuple[Path, xr.DataArray | None]:
        """Open an INCA file and apply unit conversion.

        Returns (path, DataArray) on success, (path, None) when the file is missing.
        """
        fp = (
            root
            / f"{rt.year:04d}"
            / f"{rt.month:02d}"
            / f"{pfx}_INCA_{rt:%Y%m%d%H%M}.nc"
        )
        try:
            d = xr.open_dataset(fp, drop_variables=["grid_mapping"]).rename(
                {"chx": "x", "chy": "y", "time": "valid_time"}
            )
        except FileNotFoundError:
            return fp, None
        LOG.info("Reading %s", fp)
        da = d[
            pfx
        ].load()  # eager load: d goes out of scope on return, closing the file handle
        u = da.attrs.get("units", "")
        if u == "degrees C":
            da = (da - ZERO_KELVIN).assign_attrs({**da.attrs, "units": "K"})
        elif u == "mm/h":
            da = da.assign_attrs({**da.attrs, "units": "kg m-2"})
        return fp, da

    def _load_shifted(param: str, prefix: str) -> xr.DataArray:
        """Load T_2M / TD_2M working around the INCA full-hour bug.

        For reftimes at full hours (HH:00), steps 1-N in the current run file are
        affected by a known INCA bug.  Step 0 is taken from the current reftime;
        steps 1+ are taken from the run 10 min earlier (HH-1:50), which is unaffected.
        """
        prev_rf = reftime - timedelta(minutes=10)
        LOG.info(
            "Applying INCA shifted-run workaround for %s: step 0 from %s, steps 1+ from %s",
            param,
            reftime,
            prev_rf,
        )
        parts: list[xr.DataArray] = []

        # Step 0 from current reftime file
        zero_idx = [i for i, s in enumerate(steps) if s == 0]
        if zero_idx:
            fp, da_raw = _open_convert(reftime, prefix)
            if da_raw is None:
                if not fill_missing_files:
                    raise FileNotFoundError(
                        f"INCA file not found for parameter {param!r}: {fp}"
                    )
                LOG.warning("INCA file not found, filling %s with NaN: %s", param, fp)
                parts.append(_nan_array(PARAM_UNITS[param]).isel(valid_time=zero_idx))
            else:
                parts.append(
                    da_raw.isel(valid_time=zero_idx).assign_coords(
                        valid_time=valid_times[zero_idx]
                    )
                )

        # Steps 1+ from previous reftime file (positional index = step value)
        nz_idx = [i for i, s in enumerate(steps) if s != 0]
        if nz_idx:
            nz_steps = [steps[i] for i in nz_idx]
            fp, da_raw = _open_convert(prev_rf, prefix)
            if da_raw is None:
                if not fill_missing_files:
                    raise FileNotFoundError(
                        f"INCA file not found for parameter {param!r}: {fp}"
                    )
                LOG.warning("INCA file not found, filling %s with NaN: %s", param, fp)
                parts.append(_nan_array(PARAM_UNITS[param]).isel(valid_time=nz_idx))
            else:
                parts.append(
                    da_raw.isel(valid_time=nz_steps).assign_coords(
                        valid_time=valid_times[nz_idx]
                    )
                )

        da = xr.concat(parts, dim="valid_time") if len(parts) > 1 else parts[0]
        return da.rename(param)

    # Maps output variable name -> INCA file prefix, per freq.
    # File prefix == variable name inside the NetCDF file.
    PARAM_TO_PREFIX: dict[str, dict[str, str]] = {
        "1h": {
            "T_2M": "TT",
            "TD_2M": "TD",
            "TOT_PREC": "RR",
            "SP_10M": "FF",
            "FF_10M": "FF",
            "DD_10M": "DD",
            "CLCT": "CT",
            "VMAX_10M": "WG",
        },
        "10min": {
            "T_2M": "TT",
            "TD_2M": "TD",
            "TOT_PREC": "RR",
            "SP_10M": "FF_10min",
            "FF_10M": "FF_10min",
            "DD_10M": "DD_10min",
            "CLCT": "CT",
            "VMAX_10M": "WG_10min",
        },
        "5min": {
            "TOT_PREC": "RP",
        },
    }
    DERIVED_DEPS = {"U_10M": ["DD_10M", "FF_10M"], "V_10M": ["DD_10M", "FF_10M"]}
    PARAM_UNITS = {
        "T_2M": "K",
        "TD_2M": "K",
        "TOT_PREC": "kg m-2",
        "SP_10M": "m/s",
        "FF_10M": "m/s",
        "DD_10M": "degrees",
        "CLCT": "%",
        "VMAX_10M": "m/s",
        "U_10M": "m/s",
        "V_10M": "m/s",
    }
    FREQ_TO_TD = {
        "1h": np.timedelta64(1, "h"),
        "10min": np.timedelta64(10, "m"),
        "5min": np.timedelta64(5, "m"),
    }

    if freq not in FREQ_TO_TD:
        raise ValueError(f"freq must be '1h', '10min', or '5min', got {freq!r}")
    MAX_STEPS = {"1h": 6, "10min": 36, "5min": 72}
    if max(steps) > MAX_STEPS[freq]:
        raise ValueError(
            f"max step for freq={freq!r} is {MAX_STEPS[freq]}, got {max(steps)}"
        )
    step_td = FREQ_TO_TD[freq]
    valid_times = (np.datetime64(reftime) + np.array(steps) * step_td).astype(
        "datetime64[ns]"
    )

    def _load_cumul(
        param: str,
        prefix: str,
        reftime: datetime,
        steps: list[int],
        step_td: np.timedelta64,
        valid_times: np.ndarray,
        fill_missing_files: bool,
        open_convert: Callable,
        nan_array: Callable,
        param_unit: str,
    ) -> xr.DataArray:
        """Load an INCA precipitation rate and return cumulative-from-start amounts.

        The files hold rates (mm/h) at native resolution (10 min for RR, 5 min for
        RP). Each rate is turned into the amount (kg m-2) of its slot by multiplying
        it by the slot length in hours, and the amounts are summed. All native slots
        are used, so with freq='1h' an hourly amount covers the whole hour and not
        only its last slot.
        """
        native_td = (
            np.timedelta64(5, "m") if prefix == "RP" else np.timedelta64(10, "m")
        )
        native_td_ns = native_td.astype("timedelta64[ns]")
        max_step_ns = int(max(steps) * step_td.astype("timedelta64[ns]"))
        n_native = max_step_ns // int(native_td_ns)
        ref_ns = np.datetime64(reftime, "ns")
        native_vtimes = ref_ns + np.arange(1, n_native + 1) * native_td_ns

        fp, da = open_convert(reftime, prefix)
        if da is None:
            if not fill_missing_files:
                raise FileNotFoundError(
                    f"INCA file not found for parameter {param!r}: {fp}"
                )
            LOG.warning("INCA file not found, filling %s with NaN: %s", param, fp)
            return nan_array(param_unit).rename(param)

        # rate (mm/h) x slot length (h) = amount of the slot (kg m-2)
        slot_hours = native_td / np.timedelta64(1, "h")
        da_native = da.reindex(valid_time=native_vtimes) * slot_hours
        cumul = da_native.cumsum(dim="valid_time", skipna=True)
        # expand_dims ensures valid_time is the leading dimension in step0 before
        # concat; without it xarray appends the new dim at the end, producing
        # (y, x, valid_time) instead of (valid_time, y, x).
        step0 = xr.zeros_like(cumul.isel(valid_time=0)).expand_dims(valid_time=[ref_ns])
        cumul = xr.concat([step0, cumul], dim="valid_time")
        return cumul.sel(valid_time=valid_times).rename(param)

    prefix_map = PARAM_TO_PREFIX[freq]

    datasets: dict[str, xr.DataArray] = {}

    # Determine which native INCA variables to load
    to_load: set[str] = set()
    for param in params:
        if param in prefix_map:
            to_load.add(param)
        elif param in DERIVED_DEPS:
            deps = DERIVED_DEPS[param]
            missing = [d for d in deps if d not in prefix_map]
            if missing:
                raise ValueError(
                    f"Parameter {param!r} requires {missing} which are not "
                    f"available at freq={freq!r}"
                )
            to_load.update(deps)
        else:
            LOG.warning("INCA does not support parameter %r, filling with NaN", param)
            datasets[param] = _nan_array("unknown").rename(param)
            continue

    # T_2M and TD_2M are affected by a known INCA bug at full-hour reftimes (steps 1-6).
    # Use the run from 10 min earlier for those steps; see _load_shifted().
    _SHIFTED_PARAMS = {"T_2M", "TD_2M"}

    for param in to_load:
        prefix = prefix_map[param]

        if param in _ACCUMULATABLE_PARAMS:
            datasets[param] = _load_cumul(
                param,
                prefix,
                reftime=reftime,
                steps=steps,
                step_td=step_td,
                valid_times=valid_times,
                fill_missing_files=fill_missing_files,
                open_convert=_open_convert,
                nan_array=_nan_array,
                param_unit=PARAM_UNITS[param],
            )
            continue

        if param in _SHIFTED_PARAMS and freq == "1h":
            datasets[param] = _load_shifted(param, prefix)
            continue

        filepath = (
            root
            / f"{reftime.year:04d}"
            / f"{reftime.month:02d}"
            / f"{prefix}_INCA_{reftime:%Y%m%d%H%M}.nc"
        )
        try:
            ds_var = xr.open_dataset(filepath, drop_variables=["grid_mapping"])
            ds_var = ds_var.rename({"chx": "x", "chy": "y", "time": "valid_time"})
        except FileNotFoundError:
            if not fill_missing_files:
                raise FileNotFoundError(
                    f"INCA file not found for parameter {param!r}: {filepath}"
                )
            LOG.warning("INCA file not found, filling %s with NaN: %s", param, filepath)
            datasets[param] = _nan_array(PARAM_UNITS[param]).rename(param)
            continue
        LOG.info("Reading %s", filepath)
        # Convert units if necessary
        da = ds_var[prefix]
        units = da.attrs.get("units", "")
        if units == "degrees C":
            da = (da - ZERO_KELVIN).assign_attrs({**da.attrs, "units": "K"})
        elif units == "mm/h":
            da = da.assign_attrs({**da.attrs, "units": "kg m-2"})
        # Reindex to the target time grid and force eager loading before ds_var
        # goes out of scope (closing the file handle) at the next loop iteration.
        datasets[param] = da.rename(param).reindex(valid_time=valid_times).load()

    merged = xr.merge(list(datasets.values()), join="override", compat="override")

    # Add lat/lon derived from the x/y coordinates in the loaded NetCDF files
    merged = merged.assign_coords(**_chxy_to_latlon(merged.x.values, merged.y.values))

    # Derive wind components (meteorological convention: direction wind blows FROM)
    if "U_10M" in params or "V_10M" in params:
        dd_rad = np.deg2rad(merged["DD_10M"])
        ff = merged["FF_10M"]
        if "U_10M" in params:
            merged["U_10M"] = (-ff * np.sin(dd_rad)).assign_attrs(units="m/s")
        if "V_10M" in params:
            merged["V_10M"] = (-ff * np.cos(dd_rad)).assign_attrs(units="m/s")

    # Restructure to match the earthkit GRIB engine profile: `step` is the
    # lead-time dimension, `valid_time` and `forecast_reference_time` are coords.
    ref_time_np = np.datetime64(reftime, "ns")
    lead_times = (np.array(steps) * step_td).astype("timedelta64[ns]")
    merged = merged.assign_coords(step=("valid_time", lead_times))
    merged = merged.swap_dims({"valid_time": "step"})
    merged = merged.assign_coords(forecast_reference_time=ref_time_np)

    topo_nc = inca.topography_file(root)
    if not topo_nc.exists():
        raise FileNotFoundError(f"INCA topography file not found: {topo_nc}")
    dem = inca.load_dem(topo_nc, merged.x.values, merged.y.values)
    merged = merged.assign_coords(elevation=(("y", "x"), dem))
    LOG.info("Assigned elevation from %s", topo_nc.name)

    return merged[list(params)]


def _is_dd_param(param: str) -> bool:
    """True for wind-direction params (DD_10M, DD_850, …): circular, not plain-averaged."""
    pl = parse_pressure_level_param(param)
    return param == "DD_10M" or (pl is not None and pl[0] == "DD")


def _derive_member_params(ds: xr.Dataset, derive_params: list[str]) -> xr.Dataset:
    """Derive non-DD diagnostics for one ensemble member before averaging.

    DD params are excluded: averaging angles directly gives wrong circular means.
    They are derived from the mean wind components in _compute_ensemble_mean instead.
    """
    for p in derive_params:
        if _is_dd_param(p):
            continue
        comps = derived_components(p)
        if comps is None:
            continue
        if p not in ds.data_vars and all(c in ds.data_vars for c in comps):
            ds = ds.assign({p: compute_derived(ds, p)})
    return ds


def _compute_ensemble_mean(
    members: Iterable[xr.Dataset],
    derive_params: list[str],
    label: str = "",
) -> xr.Dataset:
    """Average member datasets one at a time to bound peak memory.

    Uses NaN-zero fill with a per-point finite-value count so that points or
    lead times present in only some members are averaged over those members
    rather than dropped (outer-join semantics).  Warns when any variable is
    contributed by fewer than all loaded members.  DD parameters are derived
    from the *mean* wind components after averaging so that the circular mean
    is computed correctly (e.g. 350° + 10° → ~0°, not 180°).
    """
    n_loaded = 0
    running_sum: dict[str, xr.DataArray] = {}
    running_count: dict[str, xr.DataArray] = {}
    n_contributors: dict[str, int] = {}

    for ds in members:
        n_loaded += 1
        for v in ds.data_vars:
            da = ds[v]
            finite = da.notnull()
            # float32 is sufficient for verification metrics and halves sum memory
            # vs the float64 that earthkit-data returns from GRIB.
            da_f32 = da.fillna(0.0).astype(np.float32)
            # uint8 count: 1 byte vs 4 for float32; safe for < 256 members.
            count = finite.astype(np.uint8)
            if v not in running_sum:
                running_sum[v] = da_f32
                running_count[v] = count
                n_contributors[v] = 1
            else:
                # Align with outer join so lead times or grid points present
                # in only some members are not silently dropped.
                s, d = xr.align(running_sum[v], da_f32, join="outer", fill_value=0)
                c, f = xr.align(running_count[v], count, join="outer", fill_value=0)
                # Explicit casts keep dtypes stable across numpy promotion rules.
                running_sum[v] = (s + d).astype(np.float32)
                running_count[v] = (c + f).astype(np.uint8)
                n_contributors[v] += 1

    if n_loaded == 0:
        ctx = f" ({label})" if label else ""
        raise ValueError(f"No ensemble members could be loaded{ctx}")
    LOG.info("Ensemble mean computed over %d members.", n_loaded)

    for v, n in n_contributors.items():
        if n < n_loaded:
            LOG.warning(
                "Partial ensemble mean for %s: contributed by %d of %d loaded members.",
                v,
                n,
                n_loaded,
            )

    result = xr.Dataset(
        {
            v: running_sum[v] / running_count[v].where(running_count[v] > 0)
            for v in running_sum
        }
    )

    # DD is derived from mean wind components (mean-vector direction) rather
    # than averaged per-member, so the circular mean is correct.
    for _p in derive_params:
        if not _is_dd_param(_p):
            continue
        _comps = derived_components(_p)
        if _comps is not None and all(c in result.data_vars for c in _comps):
            result = result.assign({_p: compute_derived(result, _p)})

    return result


def _load_icon_baseline_from_grib(
    root: Path,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    member: str = "000",
    requested_params: list[str] | None = None,
) -> xr.Dataset:
    """Load an ICON-CH1-EPS or ICON-CH2-EPS baseline from the operational GRIB archive.

    `member` selects which data to load:
    - ``"mean"``: compute the average over all available ensemble members
    - ``"median"``: load the pre-computed median member file from the archive
    - ``"control"`` or ``"000"``: load the control member
    - any 3-digit string (e.g. ``"001"``…): load that specific member

    ``requested_params`` is the caller's original param list (before
    ``get_grib_load_params`` expansion). It is used only for the ensemble-mean
    path to know which diagnostics to derive per member.
    """
    if member == "control":
        member = "000"
    pressure_levels = any(parse_pressure_level_param(p) for p in params)
    if member == "mean":
        member_ids = _discover_icon_member_ids(root, reftime, steps)
        LOG.info(
            "Computing ensemble mean over %d members: %s", len(member_ids), member_ids
        )
        # Params the caller actually wants: needed to know which diagnostics
        # to derive per member before averaging.
        derive_params = requested_params if requested_params is not None else params

        def _member_iter():
            for mid in member_ids:
                try:
                    ds = _load_forecast_data_from_grib(
                        files=_collect_icon_archive_files(
                            root,
                            reftime,
                            steps,
                            member_id=mid,
                            pressure_levels=pressure_levels,
                        ),
                        params=params,
                    )
                    if "number" in ds.dims:
                        ds = ds.isel(number=0, drop=True)
                    yield _derive_member_params(ds, derive_params)
                except Exception as exc:
                    LOG.warning("Skipping member %s: %s", mid, exc)

        result = _compute_ensemble_mean(
            _member_iter(), derive_params, label=f"{reftime} from {root}"
        )
    else:
        result = _load_forecast_data_from_grib(
            files=_collect_icon_archive_files(
                root,
                reftime,
                steps,
                member_id=member,
                pressure_levels=pressure_levels,
            ),
            params=params,
        )

    # Attach model orography as elevation coordinate
    model = next((m for m in _ICON_STAC_COLLECTION if m in root.parts), None)
    if model is not None and "values" in result.dims:
        try:
            const_grib = _fetch_icon_const_grib(model)
        except Exception as e:
            LOG.warning("Could not fetch %s constants for elevation: %s", model, e)
            const_grib = None
        if const_grib is not None:
            topo = _load_icon_topography(const_grib)
            result = result.assign_coords(elevation=("values", topo))
    return result


def _disaggregated_and_derived_params(
    ds: xr.Dataset, steps: list[int], params: list[str]
) -> xr.Dataset:
    """Apply disaggregation and derived-param computation to a raw-loaded dataset.

    Expects ds to contain cumulative-from-start fields for any accumulatable base
    params (e.g. TOT_PREC) and all component fields for spatial derived params.
    Returns a dataset with only the originally requested params at the originally
    requested steps.
    """
    load_steps = get_steps(steps, params)

    # Derived params, unless the loader already provided them natively. Done
    # first, as an aggregated param can have a derived base (TOT_SNOW6 → TOT_SNOW).
    bases = dict.fromkeys(parse_aggregated_param(p)[0] for p in params)
    for p in bases:
        comps = derived_components(p)
        if comps is None or p in ds.data_vars:
            continue
        missing = [c for c in comps if c not in ds.data_vars]
        if missing:
            LOG.warning("Cannot derive %s: %s not available; skipped.", p, missing)
            continue
        ds = ds.assign({p: compute_derived(ds, p)})

    # IC synthesis + disaggregation for suffixed aggregated params (TOT_PREC6 etc.)
    aggregated = {
        p: parse_aggregated_param(p)
        for p in params
        if parse_aggregated_param(p)[1] is not None
    }
    # Hold IC-prepended DataArrays separately: assigning a DataArray with extra
    # step values back into the Dataset would silently reindex it to the
    # Dataset's existing step coordinate (dropping the prepended step=0).
    cumuls: dict[str, xr.DataArray] = {}
    for agg_param, (base, n) in aggregated.items():
        if base in ds.data_vars:
            if base not in cumuls:
                cumuls[base] = _ensure_accum_ic(ds[base], load_steps)
            ds[agg_param] = _disaggregate_accum(cumuls[base], steps, n)

    # Select only the originally requested steps (drop preceding helper steps).
    # Use reindex rather than sel so that steps absent from the loaded dataset
    # (e.g. step 0 when the forecaster writes no step-0 file) are NaN-filled
    # instead of raising a KeyError.
    if load_steps != list(steps) and "step" in ds.dims:
        ds = ds.reindex(step=[np.timedelta64(s, "h") for s in steps])

    # Drop base params not explicitly requested by the caller
    for base, _ in aggregated.values():
        if base not in params and base in ds.data_vars:
            ds = ds.drop_vars(base)
    for p in bases:
        if derived_components(p) is not None:
            for comp in derived_components(p):
                if comp not in params:
                    ds = ds.drop_vars(comp, errors="ignore")

    return ds


def load_forecast_data(
    root, reftime: datetime, steps: list[int], params: list[str], member: str = "000"
) -> xr.Dataset:
    """Load forecast data from GRIB files or an ICON archive.

    Handles derived and aggregated params transparently:
    - ``SP_10M``, ``DD_10M``, ``RELHUM_2M``, ``TW_2M`` and ``TOT_SNOW`` are read
      from the GRIB files when present (e.g. written by the derive-diagnostic
      post-processor), otherwise derived from their components (DERIVED_PARAMS)
    - ``TOT_PREC6`` is disaggregated from the cumulative ``TOT_PREC`` field
    - Plain ``TOT_PREC`` is returned as cumulative-from-start without disaggregation

    Routing (in order):
    1. ``*.grib`` files present in *root* → :func:`_load_forecast_data_from_grib`
       (ML inference output)
    2. ``INCA`` in path parts → :func:`_load_INCA_baseline_from_netcdf`
    3. Otherwise → ICON operational archive (via :func:`_load_icon_baseline_from_grib`)
    """
    root = Path(root)
    load_params = get_grib_load_params(params)
    load_steps = get_steps(steps, params)
    if any(root.glob("*.grib")):
        LOG.info("Loading forecasts from GRIB files...")
        ds = _load_forecast_data_from_grib(
            files=_collect_ml_grib_files(root, load_steps),
            params=load_params,
        )
        # Try to derive elevation from surface geopotential (FIS/z at step 0)
        # before falling back to ICON grid constants lookup.
        fis_files = _collect_ml_grib_files(root, [0])
        if fis_files:
            fis_ds = _load_forecast_data_from_grib(fis_files, ["FIS"])
            if "FIS" in fis_ds:
                elevation = ekdv.geopotential_height_from_geopotential(
                    fis_ds["FIS"].isel(step=0, drop=True).squeeze(drop=True)
                )
                ds = ds.assign_coords(elevation=elevation)
        if "elevation" not in ds.coords:
            ds = _try_assign_elevation(ds)
    elif is_inca_archive(root):
        LOG.info("Loading INCA baseline from NetCDF files...")
        # INCA provides wind speed natively (FF), so don't expand SP_10M → U_10M/V_10M.
        # Only expand aggregated params (e.g. TOT_PREC6 → TOT_PREC).
        inca_load_params = list(
            dict.fromkeys(parse_aggregated_param(p)[0] for p in params)
        )
        ds = _load_INCA_baseline_from_netcdf(
            root, reftime, load_steps, inca_load_params
        )
    else:
        LOG.info("Loading baseline forecasts from ICON GRIB archive...")
        ds = _load_icon_baseline_from_grib(
            root,
            reftime,
            load_steps,
            load_params,
            member=member,
            requested_params=params,
        )
    return _disaggregated_and_derived_params(ds, steps, params)
