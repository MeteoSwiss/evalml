import json
import logging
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
from data_input.accumulation import (
    accumulate_from_hourly,  # noqa: F401  (re-exported, e.g. for the tests)
    accumulate_from_period,
)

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

# ICON writes -999.9 where CIN is undefined; physical values are >= 0.
# Values at or below the threshold are treated as missing when loading forecasts.
_ICON_MISSING_VALUE_THRESHOLDS: dict[str, float] = {"CIN_MU": -999.0, "CIN_ML": -999.0}


def parse_aggregated_param(param: str) -> tuple[str, int | float | None]:
    """Decompose a param name into (base_param, agg_hours).

    Always returns a tuple; agg_hours is None for non-aggregated params.

    'TOT_PREC6'     → ('TOT_PREC', 6)
    'TOT_PREC10MIN' → ('TOT_PREC', 1/6)   # sub-hourly window, in hours
    'T_2M'          → ('T_2M', None)
    'SP_10M'        → ('SP_10M', None)

    A param is aggregated when its name ends with a plain integer (hours) or an
    integer followed by ``MIN`` (minutes) AND its prefix belongs to
    _ACCUMULATABLE_PARAMS. Extending _ACCUMULATABLE_PARAMS adds support for new
    base params; new aggregation periods need no code change (only a
    DWH_PARAM_MAP entry in load_obs_data_from_jretrieve). Use
    :func:`aggregation_minutes` for the window as a whole number of minutes.
    """
    m = re.fullmatch(r"([A-Z_]+?)(\d+)(MIN)?", param)
    if m and m.group(1) in _ACCUMULATABLE_PARAMS:
        n = int(m.group(2))
        return m.group(1), (n / 60 if m.group(3) else n)
    return param, None


def aggregation_minutes(param: str) -> int | None:
    """Accumulation window of an aggregated param in minutes, None otherwise.

    'TOT_PREC6' → 360, 'TOT_PREC10MIN' → 10, 'T_2M' → None
    """
    _, n = parse_aggregated_param(param)
    return None if n is None else round(n * 60)


# Units of lead times ("start/stop/step" specs and step lists): hours, or minutes
# for sub-hourly output (e.g. '10m/360m/10m'). Steps are integers in that unit.
STEP_UNITS: dict[str, int] = {"h": 60, "m": 1}  # unit → minutes


def step_td(step: int, step_unit: str = "h") -> np.timedelta64:
    """A lead time as a numpy timedelta (ns), from an integer in `step_unit`."""
    return np.timedelta64(step * STEP_UNITS[step_unit], "m").astype("timedelta64[ns]")


def _window_in_units(param: str, step_unit: str) -> int | None:
    """Accumulation window of `param` as a whole number of `step_unit`.

    None for params that are not aggregated, and for windows shorter than or not a
    multiple of the unit (e.g. TOT_PREC10MIN with hourly lead times), which a
    participant with such lead times cannot provide (NaN).
    """
    minutes = aggregation_minutes(param)
    if minutes is None:
        return None
    n, rest = divmod(minutes, STEP_UNITS[step_unit])
    return None if rest or n == 0 else n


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
            for c in ((p,) if p in native else DERIVED_PARAMS.get(p, (p,)))
        }
    )


def get_grib_load_params(params: list[str]) -> list[str]:
    """Params to select from GRIB files: derived params both as such and as components.

    A GRIB field that isn't in the files is simply not loaded, so a derived param
    written natively (e.g. by a post-processor) is used as is, and is otherwise
    derived from its components (see _disaggregated_and_derived_params).
    """
    bases = {parse_aggregated_param(p)[0] for p in params}
    derived = [p for p in bases if p in DERIVED_PARAMS]
    return list(dict.fromkeys(get_base_params(params) + derived))


def get_steps(steps: list[int], params: list[str], step_unit: str = "h") -> list[int]:
    """Compute all time steps needed to satisfy all aggregation windows.

    For each aggregated param (e.g. TOT_PREC6, agg_hours=6) and each requested
    step s, adds s-agg_hours if s-agg_hours >= 0 (needed as the lower bound of
    the accumulation diff window). Non-aggregated and spatial derived params
    require no extra steps.

    'TOT_PREC6', steps=[6,12,18]  → [0, 6, 12, 18]
    'TOT_PREC6', steps=[3,6,12]   → [0, 3, 6, 12]  # step 3: 3-6<0, not added
    'T_2M',      steps=[6,12]     → [6, 12]
    'TOT_PREC1', steps=[60,70], step_unit='m' → [0, 10, 60, 70]

    Steps and windows are counted in `step_unit` ('h' or 'm').
    """
    extra = set()
    for p in params:
        n = _window_in_units(p, step_unit)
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
    tmp = cached.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(href, tmp)
        tmp.rename(cached)
    except Exception:
        tmp.unlink(missing_ok=True)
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


def parse_step_spec(steps: str) -> tuple[list[int], str]:
    """Parse a 'start/stop/step' lead-time spec into (steps, unit).

    Plain integers are hours ('0/120/6'); a common suffix gives the unit:
    'h' for hours or 'm' for minutes ('10m/360m/10m': every 10 min up to 6 h).
    The steps are integers in that unit.
    """
    parts = steps.split("/") if "/" in steps else []
    if len(parts) != 3:
        raise ValueError(f"Expected steps in format 'start/stop/step', got '{steps}'")
    units = set()
    values = []
    for part in parts:
        m = re.fullmatch(r"\s*(\d+)\s*([a-z]*)\s*", part)
        if m is None or m.group(2) not in ("", *STEP_UNITS):
            raise ValueError(
                f"Expected steps 'start/stop/step' in hours (e.g. '0/120/6') or with a "
                f"unit, 'h' or 'm' (e.g. '10m/360m/10m'), got '{steps}'"
            )
        values.append(int(m.group(1)))
        units.add(m.group(2) or "h")
    if len(units) != 1:
        raise ValueError(f"All parts of steps '{steps}' must have the same unit")
    start, end, step = values
    if step <= 0:
        raise ValueError(f"The step of '{steps}' must be positive")
    return list(range(start, end + 1, step)), units.pop()


def parse_steps(steps: str) -> list[int]:
    """Parse a 'start/stop/step' spec in hours into a list of steps (hours).

    Sub-hourly specs ('10m/360m/10m') are refused: use :func:`parse_step_spec`,
    which also returns the unit, where minute lead times are supported.
    """
    values, unit = parse_step_spec(steps)
    if unit != "h":
        raise ValueError(
            f"Lead times in minutes ('{steps}') are only supported by the station "
            "verification, not here."
        )
    return values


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


# Units of accumulations already in mm (kg m-2 of water); others are taken as m.
_MM_UNITS = {"kg m-2", "kg m**-2", "kg/m2", "kg m^-2", "mm"}

# Period-accumulated variables of anemoi analysis datasets: {param}_{n}{H|M}.
_ACCUM_NAME_RE = re.compile(r"(?P<base>[A-Z_]+?)_(?P<n>\d+)(?P<unit>H|M)")


def _analysis_accum_name(param: str, variables: list[str]) -> str:
    """Name of the period-accumulated variable of `param` in an analysis dataset.

    Hourly datasets (KENDA, hourly REA-L-CH1) store e.g. TOT_PREC_1H, the 10-min
    REA-L-CH1 dataset TOT_PREC_10M. Prefers the shortest period when several are
    present; falls back to '{param}_1H' (then reported as unavailable) if none is.
    """
    matches = []
    for v in variables:
        m = _ACCUM_NAME_RE.fullmatch(v)
        if m and m["base"] == param:
            matches.append((int(m["n"]) * (60 if m["unit"] == "H" else 1), v))
    return min(matches)[1] if matches else f"{param}_1H"


def _accum_period_minutes(meta: dict, name: str) -> int:
    """Accumulation period, in minutes, of an analysis variable.

    Read from the anemoi variable metadata ('period': ['0h', '10m']) when present,
    otherwise from the name suffix (TOT_PREC_10M → 10); hourly by default (tp).
    """
    period = meta.get("period")
    if isinstance(period, list) and len(period) == 2:
        try:
            delta = pd.Timedelta(period[1]) - pd.Timedelta(period[0])
            minutes = int(delta.total_seconds() // 60)
            if minutes > 0:
                return minutes
        except ValueError:
            pass
    m = _ACCUM_NAME_RE.fullmatch(name)
    if m:
        return int(m["n"]) * (60 if m["unit"] == "H" else 1)
    return 60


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

    ds = xr.open_zarr(root, consolidated=False)
    ds = ds.set_index(time="dates")
    ds = ds.assign_coords({"variable": ds.attrs["variables"]})

    if is_ifs:
        zarr_names = {p: _ICON_TO_IFS.get(p, p) for p in params_with_altitude}
    else:
        zarr_names = {
            p: (
                _analysis_accum_name(p, ds.attrs["variables"])
                if p in _ACCUMULATABLE_PARAMS
                else p
            )
            for p in params_with_altitude
        }
    var_meta = ds.attrs.get("variables_metadata", {})
    # Accumulation period (minutes) of each accumulatable param: hourly unless the
    # dataset says otherwise (e.g. TOT_PREC_10M in the 10-min REA-L-CH1 dataset).
    accum_minutes = {
        p: _accum_period_minutes(var_meta.get(zarr_names[p], {}), zarr_names[p])
        for p in params_with_altitude
        if p in _ACCUMULATABLE_PARAMS
    }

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

    # Unit conversion of accumulations to mm: KENDA and the hourly REA-L-CH1 zarrs
    # store them in m (no units in their metadata); datasets that declare kg m-2
    # (e.g. the 10-min REA-L-CH1 dataset) are already in mm.
    for p, minutes in accum_minutes.items():
        if p not in ds:
            continue
        units = var_meta.get(zarr_names[p], {}).get("units")
        if units not in _MM_UNITS:
            ds[p] = ds[p] * 1000
        ds[p] = ds[p].assign_attrs(accumulation_minutes=minutes)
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
    return _open_analysis_zarr(root, get_base_params(params))


def _load_analysis_data_from_zarr(
    root: Path,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    lazy_ds: xr.Dataset | None = None,
    step_unit: str = "h",
) -> xr.Dataset:
    """Load analysis data from an anemoi-generated Zarr dataset.

    Returns a dataset with 'step' dimension (timedelta from reftime); ``steps``
    are counted in ``step_unit`` ('h' or 'm').
    Accumulatable params (e.g. TOT_PREC) are period-accumulated in analysis
    zarrs: hourly in KENDA and the hourly REA-L-CH1 datasets (TOT_PREC_1H, or tp
    with IFS names), every 10 min in the 10-min REA-L-CH1 dataset (TOT_PREC_10M).
    They are converted to cumulative-from-start via accumulate_from_period so
    that _disaggregated_and_derived_params can disaggregate them uniformly.
    Steps that are not a whole number of periods (e.g. +10 min from an hourly
    dataset) are NaN for them.

    Pass a pre-opened ``lazy_ds`` (from ``open_truth_zarr``) to skip
    re-opening the zarr store on every call.
    """
    ds = lazy_ds if lazy_ds is not None else _open_analysis_zarr(root, params)
    params = [p for p in params if p in ds]  # unavailable params were skipped

    ref_np = np.datetime64(reftime, "ns")
    step_minutes = STEP_UNITS[step_unit]
    accum_params = [p for p in params if p in _ACCUMULATABLE_PARAMS]
    plain = [p for p in params if p not in accum_params]

    vars_out: dict[str, xr.DataArray] = {}

    # Plain params: select at steps and assign step coords
    if plain:
        plain_times = ref_np + np.array([step_td(s, step_unit) for s in steps])
        ds_plain = _select_valid_times(ds[plain], plain_times)
        steps_td = (ds_plain["time"].values - ref_np).astype("timedelta64[ns]")
        ds_plain = ds_plain.assign_coords(step=("time", steps_td)).swap_dims(
            {"time": "step"}
        )
        vars_out.update({p: ds_plain[p] for p in plain if p in ds_plain})

    # Accum params (renamed to TOT_PREC): load every period up to the last step,
    # then accumulate from the start of the forecast.
    for p in accum_params:
        period = int(ds[p].attrs.get("accumulation_minutes", 60))
        end = max(steps) * step_minutes
        if end < period:
            LOG.warning(
                "%s: lead times up to %d min are shorter than its %d-min "
                "accumulation period in %s; skipped.",
                p,
                end,
                period,
                Path(root).name,
            )
            continue
        period_times = ref_np + np.array(
            [step_td(m, "m") for m in range(period, end + 1, period)],
            dtype="timedelta64[ns]",
        )
        da = _select_valid_times(ds[p], period_times)
        steps_td = (da["time"].values - ref_np).astype("timedelta64[ns]")
        da = da.assign_coords(step=("time", steps_td)).swap_dims({"time": "step"})
        # 10-min accumulations derived from GRIB totals have tiny negative values
        # (packing noise): precipitation cannot be negative.
        da = da.clip(min=0)
        vars_out[p] = accumulate_from_period(da, steps, period, step_minutes)

    return xr.Dataset(vars_out)


def _collect_ml_grib_files(
    root: Path, steps: list[int] | None = None, step_unit: str = "h"
) -> list[Path]:
    """Return GRIB files for an ML inference run (flat directory layout).

    When `steps` is provided, the discovered files are filtered to those whose
    name ends with ``_{step:03d}.grib`` or ``_{step}.grib``. With steps in minutes
    (``step_unit='m'``, GRIB output with ``stepUnits: m``), ecCodes renders the step
    with its unit: ``_{step}m.grib`` (e.g. ``_10m.grib``).
    """
    # TODO: this glob pattern is a dirty fix for anemoi-inference writing outputs
    # with wrong formatting. Eventually we will either have to have a fix upstream
    # or write a single output file.
    files = sorted(root.glob("20*.grib"))
    if steps is None:
        return files

    # again, two different patterns might be used for step formatting
    if step_unit == "h":
        suffixes = {f"_{step:03d}.grib" for step in steps}
        suffixes |= {f"_{step}.grib" for step in steps}
    else:
        suffixes = {f"_{step}{step_unit}.grib" for step in steps}
        suffixes |= {f"_{step:03d}{step_unit}.grib" for step in steps}
    return [f for f in files if any(f.name.endswith(s) for s in suffixes)]


def _collect_icon_archive_files(
    root: Path, reftime: datetime, steps: list[int], member_id: str = "000"
) -> list[Path]:
    """Return surface GRIB files for one member of an ICON operational archive.

    `root` is the top-level ICON directory, e.g.
    ``/store_new/mch/msopr/osm/ICON-CH1-EPS``. The FCST<year> subdirectory
    is derived automatically from `reftime`.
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

    return [
        reftime_dir / "grib" / f"{gribname}{lt // 24:02}{lt % 24:02}0000_{member_id}"
        for lt in steps
    ]


def _discover_icon_member_ids(
    root: Path, reftime: datetime, steps: list[int]
) -> list[str]:
    """Return sorted list of numeric member IDs present in the ICON archive for `reftime`."""
    first_file = _collect_icon_archive_files(root, reftime, [steps[0]])[0]
    prefix = first_file.name.rsplit("_", 1)[0]
    return sorted(
        p.name.rsplit("_", 1)[1] for p in first_file.parent.glob(f"{prefix}_???")
    )


def load_from_grib_file(file: str | list[str], sel_kwargs):
    # Coerce Path objects to str: earthkit-data unwraps a single-element list
    # into one File source without converting, and then fails on non-str paths.
    if isinstance(file, (list, tuple)):
        file = [str(f) for f in file]
    else:
        file = str(file)
    fieldlist = ekd.from_source("file", file, lazily=True).to_fieldlist()
    return fieldlist_to_xarray(fieldlist.sel(**sel_kwargs))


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


def _disaggregate_accum(
    cumul: xr.DataArray, steps: list[int], n: int, step_unit: str = "h"
) -> xr.DataArray:
    """Compute n-step period accumulations from a cumulative-from-start field.

    `steps` and the window `n` are counted in `step_unit` ('h' or 'm').

    For each step s in steps where s >= n: result[s] = cumul[s] - cumul[s-n],
    clipped to 0. For steps s < n (window extends before model start), result is NaN.
    If cumul lacks any required step (e.g. 6-hourly source with n=1 requested), the
    corresponding result is NaN — no KeyError is raised.
    Raises ValueError if any valid window gives significantly negative values (data is
    not actually cumulative from start).
    """

    def td(s: int) -> np.timedelta64:
        return step_td(s, step_unit)

    step_coords = [td(s) for s in steps]
    valid_steps = [s for s in steps if s >= n]

    # Reindex cumul to cover every step we need (both s and s-n for valid windows).
    # Missing steps in the source become NaN, so a coarser-resolution cumul (e.g.
    # 6-hourly) naturally produces all-NaN results for a finer aggregation (e.g. n=1).
    needed = sorted({td(s) for s in steps} | {td(s - n) for s in valid_steps})
    cumul_r = cumul.reindex(
        step=needed
    )  # default fill: NaN for float, NaT for datetime

    result = xr.full_like(cumul_r.sel(step=step_coords), fill_value=np.nan)

    for s in valid_steps:
        s_td = td(s)
        result.loc[{"step": s_td}] = cumul_r.sel(step=s_td) - cumul_r.sel(
            step=td(s - n)
        )

    if valid_steps:
        valid_min = float(result.sel(step=[td(s) for s in valid_steps]).min().compute())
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
    # Extend param selection to include IFS aliases so that global-model GRIB files
    # (which use IFS shortNames like "tp", "2t") are also matched.
    params_extended = list(
        {p for p in params} | {_ICON_TO_IFS[p] for p in params if p in _ICON_TO_IFS}
    )
    ds = load_from_grib_file(files, {"parameter.variable": params_extended})

    return _mask_icon_missing_values(rename_ifs_to_icon(ds, _IFS_TO_ICON))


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


def load_obs_data_from_jretrieve(
    root,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    step_unit: str = "h",
) -> xr.Dataset:
    """Load SwissMetNet (SMN) surface observations from the DWH via jretrievedwh.

    ``root`` is a marker string selecting stations, e.g. ``jretrievedwh:SwissMetNet``
    (default group), ``jretrievedwh:locations=ARO,KLO``, or
    ``jretrievedwh:bbox=45.8,47.8,5.9,10.5`` (optionally ``;stage=devt``). Returns
    a Dataset with dims (time, values), values=nat_abbr, latitude/longitude coords,
    variables renamed to ICON names in SI units (T/TD in Kelvin, pressure in Pa).
    Only the requested valid times are kept: ``steps`` are counted in ``step_unit``,
    hours ('h') or minutes ('m', e.g. every 10 min). SwissMetNet stations report every
    10 min; hourly sums (TOT_PREC1, ``rre150h0``) only have values at full hours.
    """
    DWH_PARAM_MAP = {
        "T_2M": "tre200s0",
        "TD_2M": "tde200s0",
        "PS": "prestas0",
        "PMSL": "pp0qffs0",
        "TOT_PREC10MIN": "rre150z0",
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

    unit_minutes = STEP_UNITS[step_unit]
    start = reftime
    end = start + timedelta(minutes=max(steps) * unit_minutes)
    if len(steps) > 1:
        end += timedelta(minutes=(steps[-1] - steps[-2]) * unit_minutes)

    catalog = jr.StationCatalog.from_meta(
        jr.fetch_meta(
            stations=stations, params=short_names, seq_type=seq_type, stage=stage
        )
    )
    increment_minutes = (steps[1] - steps[0]) * unit_minutes if len(steps) > 1 else 60
    df = jr.fetch_data(
        stations=stations,
        params=short_names,
        start=start,
        end=end,
        increment_minutes=increment_minutes,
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
    times = np.datetime64(reftime, "ns") + np.array(
        [step_td(s, step_unit) for s in steps]
    )
    result = _select_valid_times(out, times, strict=True)

    # Per-variable station-coverage log, so ground-truth coverage can be compared
    # against what was actually available to nudge.
    n_total = result.sizes["values"]
    for name in result.data_vars:
        n_valid = int(result[name].notnull().any("time").sum())
        LOG.info("Stations with valid %s: %d / %d stations", name, n_valid, n_total)

    return result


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
    step_unit: str = "h",
) -> xr.Dataset:
    """Load truth data from an analysis (Zarr dataset or INCA archive) or from DWH
    observations via jretrieve.

    ``steps`` are counted in ``step_unit``: hours ('h'), or minutes ('m': DWH
    station observations and anemoi datasets, e.g. the 10-min REA-L-CH1 one).

    Handles derived and aggregated params transparently (same contract as
    load_forecast_data): SP_10M is computed from U_10M/V_10M (RELHUM_2M from
    T_2M/TD_2M, ...), unless INCA provides it; TOT_PREC6 is disaggregated from
    cumulative TOT_PREC; plain TOT_PREC is returned as-is.
    Returns a dataset with 'time' dimension (valid datetimes).

    Pass ``lazy_ds`` (from ``open_truth_zarr``) to reuse a pre-opened zarr
    store across multiple reftimes instead of reopening it on every call.
    """
    kind = truth_type(root)
    if step_unit != "h" and kind == "inca":
        raise ValueError(
            f"Lead times in '{step_unit}' are only supported with station truth "
            f"(jretrievedwh:...) or an anemoi dataset (.zarr), not {kind} ({root})."
        )
    if kind == "anemoi_dataset":
        LOG.info("Loading ground truth from an analysis zarr dataset...")
        load_params = get_base_params(params)
        load_steps = get_steps(steps, params, step_unit)
        ds = _load_analysis_data_from_zarr(
            root, reftime, load_steps, load_params, lazy_ds=lazy_ds, step_unit=step_unit
        )
        truth = _analysis_to_truth(ds, reftime, steps, params, step_unit)
    elif kind == "jretrieve":
        LOG.info("Loading ground truth from JRetrieve...")
        truth = load_obs_data_from_jretrieve(
            root=root,
            reftime=reftime,
            steps=steps,
            params=params,
            step_unit=step_unit,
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
    ds: xr.Dataset,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    step_unit: str = "h",
) -> xr.Dataset:
    """Turn a gridded analysis with a 'step' dimension into truth data.

    Applies disaggregation and derived params, then replaces 'step' by the
    valid 'time' dimension. ``steps`` are counted in ``step_unit``.
    """
    ds = _disaggregated_and_derived_params(ds, steps, params, step_unit)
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


def _load_icon_baseline_from_grib(
    root: Path,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    member: str = "000",
) -> xr.Dataset:
    """Load an ICON-CH1-EPS or ICON-CH2-EPS baseline from the operational GRIB archive.

    `member` selects which data to load:
    - ``"mean"``: compute the average over all available ensemble members
    - ``"median"``: load the pre-computed median member file from the archive
    - ``"control"`` or ``"000"``: load the control member
    - any 3-digit string (e.g. ``"001"``…): load that specific member
    """
    if member == "control":
        member = "000"
    if member == "mean":
        member_ids = _discover_icon_member_ids(root, reftime, steps)
        LOG.info(
            "Computing ensemble mean over %d members: %s", len(member_ids), member_ids
        )
        acc = None
        n_loaded = 0
        for mid in member_ids:
            try:
                ds = _load_forecast_data_from_grib(
                    files=_collect_icon_archive_files(
                        root, reftime, steps, member_id=mid
                    ),
                    params=params,
                )
                if "number" in ds.dims:
                    ds = ds.isel(number=0, drop=True)
                for _p, _comps in DERIVED_PARAMS.items():
                    if _p not in ds.data_vars and all(
                        c in ds.data_vars for c in _comps
                    ):
                        ds = ds.assign({_p: compute_derived(ds, _p)})
                acc = ds if acc is None else acc + ds
                n_loaded += 1
            except Exception as exc:
                LOG.warning("Skipping member %s: %s", mid, exc)
        if acc is None:
            raise ValueError(
                f"No ensemble members could be loaded for {reftime} from {root}"
            )
        LOG.info("Ensemble mean computed over %d members.", n_loaded)
        result = acc / n_loaded
    else:
        result = _load_forecast_data_from_grib(
            files=_collect_icon_archive_files(root, reftime, steps, member_id=member),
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
    ds: xr.Dataset, steps: list[int], params: list[str], step_unit: str = "h"
) -> xr.Dataset:
    """Apply disaggregation and derived-param computation to a raw-loaded dataset.

    Expects ds to contain cumulative-from-start fields for any accumulatable base
    params (e.g. TOT_PREC) and all component fields for spatial derived params.
    Returns a dataset with only the originally requested params at the originally
    requested steps (counted in `step_unit`, 'h' or 'm'). An aggregated param whose
    window is not a whole number of steps (TOT_PREC10MIN with hourly steps) is NaN.
    """
    load_steps = get_steps(steps, params, step_unit)

    # Derived params, unless the loader already provided them natively. Done
    # first, as an aggregated param can have a derived base (TOT_SNOW6 → TOT_SNOW).
    bases = dict.fromkeys(parse_aggregated_param(p)[0] for p in params)
    for p in bases:
        if p not in DERIVED_PARAMS or p in ds.data_vars:
            continue
        missing = [c for c in DERIVED_PARAMS[p] if c not in ds.data_vars]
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
    for agg_param, (base, _) in aggregated.items():
        if base in ds.data_vars:
            n = _window_in_units(agg_param, step_unit)
            if n is None:
                LOG.warning(
                    "%s: window shorter than the lead-time unit '%s'; set to NaN.",
                    agg_param,
                    step_unit,
                )
                ds[agg_param] = xr.full_like(ds[base], np.nan)
                continue
            if base not in cumuls:
                cumuls[base] = _ensure_accum_ic(ds[base], load_steps)
            ds[agg_param] = _disaggregate_accum(cumuls[base], steps, n, step_unit)

    # Select only the originally requested steps (drop preceding helper steps).
    # Use reindex rather than sel so that steps absent from the loaded dataset
    # (e.g. step 0 when the forecaster writes no step-0 file) are NaN-filled
    # instead of raising a KeyError.
    if load_steps != list(steps) and "step" in ds.dims:
        ds = ds.reindex(step=[step_td(s, step_unit) for s in steps])

    # Drop base params not explicitly requested by the caller
    for base, _ in aggregated.values():
        if base not in params and base in ds.data_vars:
            ds = ds.drop_vars(base)
    for p in bases:
        if p in DERIVED_PARAMS:
            for comp in DERIVED_PARAMS[p]:
                if comp not in params:
                    ds = ds.drop_vars(comp, errors="ignore")

    return ds


def load_forecast_data(
    root,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    member: str = "000",
    step_unit: str = "h",
    lag: str | None = None,
) -> xr.Dataset:
    """Load forecast data from GRIB files or an ICON archive.

    ``lag`` (e.g. '3h', '30m'; None or '0h' for none) uses the forecast started that
    long before ``reftime``, relabelled as a forecast from ``reftime``: lead time s is
    step s + lag of the earlier run, valid at the same time. Accumulation windows
    (TOT_PREC1, TOT_PREC6, ...) are taken from the earlier run over the same valid
    times; a plain cumulative TOT_PREC is still counted from the earlier run's start.
    See :func:`load_lagged_forecast_data`.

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

    ``steps`` are counted in ``step_unit``: hours ('h') or, for ML GRIB output
    written with minute steps (``stepUnits: m``, files ``…_010.grib``), minutes ('m').
    """
    if parse_lag_minutes(lag):
        return load_lagged_forecast_data(
            root, reftime, steps, params, lag, member=member, step_unit=step_unit
        )
    root = Path(root)
    load_params = get_grib_load_params(params)
    load_steps = get_steps(steps, params, step_unit)
    is_ml_grib = any(root.glob("*.grib"))
    if step_unit != "h" and not is_ml_grib:
        raise ValueError(
            f"Lead times in '{step_unit}' are only supported for ML GRIB output, "
            f"not for {root}: give the baseline's steps in hours."
        )
    if is_ml_grib:
        LOG.info("Loading forecasts from GRIB files...")
        files = _collect_ml_grib_files(root, load_steps, step_unit)
        if not files:
            raise FileNotFoundError(
                f"No GRIB files for steps {load_steps} ({step_unit}) in {root}"
            )
        ds = _load_forecast_data_from_grib(files=files, params=load_params)
        # Try to derive elevation from surface geopotential (FIS/z at step 0)
        # before falling back to ICON grid constants lookup.
        fis_files = _collect_ml_grib_files(root, [0], step_unit)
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
            root, reftime, load_steps, load_params, member=member
        )
    return _disaggregated_and_derived_params(ds, steps, params, step_unit)


def parse_lag_minutes(lag: str | None) -> int:
    """A baseline lag ('3h', '30m', '0h'; a bare integer is hours) in minutes; 0 for None."""
    if lag is None or str(lag).strip() == "":
        return 0
    m = re.fullmatch(r"\s*(\d+)\s*([hm]?)\s*", str(lag))
    if m is None:
        raise ValueError(f"Expected a lag like '3h' or '30m', got {lag!r}")
    return int(m.group(1)) * STEP_UNITS[m.group(2) or "h"]


def load_lagged_forecast_data(
    root,
    reftime: datetime,
    steps: list[int],
    params: list[str],
    lag: str,
    member: str = "000",
    step_unit: str = "h",
) -> xr.Dataset:
    """Load the forecast started ``lag`` before ``reftime`` as a forecast from ``reftime``.

    Reads the run from ``reftime - lag`` at steps ``s + lag`` (aggregation windows and
    derived params computed there, over the same valid times), then shifts ``step``
    back by ``lag`` and ``forecast_reference_time`` forward by ``lag``. ``valid_time``
    is unchanged, so the forecast pairs with the truth at the same times as an
    unlagged one. For baseline archives (ICON, INCA), which are found by reference
    time; ML GRIB output lives in one directory per init and is not supported.
    """
    lag_min = parse_lag_minutes(lag)
    lag_steps, rest = divmod(lag_min, STEP_UNITS[step_unit])
    if rest:
        raise ValueError(
            f"Lag {lag!r} is not a whole number of steps in '{step_unit}'."
        )
    if any(Path(root).glob("*.grib")):
        raise ValueError(
            f"A lag is only supported for baseline archives, not for ML GRIB output "
            f"({root})."
        )
    lag_td = np.timedelta64(lag_min, "m").astype("timedelta64[ns]")
    lagged_reftime = reftime - timedelta(minutes=lag_min)
    LOG.info(
        "Lag %s: using the run from %s at steps %s (%s) as the forecast from %s.",
        lag,
        lagged_reftime,
        [s + lag_steps for s in steps],
        step_unit,
        reftime,
    )
    ds = load_forecast_data(
        root,
        lagged_reftime,
        [s + lag_steps for s in steps],
        params,
        member=member,
        step_unit=step_unit,
    )
    ds = ds.assign_coords(step=ds["step"] - lag_td)
    if "forecast_reference_time" in ds.coords:
        ds = ds.assign_coords(
            forecast_reference_time=ds["forecast_reference_time"] + lag_td
        )
    ds.attrs["lag"] = (
        f"run from {np.datetime64(lagged_reftime, 'm')} used as a forecast from "
        f"{np.datetime64(reftime, 'm')} (lag {lag})"
    )
    return ds
