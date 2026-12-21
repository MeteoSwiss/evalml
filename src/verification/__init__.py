import logging
import os
import re
import time

import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader

import numpy as np
from shapely import contains_xy
from shapely.ops import transform
import pyproj
import xarray as xr
import scores
import operator as op

import abc
from shapely.geometry import Polygon

LOG = logging.getLogger(__name__)

_T_LAPSE_RATE = 0.0065  # K/m — ICAO standard atmosphere
_PS_LAPSE_RATE = 11.5  # Pa/m — near-surface pressure decrease with height
# param -> (lapse rate per metre, unit of the parameter)
_LAPSE_RATE_PARAMS: dict[str, tuple[float, str]] = {
    "T_2M": (_T_LAPSE_RATE, "K"),
    "PS": (_PS_LAPSE_RATE, "Pa"),
}


def is_circular(param: str) -> bool:
    """Whether a param is an angle in degrees (DD_10M, DD_850, DD_500, ...)."""
    return param == "DD_10M" or re.fullmatch(r"DD_\d+", param) is not None


# Class codes (WMO code table 4.201 for PTYPE): only the contingency tables of
# the thresholds are meaningful, the continuous scores are NaN.
CATEGORICAL_PARAMS: frozenset[str] = frozenset({"PTYPE"})


def angular_difference(fcst, obs):
    """Shortest angular difference fcst - obs in degrees, in [-180, 180).

    E.g. a forecast of 350 deg against an obs of 10 deg is -20 deg, not 340 deg.
    Works on numpy arrays and xarray objects.
    """
    return (fcst - obs + 180.0) % 360.0 - 180.0


def apply_lapse_rate_correction_inplace(
    fcst: xr.Dataset,
    obs: xr.Dataset,
    params: list[str],
) -> None:
    """Correct T_2M and PS in *fcst* to the elevation of *obs*.

    Requires both *fcst* and *obs* to carry an ``elevation`` coordinate (metres).
    For forecasts this is the model orography from the ICON external parameter
    file; for observations it comes from station metadata or FIS geopotential.
    Raises ``ValueError`` when either coordinate is absent.

    Formula applied per parameter:
        X_corrected = X_forecast − Γ_X × (elevation_obs − elevation_fcst)

    with Γ_T_2M = 0.0065 K/m and Γ_PS = 11.5 Pa/m. A positive height difference
    (obs higher than forecast grid cell) lowers the corrected value.
    """
    missing = [
        name
        for name, ds in (("forecast", fcst), ("observations", obs))
        if "elevation" not in ds.coords
    ]
    if missing:
        raise ValueError(
            f"Lapse-rate correction requested but elevation coordinate is missing "
            f"from: {', '.join(missing)}."
        )
    dz = obs["elevation"] - fcst["elevation"]

    dz_vals = np.asarray(dz).ravel()
    n_missing = int(np.sum(~np.isfinite(dz_vals)))
    if n_missing > 0:
        LOG.warning(
            "Lapse-rate correction: %d missing elevation value(s) in dz; "
            "statistics and corrections are computed over the remaining %d point(s).",
            n_missing,
            dz_vals.size - n_missing,
        )

    max_abs_dz = float(np.nanmax(np.abs(dz_vals)))
    if max_abs_dz < 1.0:
        LOG.info(
            "Lapse-rate correction: forecast and truth altitudes agree within rounding "
            "(max |Δz| = %.2f m); correction is negligible.",
            max_abs_dz,
        )
    else:
        LOG.info(
            "Lapse-rate correction: Δz range [%.1f, %.1f] m, mean %.1f m.",
            float(np.nanmin(dz_vals)),
            float(np.nanmax(dz_vals)),
            float(np.nanmean(dz_vals)),
        )

    for param, (rate, unit) in _LAPSE_RATE_PARAMS.items():
        if param in params and param in fcst.data_vars:
            correction = rate * dz
            if max_abs_dz >= 1.0:
                c_vals = np.asarray(correction).ravel()
                LOG.info(
                    "Lapse-rate correction for %s (Γ=%g %s/m): "
                    "correction range [%.3f, %.3f] %s, mean %.3f %s.",
                    param,
                    rate,
                    unit,
                    float(np.nanmin(c_vals)),
                    float(np.nanmax(c_vals)),
                    unit,
                    float(np.nanmean(c_vals)),
                    unit,
                )
            fcst[param] = fcst[param] - correction


class AggregationMasks(abc.ABC):
    @abc.abstractmethod
    def get_masks(self, *args, **kwargs) -> xr.DataArray:
        pass


class SpatialAggregationMasks(AggregationMasks):
    @abc.abstractmethod
    def get_masks(self, lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
        pass


class ShapefileSpatialAggregationMasks(SpatialAggregationMasks):
    regions: dict[str, list[Polygon]]
    station_list_regions: dict[str, list[str]]

    def __init__(
        self,
        regions: list[dict],
        src_crs=ccrs.epsg(2056),
        dst_crs=ccrs.PlateCarree(),
    ):
        proj = pyproj.Transformer.from_crs(
            src_crs.proj4_init, dst_crs.proj4_init, always_xy=True
        ).transform

        self.regions = {}
        self.station_list_regions = {}
        for spec in regions:
            name = spec["name"]
            if spec["type"] == "bbox":
                lon_min, lon_max, lat_min, lat_max = spec["bbox"]
                self.regions[name] = [_bbox_polygon(lon_min, lon_max, lat_min, lat_max)]
            elif spec["type"] == "shp":
                reader = Reader(spec["path"])
                self.regions[name] = [
                    transform(proj, record.geometry) for record in reader.records()
                ]
            elif spec["type"] == "station_list":
                self.station_list_regions[name] = spec["stations"]

    def get_masks(self, lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
        masks = []
        for region_name, polygons in self.regions.items():
            mask = self._mask_from_polygons(polygons, lat, lon)
            masks.append(mask.assign_coords(region=region_name))
        for region_name, stations in self.station_list_regions.items():
            mask = self._mask_from_station_list(stations, lon)
            masks.append(mask.assign_coords(region=region_name))
        return xr.concat(masks, dim="region")

    @staticmethod
    def _mask_from_polygons(
        polygons: list[Polygon], lat: xr.DataArray, lon: xr.DataArray
    ) -> xr.DataArray:
        mask = np.zeros(lon.shape, dtype=bool)
        for poly in polygons:
            mask |= contains_xy(poly, lon.values, lat.values)
        return xr.DataArray(mask, coords=lon.coords, dims=lon.dims)

    @staticmethod
    def _mask_from_station_list(stations: list[str], lon: xr.DataArray) -> xr.DataArray:
        if "values" not in lon.dims:
            raise ValueError(
                "Station-list regions require station-based truth (dimension 'values'). "
                "They cannot be used with gridded truth data."
            )
        nat_abbr = lon.coords["values"].values
        mask = np.isin(nat_abbr, stations)
        return xr.DataArray(mask, coords=lon.coords, dims=lon.dims)


def decode_metric(label: str) -> str:
    OP_DICT = {
        "_gt_": " > ",
        "_ge_": " >= ",
        "_lt_": " < ",
        "_le_": " <= ",
        "_eq_": " == ",
        "_ne_": " != ",
    }
    for k, v in OP_DICT.items():
        label = label.replace(k, v)
    label = re.sub(r"(?<=\d)p(?=\d)", ".", label)
    return label


def _binary_confusion_matrix(
    fcst: xr.DataArray,
    obs: xr.DataArray,
    thresholds: list[tuple],
    dim: list[str],
) -> xr.DataArray:
    """
    Compute confusion matrix counts (tp, fp, fn, tn, total) for all thresholds at once.

    Thresholds sharing the same operator are broadcast as a single extra dimension so
    the spatial reduction happens in one dask pass instead of one pass per threshold.
    """
    from collections import defaultdict

    op_groups: dict[str, list[float]] = defaultdict(list)
    for op_txt, val in thresholds:
        op_groups[op_txt].append(val)

    # Points where both fcst and obs carry valid (non-masked) data
    valid = fcst.notnull() & obs.notnull()
    # Fill NaN so comparisons return False rather than NaN for masked points
    fcst_filled = fcst.where(valid, 0)
    obs_filled = obs.where(valid, 0)

    contingency_dim = xr.DataArray(
        ["tp_count", "fp_count", "fn_count", "tn_count", "total_count"],
        dims="contingency",
    )

    tables = []
    for op_txt, values in op_groups.items():
        try:
            op_fn = getattr(op, op_txt)
        except AttributeError:
            raise AttributeError(f"operator {op_txt} is not available")

        threshold_labels = [f"{op_txt}_{str(v).replace('.', 'p')}" for v in values]
        # Broadcast comparison across all threshold values simultaneously
        vals_da = xr.DataArray(
            values, dims="threshold", coords={"threshold": threshold_labels}
        )
        fcst_ev = op_fn(fcst_filled, vals_da)  # (...spatial/time..., threshold) bool
        obs_ev = op_fn(obs_filled, vals_da)

        tp = (fcst_ev & obs_ev & valid).sum(dim)
        fp = (fcst_ev & ~obs_ev & valid).sum(dim)
        fn = (~fcst_ev & obs_ev & valid).sum(dim)
        tn = (~fcst_ev & ~obs_ev & valid).sum(dim)
        total = valid.sum(dim).broadcast_like(tp)

        tables.append(xr.concat([tp, fp, fn, tn, total], dim=contingency_dim))

    return xr.concat(tables, dim="threshold")


def _compute_scores(
    fcst: xr.DataArray,
    obs: xr.DataArray,
    dim: list[str],
    prefix="",
    suffix="",
    source="",
    thresholds: dict[str, list[float]] | None = None,
    circular: bool = False,
    categorical: bool = False,
) -> xr.Dataset:
    """
    Compute basic verification metrics between two xarray DataArrays (fcst and obs).
    Returns a xarray Dataset with the computed metrics.
    Computation of scores for continuous and categorical forecasts are supported.
    Categorical forecasts are specified via a dict mapping operator keys (gt, ge, lt, le, eq, ne)
    to lists of threshold values (e.g. {"gt": [10.0], "lt": [0.0]}).
    With ``circular`` (angles in degrees) the continuous scores use the shortest
    angular error; with ``categorical`` (class codes) they are NaN.
    """
    LOG.info(f"Compute scores for {prefix} {suffix}")
    # Forecast shifted by whole turns to within 180 deg of the obs
    fcst_unwrapped = obs + angular_difference(fcst, obs) if circular else fcst
    result = xr.Dataset(
        {
            f"{prefix}BIAS{suffix}": scores.continuous.additive_bias(
                fcst_unwrapped, obs, reduce_dims=dim
            ),
            f"{prefix}MSE{suffix}": scores.continuous.mse(
                fcst_unwrapped, obs, reduce_dims=dim
            ),
            f"{prefix}MAE{suffix}": scores.continuous.mae(
                fcst_unwrapped, obs, reduce_dims=dim
            ),
            f"{prefix}CORR{suffix}": scores.continuous.correlation.pearsonr(
                fcst_unwrapped,
                obs,
                reduce_dims=dim,
            ),
        }
    )
    if categorical:
        # Class codes: only the contingency tables below are meaningful. full_like
        # keeps the shape only, so the (lazy) continuous scores are never computed.
        result = xr.full_like(result, np.nan)
    if thresholds is not None:
        LOG.info(f"compute thresholds for {thresholds}")
        threshold_pairs = [
            (key, val) for key, values in thresholds.items() for val in values
        ]
        confusion_matrix = (
            _binary_confusion_matrix(fcst, obs, threshold_pairs, dim).rename(
                {"threshold": f"{prefix}threshold{suffix}"}
            )  # make threshold dimension unique
        )
        result[f"{prefix}contingency_table{suffix}"] = confusion_matrix

    result = result.expand_dims({"source": [source]})
    return result


def _circular_mean_var(
    data: xr.DataArray, dim: list[str]
) -> tuple[xr.DataArray, xr.DataArray]:
    """Circular mean and variance of angles in degrees.

    The mean is the direction of the average unit vector, so the mean of 359 and
    1 deg is 0 deg, not 180 deg. The variance is 1 - (length of the average unit
    vector): 0 when all angles are equal, 1 when they are spread evenly.
    """
    rad = np.deg2rad(data)
    sin_mean = np.sin(rad).mean(dim=dim, skipna=True)
    cos_mean = np.cos(rad).mean(dim=dim, skipna=True)
    mean = np.mod(np.degrees(np.arctan2(sin_mean, cos_mean)), 360.0)
    var = 1 - np.hypot(sin_mean, cos_mean)
    return mean, var


def _compute_statistics(
    data: xr.DataArray,
    dim: list[str],
    prefix="",
    suffix="",
    source="",
    circular: bool = False,
) -> xr.Dataset:
    """
    Compute basic statistics of a xarray DataArray (data).
    Returns a xarray Dataset with the computed statistics.
    With ``circular`` (angles in degrees) the mean and variance are circular
    (see _circular_mean_var), and min and max are left out: they have no meaning
    on a circle.
    """
    if circular:
        mean, var = _circular_mean_var(data, dim=dim)
        stats = xr.Dataset({f"{prefix}mean{suffix}": mean, f"{prefix}var{suffix}": var})
    else:
        stats = xr.Dataset(
            {
                f"{prefix}mean{suffix}": data.mean(dim=dim, skipna=True),
                f"{prefix}var{suffix}": data.var(dim=dim, skipna=True),
                f"{prefix}min{suffix}": data.min(dim=dim, skipna=True),
                f"{prefix}max{suffix}": data.max(dim=dim, skipna=True),
            }
        )
    stats = stats.expand_dims({"source": [source]})
    return stats


def _count_points(valid: xr.DataArray, dim: list[str], source: str) -> xr.DataArray:
    """Number of valid points over ``dim``, as float so it can be aggregated like
    the other metrics."""
    da = valid.sum(dim=dim).astype("float64").expand_dims({"source": [source]})
    da.attrs = {"units": "1", "long_name": "number of valid points"}
    return da


def _merge_metrics(ds: xr.Dataset, num_workers: int = 4) -> xr.Dataset:
    out = xr.merge(ds, compat="no_conflicts")
    if "forecast_reference_time" not in out.dims:
        out = out.expand_dims("forecast_reference_time").set_coords(
            "forecast_reference_time"
        )
    out = out.compute(num_workers=num_workers, scheduler="threads")
    return out


def _obs_only_statistics(
    fcst: xr.Dataset,
    obs: xr.Dataset,
    masks: xr.DataArray,
    station_masks: xr.DataArray,
    obs_label: str,
    dim: list[str],
    num_workers: int,
) -> list[xr.Dataset]:
    """Statistics of the parameters that only the truth provides (no forecast yet).

    No scores can be computed for them, but their truth statistics are kept so
    that they still appear in the reports. Like the other parameters, they carry
    the region and station_group dimensions.
    """
    stats = []
    for param in obs.data_vars:
        if param in fcst.data_vars:
            continue
        LOG.info("Parameter %s only in obs: computing obs statistics only", param)
        obs_param = obs[param].where(masks).where(station_masks)
        obs_stats = _compute_statistics(
            obs_param,
            prefix=param + ".",
            source=obs_label,
            dim=dim,
            circular=is_circular(param),
        )
        obs_stats[f"{param}.n_points"] = _count_points(
            obs_param.notnull(), dim, obs_label
        )
        if "forecast_reference_time" in fcst.coords:
            obs_stats = obs_stats.assign_coords(
                forecast_reference_time=fcst["forecast_reference_time"]
            )
        stats.append(_merge_metrics([obs_stats], num_workers=num_workers))
    return stats


def mask_forecast_where_truth_missing(
    fcst: xr.Dataset, truth: xr.Dataset, params: list[str]
) -> xr.Dataset:
    """Set ``params`` of the forecast to NaN where the truth has no value.

    Used for pressure-level params, whose truth is masked below ground, so that
    the forecast statistics (mean, var, ...) cover the same points as the scores.
    ``truth`` must be aligned to the forecast lead times (``truth.sel(time=fcst
    ["valid_time"])``).
    """
    fcst = fcst.copy()
    for param in params:
        if param in fcst.data_vars and param in truth.data_vars:
            valid = truth[param].notnull().reset_coords(drop=True)
            fcst[param] = fcst[param].where(valid)
    return fcst


def _create_station_group_masks(
    values_coord: xr.DataArray | None, holdout_stations: list[str] | None
) -> xr.DataArray:
    """Boolean masks over the values dimension for station groups.

    Always includes "all" (every verify() output carries a station_group dimension,
    so downstream consumers never need to check whether it's present). When
    holdout_stations is empty/None, "all" is the only group — the holdout/holdin
    split is only meaningful, and only added, when stations are actually held out.

    values_coord is None for truth on a regular (y, x) grid, e.g. INCA. Such data has
    no stations, so only the "all" group exists, as a mask without spatial dims.
    """
    if values_coord is None:
        if holdout_stations:
            raise ValueError("Holdout stations require station truth on 'values'.")
        return xr.DataArray(
            [True], coords={"station_group": ["all"]}, dims=["station_group"]
        )
    all_nat_abbr = values_coord.values
    if not holdout_stations:
        return xr.DataArray(
            np.ones((1, len(all_nat_abbr)), dtype=bool),
            coords={"station_group": ["all"], "values": all_nat_abbr},
            dims=["station_group", "values"],
        )
    is_holdout = np.isin(all_nat_abbr, holdout_stations)
    return xr.DataArray(
        np.stack([np.ones_like(is_holdout), is_holdout, ~is_holdout]),
        coords={
            "station_group": ["all", "holdout", "holdin"],
            "values": all_nat_abbr,
        },
        dims=["station_group", "values"],
    )


def _bbox_polygon(lon_min, lon_max, lat_min, lat_max) -> Polygon:
    return Polygon(
        [
            (lon_min, lat_min),
            (lon_max, lat_min),
            (lon_max, lat_max),
            (lon_min, lat_max),
            (lon_min, lat_min),
        ]
    )


def verify(
    fcst: xr.Dataset,
    obs: xr.Dataset,
    fcst_label: str,
    obs_label: str,
    regions: list[dict],
    dim: list[str] | None = None,
    threshold_dict: dict[str, dict[str, list[float]]] | None = None,
    num_workers: int | None = None,
    holdout_stations: list[str] | None = None,
    max_missing_fraction: float = 0.0,
) -> xr.Dataset:
    """
    Compute verification metrics and statistics comparing forecast and observation datasets.

    This function aligns the forecast (fcst) and observation (obs) xarray Datasets, applies spatial region masks,
    and computes standard verification metrics (e.g., BIAS, MSE, MAE, CORR) and basic statistics (mean, var, min, max)
    for each parameter and region. Optionally, categorical metrics using thresholds can be computed.

    Parameters
    ----------
    fcst : xr.Dataset
        Forecast dataset with named data variables (parameters) and spatial/temporal coordinates.
    obs : xr.Dataset
        Observation (truth) dataset, aligned with fcst.
    fcst_label : str
        Label for the forecast source (used in output dataset).
    obs_label : str
        Label for the observation source (used in output dataset).
    regions : list[dict]
        Ordered list of region specs. Each entry is either
        ``{"type": "bbox", "name": ..., "bbox": [lon_min, lon_max, lat_min, lat_max]}`` or
        ``{"type": "shp", "name": ..., "path": ...}``. The list order is preserved in the
        output NetCDF region coordinate; the first entry is the domain region used by
        dashboards and scorecards when region stratification is not active.
    dim : list[str] or None, optional
        List of dimension names to reduce over when computing metrics/statistics. If None, tries to infer from fcst.
    threshold_dict : dict[str, dict[str, list[float]]] or None, optional
        Dictionary mapping parameter names to threshold dicts for categorical metrics.
        Each threshold dict maps operator keys (gt, ge, lt, le, eq, ne) to lists of values.
        If None, no thresholds used.
    num_workers : int or None, optional
        Number of parallel workers for computation. If None, uses available CPU cores minus 2.
    holdout_stations : list[str] or None, optional
        Station nat_abbr forming the "holdout" station group. The output always
        carries a station_group dimension — ["all"] when this is None/empty, or
        ["all", "holdout", "holdin"] when stations are given — so callers never need to check
        for its presence.
    max_missing_fraction : float, optional
        Maximum allowed fraction of missing forecast values among obs-valid in-region points
        before a metric is set to NaN. Computed per region and time step over the reduction
        dimensions. Default is 0.0 to require that competing forecasts are
        evaluated on exactly the same set of observations.

    Circular parameters (wind direction, see ``is_circular``) are scored on the shortest
    angular error. Parameters in ``CATEGORICAL_PARAMS`` (precipitation type) only get
    the contingency tables of their thresholds; their continuous scores are NaN.

    Returns
    -------
    xr.Dataset
        Dataset containing computed verification metrics and statistics for each parameter, region, and source.
        Dimensions typically include region, source, and any non-reduced dimensions from the input datasets.
    """
    start = time.time()

    if num_workers is None:
        try:
            num_workers = len(os.sched_getaffinity(0))
        except AttributeError:
            num_workers = max((os.cpu_count() or 6) - 2, 1)

    if dim is None:
        if "x" in fcst.dims and "y" in fcst.dims:
            dim = ["x", "y"]
        elif "values" in fcst.dims:
            dim = ["values"]
        else:
            dim = ["values"]

    if not regions:
        raise ValueError(
            "At least one region must be specified. "
            "Provide an ordered list of region specs via the 'regions' argument."
        )

    fcst_aligned, obs_aligned = xr.align(fcst, obs, join="inner", copy=False)
    region_polygons = ShapefileSpatialAggregationMasks(regions=regions)
    masks = region_polygons.get_masks(
        lon=obs_aligned["longitude"], lat=obs_aligned["latitude"]
    )

    station_masks = _create_station_group_masks(
        obs_aligned["values"] if "values" in obs_aligned.dims else None,
        holdout_stations,
    )
    if holdout_stations:
        LOG.info(
            "Station group masks created: %d holdout, %d holdin stations",
            int(station_masks.sel(station_group="holdout").sum()),
            int(station_masks.sel(station_group="holdin").sum()),
        )

    scores = []
    for param in fcst_aligned.data_vars:
        if param not in obs_aligned.data_vars:
            LOG.warning("Parameter %s not in obs, skipping", param)
            continue
        thresholds = (
            threshold_dict.get(param, None)
            if isinstance(threshold_dict, dict)
            else None
        )
        LOG.info(
            "Verifying parameter %s for %d regions, thresholds: %s",
            param,
            len(masks.region),
            thresholds,
        )

        # Apply all region masks at once via broadcast — adds "region" as leading dim
        fcst_param = fcst_aligned[param].where(masks)
        obs_param = obs_aligned[param].where(masks)

        # Apply station group masks — adds "station_group" dim, always present
        # (["all"], or ["all", "holdout", "holdin"] when holdout_stations is set)
        fcst_param = fcst_param.where(station_masks)
        obs_param = obs_param.where(station_masks)
        # Missing fraction: among obs-valid in-region points, fraction where fcst is missing.
        # Normalising by obs availability avoids penalising parameters with fewer stations.
        missing_fraction = (
            fcst_param.isnull().where(obs_param.notnull()).mean(dim=dim, skipna=True)
        )
        too_many_missing = missing_fraction > max_missing_fraction

        score = _compute_scores(
            fcst_param,
            obs_param,
            prefix=param + ".",
            source=fcst_label,
            dim=dim,
            thresholds=thresholds,
            circular=is_circular(param),
            categorical=param in CATEGORICAL_PARAMS,
        ).where(~too_many_missing)
        fcst_stats = _compute_statistics(
            fcst_param,
            prefix=param + ".",
            source=fcst_label,
            dim=dim,
            circular=is_circular(param),
        ).where(~too_many_missing)
        obs_stats = _compute_statistics(
            obs_param,
            prefix=param + ".",
            source=obs_label,
            dim=dim,
            circular=is_circular(param),
        )
        # Number of points behind the scores, per region, station group and lead
        # time: where forecast and truth both have a value (forecast source), and
        # where the truth has a value (truth source). Missing points (e.g. pressure
        # levels below ground) are skipped by all scores and statistics.
        fcst_stats[f"{param}.n_points"] = _count_points(
            fcst_param.notnull() & obs_param.notnull(), dim, fcst_label
        )
        obs_stats[f"{param}.n_points"] = _count_points(
            obs_param.notnull(), dim, obs_label
        )
        param_statistics = xr.concat([fcst_stats, obs_stats], dim="source")
        # Single compute per parameter: score + statistics share fcst_param/obs_param
        # subgraphs so dask evaluates the data in one pass, preventing graph bloat.
        scores.append(
            _merge_metrics([score, param_statistics], num_workers=num_workers)
        )

    scores += _obs_only_statistics(
        fcst=fcst_aligned,
        obs=obs_aligned,
        masks=masks,
        station_masks=station_masks,
        obs_label=obs_label,
        dim=dim,
        num_workers=num_workers,
    )

    out = xr.merge(scores, join="outer", compat="no_conflicts")
    LOG.info("Computed metrics in %.2f seconds", time.time() - start)
    LOG.info("Metrics dataset: \n%s", out)
    return out
