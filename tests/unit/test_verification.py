import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))
from verification_aggregation import aggregate_results

from verification import (
    _compute_statistics,
    apply_lapse_rate_correction_inplace,
    decode_metric,
    is_circular,
    mask_forecast_where_truth_missing,
    verify,
)


@pytest.mark.parametrize(
    "label, expected",
    [
        # happy path: no extra 'p' outside decimal markers, no operator substring in words
        ("ETS_gt_10p5", "ETS > 10.5"),
        ("ETS_ge_10p5", "ETS >= 10.5"),
        ("FAR_lt_5p0", "FAR < 5.0"),
        ("ETS_le_10p5", "ETS <= 10.5"),
        ("POD_eq_0p0", "POD == 0.0"),
        ("FAR_ne_5p5", "FAR != 5.5"),
        # edge cases: 'p' in variable name
        ("precip_gt_1p0", "precip > 1.0"),
        ("temp_lt_0p0", "temp < 0.0"),
        # edge case: operator abbreviation inside a word
        ("simple_label", "simple_label"),
    ],
)
def test_decode_metric(label, expected):
    assert decode_metric(label) == expected


def _make_verif_dataset(forecast_reference_times):
    """Minimal verification dataset with a single continuous metric."""
    n = len(forecast_reference_times)
    return xr.Dataset(
        {
            "T_2M.BIAS": (
                ["forecast_reference_time", "region", "source"],
                np.ones((n, 1, 1)),
            )
        },
        coords={
            "forecast_reference_time": forecast_reference_times,
            "region": ["global"],
            "source": ["fcst"],
        },
    )


def test_aggregate_results_n_samples_global():
    forecast_reference_times = np.array(
        ["2024-01-01T00", "2024-04-01T00", "2024-07-01T00", "2024-10-01T00"],
        dtype="datetime64[ns]",
    )
    out = aggregate_results(_make_verif_dataset(forecast_reference_times))

    assert "n_samples" in out.data_vars
    assert int(out["n_samples"].sel(season="all", init_hour=-999)) == 4


def test_aggregate_results_n_samples_by_season():
    # 2 DJF (Jan), 1 MAM (Apr), 1 JJA (Jul)
    forecast_reference_times = np.array(
        ["2024-01-01T00", "2024-01-15T00", "2024-04-01T00", "2024-07-01T00"],
        dtype="datetime64[ns]",
    )
    out = aggregate_results(_make_verif_dataset(forecast_reference_times))

    assert int(out["n_samples"].sel(season="DJF", init_hour=-999)) == 2
    assert int(out["n_samples"].sel(season="MAM", init_hour=-999)) == 1
    assert int(out["n_samples"].sel(season="JJA", init_hour=-999)) == 1


def test_aggregate_results_n_samples_by_init_hour():
    # 3 times at 00Z, 1 time at 12Z
    forecast_reference_times = np.array(
        ["2024-01-01T00", "2024-04-01T00", "2024-07-01T00", "2024-10-01T12"],
        dtype="datetime64[ns]",
    )
    out = aggregate_results(_make_verif_dataset(forecast_reference_times))

    assert int(out["n_samples"].sel(season="all", init_hour=0)) == 3
    assert int(out["n_samples"].sel(season="all", init_hour=12)) == 1


def test_aggregate_results_n_samples_by_season_and_init_hour():
    # DJF/00Z: 2, DJF/12Z: 1, JJA/00Z: 1
    forecast_reference_times = np.array(
        ["2024-01-01T00", "2024-01-15T00", "2024-01-20T12", "2024-07-01T00"],
        dtype="datetime64[ns]",
    )
    out = aggregate_results(_make_verif_dataset(forecast_reference_times))

    assert int(out["n_samples"].sel(season="DJF", init_hour=0)) == 2
    assert int(out["n_samples"].sel(season="DJF", init_hour=12)) == 1
    assert int(out["n_samples"].sel(season="JJA", init_hour=0)) == 1


# ---------------------------------------------------------------------------
# apply_lapse_rate_correction
# ---------------------------------------------------------------------------


@pytest.fixture
def make_lapse_rate_datasets():
    def _make(fcst_elev, obs_elev, t2m=280.0, td2m=270.0, ps=90000.0):
        n = len(fcst_elev)
        fcst = xr.Dataset(
            {
                "T_2M": (["step", "values"], np.full((3, n), t2m, dtype=np.float32)),
                "TD_2M": (["step", "values"], np.full((3, n), td2m, dtype=np.float32)),
                "PS": (["step", "values"], np.full((3, n), ps, dtype=np.float32)),
            },
            coords={"elevation": ("values", np.array(fcst_elev, dtype=np.float32))},
        )
        obs = xr.Dataset(
            coords={"elevation": ("values", np.array(obs_elev, dtype=np.float32))}
        )
        return fcst, obs

    return _make


def test_lapse_rate_correction_temperature(make_lapse_rate_datasets):
    # Station 500 m above forecast grid cell → T should decrease by 0.0065 * 500 = 3.25 K
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[500.0], obs_elev=[1000.0])
    apply_lapse_rate_correction_inplace(fcst, obs, ["T_2M", "TD_2M"])
    np.testing.assert_allclose(fcst["T_2M"].values, 280.0 - 0.0065 * 500.0, atol=1e-4)


def test_lapse_rate_correction_dewpoint_unchanged(make_lapse_rate_datasets):
    # TD_2M is not corrected — only T_2M gets the lapse-rate adjustment
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[500.0], obs_elev=[1000.0])
    apply_lapse_rate_correction_inplace(fcst, obs, ["T_2M", "TD_2M"])
    np.testing.assert_array_equal(fcst["TD_2M"].values, 270.0)


def test_lapse_rate_correction_station_below_grid(make_lapse_rate_datasets):
    # Station 300 m below forecast grid → T should increase by 0.0065 * 300 = 1.95 K
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[800.0], obs_elev=[500.0])
    apply_lapse_rate_correction_inplace(fcst, obs, ["T_2M"])
    np.testing.assert_allclose(fcst["T_2M"].values, 280.0 + 0.0065 * 300.0, atol=1e-4)


def test_lapse_rate_correction_surface_pressure(make_lapse_rate_datasets):
    # Station 500 m above forecast grid cell → PS should decrease by 11.5 * 500 = 5750 Pa
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[500.0], obs_elev=[1000.0])
    apply_lapse_rate_correction_inplace(fcst, obs, ["T_2M", "PS"])
    np.testing.assert_allclose(fcst["PS"].values, 90000.0 - 11.5 * 500.0, atol=1e-2)


def test_lapse_rate_correction_surface_pressure_station_below_grid(
    make_lapse_rate_datasets,
):
    # Station 300 m below forecast grid → PS should increase by 11.5 * 300 = 3450 Pa
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[800.0], obs_elev=[500.0])
    apply_lapse_rate_correction_inplace(fcst, obs, ["PS"])
    np.testing.assert_allclose(fcst["PS"].values, 90000.0 + 11.5 * 300.0, atol=1e-2)


def test_lapse_rate_correction_raises_without_forecast_elevation(
    make_lapse_rate_datasets,
):
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[500.0], obs_elev=[1000.0])
    fcst_no_elev = fcst.drop_vars("elevation")
    with pytest.raises(ValueError, match="forecast"):
        apply_lapse_rate_correction_inplace(fcst_no_elev, obs, ["T_2M", "TD_2M"])


def test_lapse_rate_correction_raises_without_obs_elevation(make_lapse_rate_datasets):
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[500.0], obs_elev=[1000.0])
    obs_no_elev = obs.drop_vars("elevation")
    with pytest.raises(ValueError, match="observations"):
        apply_lapse_rate_correction_inplace(fcst, obs_no_elev, ["T_2M", "TD_2M"])


def test_lapse_rate_correction_only_requested_params(make_lapse_rate_datasets):
    # Pass only T_2M in params — TD_2M and PS should not be corrected
    fcst, obs = make_lapse_rate_datasets(fcst_elev=[500.0], obs_elev=[1000.0])
    apply_lapse_rate_correction_inplace(fcst, obs, ["T_2M"])
    np.testing.assert_allclose(fcst["T_2M"].values, 280.0 - 0.0065 * 500.0, atol=1e-4)
    np.testing.assert_array_equal(fcst["TD_2M"].values, 270.0)
    np.testing.assert_array_equal(fcst["PS"].values, 90000.0)


# ---------------------------------------------------------------------------
# verify — missing-fraction masking
# ---------------------------------------------------------------------------


_FRT = np.datetime64("2024-01-01T00", "ns")
_REGION = [{"type": "bbox", "name": "all", "bbox": [1.5, 16, 43, 49.5]}]


def _station_coords(n):
    """Coordinates for n stations inside the test region (lon 1.5–16, lat 43–49.5)."""
    return {
        "longitude": ("values", np.linspace(5.0, 10.0, n)),
        "latitude": ("values", np.linspace(46.0, 47.0, n)),
        "forecast_reference_time": _FRT,
    }


def test_verify_missing_fraction_varies_by_parameter():
    """Parameters with fewer valid obs stations must still yield non-NaN metrics.

    T_2M has obs at only 5 of 10 stations; TOT_PREC has obs at all 10.
    The forecast is complete for both parameters.  Because missing fraction is
    normalised by the number of obs-valid points (not total stations), the
    fraction of missing forecast values is 0 for both parameters and metrics
    must not be masked.
    """
    n = 10
    coords = _station_coords(n)
    fcst_vals = np.ones(n, dtype=np.float32)

    obs_t2m = np.ones(n, dtype=np.float32)
    obs_t2m[:5] = np.nan  # only half of T_2M stations are reporting

    fcst = xr.Dataset(
        {"T_2M": ("values", fcst_vals), "TOT_PREC": ("values", fcst_vals)},
        coords=coords,
    )
    obs = xr.Dataset(
        {"T_2M": ("values", obs_t2m), "TOT_PREC": ("values", fcst_vals)},
        coords=coords,
    )

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    t2m_bias = result["T_2M.BIAS"].sel(region="all", source="fcst").values.item()
    prec_bias = result["TOT_PREC.BIAS"].sel(region="all", source="fcst").values.item()
    assert not np.isnan(t2m_bias), "T_2M BIAS should not be NaN"
    assert not np.isnan(prec_bias), "TOT_PREC BIAS should not be NaN"


def test_verify_missing_fraction_varies_by_lead_time():
    """Steps with fewer valid obs stations must still yield non-NaN metrics.

    At step 0 all 10 stations have obs; at step 1 only 5 do.  The forecast is
    complete at every step.  Missing fraction normalised by obs-valid count is
    0 at both steps, so metrics must not be masked at either lead time.
    """
    n = 10
    coords = _station_coords(n)
    steps = np.array([0, 1])

    fcst_vals = np.ones((2, n), dtype=np.float32)

    obs_vals = np.ones((2, n), dtype=np.float32)
    obs_vals[1, :5] = np.nan  # step 1: only half the stations are reporting

    fcst = xr.Dataset(
        {"T_2M": (["step", "values"], fcst_vals)},
        coords={"step": steps, **coords},
    )
    obs = xr.Dataset(
        {"T_2M": (["step", "values"], obs_vals)},
        coords={"step": steps, **coords},
    )

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    bias = result["T_2M.BIAS"].sel(region="all", source="fcst")
    assert not np.any(np.isnan(bias.values)), (
        f"T_2M BIAS should be non-NaN at every step, got {bias.values}"
    )


def _half_missing_forecast():
    """Forecast missing at half of the stations; obs complete; both equal to 1 elsewhere."""
    n = 10
    coords = _station_coords(n)
    fcst_vals = np.ones(n, dtype=np.float32)
    fcst_vals[:5] = np.nan
    fcst = xr.Dataset({"T_2M": ("values", fcst_vals)}, coords=coords)
    obs = xr.Dataset({"T_2M": ("values", np.ones(n, dtype=np.float32))}, coords=coords)
    return fcst, obs


def test_verify_tolerant_threshold_scores_available_points_despite_gaps():
    """With max_missing_fraction=1.0, gaps are left out instead of masking."""
    fcst, obs = _half_missing_forecast()

    result = verify(
        fcst,
        obs,
        "fcst",
        "obs",
        regions=_REGION,
        num_workers=1,
        max_missing_fraction=1.0,
    )

    bias = result["T_2M.BIAS"].sel(region="all", source="fcst").values.item()
    assert bias == pytest.approx(0.0), "BIAS should use the 5 points with a forecast"


def test_verify_obs_stats_not_masked_by_forecast_gaps():
    """Obs statistics must remain non-NaN in regions where the forecast has gaps.

    Half of the forecast values are NaN (simulating extrapolation masking) and a
    strict threshold is requested, so scores are masked. Obs statistics should
    still be valid because they do not depend on forecast coverage.
    """
    fcst, obs = _half_missing_forecast()

    result = verify(
        fcst,
        obs,
        "fcst",
        "obs",
        regions=_REGION,
        num_workers=1,
        max_missing_fraction=0.0,
    )

    # Score should be NaN (too many missing forecasts)
    bias = result["T_2M.BIAS"].sel(region="all", source="fcst").values.item()
    assert np.isnan(bias), "BIAS should be NaN when forecast has too many gaps"

    # Obs statistics must survive regardless
    obs_mean = result["T_2M.mean"].sel(region="all", source="obs").values.item()
    assert not np.isnan(obs_mean), (
        "Obs mean should not be NaN when obs data is complete"
    )


def test_verify_keeps_obs_statistics_for_truth_only_params():
    """A parameter only the truth provides yields obs statistics and no scores."""
    n = 10
    coords = _station_coords(n)
    fcst = xr.Dataset({"T_2M": ("values", np.ones(n))}, coords=coords)
    obs = xr.Dataset(
        {"T_2M": ("values", np.ones(n)), "CAPE_MU": ("values", np.full(n, 300.0))},
        coords=coords,
    )

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    cape_mean = result["CAPE_MU.mean"].sel(region="all", station_group="all")
    assert cape_mean.sel(source="obs").item() == 300.0
    assert np.isnan(cape_mean.sel(source="fcst").item())
    assert "CAPE_MU.BIAS" not in result
    assert "forecast_reference_time" in result["CAPE_MU.mean"].dims


def test_verify_gridded_truth_has_only_all_station_group():
    """Truth on a regular (y, x) grid, like INCA, has no stations: verify() works
    and every variable carries the single "all" station group."""
    lat, lon = np.meshgrid(
        np.linspace(46.0, 47.0, 3), np.linspace(5.0, 10.0, 4), indexing="ij"
    )
    coords = {
        "y": np.arange(3),
        "x": np.arange(4),
        "latitude": (("y", "x"), lat),
        "longitude": (("y", "x"), lon),
        "forecast_reference_time": _FRT,
    }
    fcst = xr.Dataset({"T_2M": (("y", "x"), np.ones((3, 4)))}, coords=coords)
    obs = xr.Dataset(
        {
            "T_2M": (("y", "x"), np.zeros((3, 4))),
            "CAPE_MU": (("y", "x"), np.full((3, 4), 300.0)),
        },
        coords=coords,
    )

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    assert list(result["station_group"].values) == ["all"]
    for var in ("T_2M.BIAS", "CAPE_MU.mean"):
        assert "station_group" in result[var].dims
    bias = result["T_2M.BIAS"].sel(region="all", source="fcst", station_group="all")
    assert bias.item() == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Holdout stations"):
        verify(
            fcst,
            obs,
            "fcst",
            "obs",
            regions=_REGION,
            num_workers=1,
            holdout_stations=["CHM"],
        )


def test_load_holdout_stations(tmp_path):
    """Station codes round-trip through the holdout CSV, including NaN-like ones."""
    from verification_metrics import load_holdout_stations

    path = tmp_path / "holdout.csv"
    path.write_text("nat_abbr\nCHM\nNA\nFRE\n")
    assert load_holdout_stations(path) == ["CHM", "NA", "FRE"]


@pytest.mark.parametrize(
    "truth_root, values, expected",
    [
        # station truth: stations missing from the truth are dropped
        ("jretrievedwh:bbox=45.7,48.0,5.8,10.8", ["CHM", "FRE", "KLO"], ["CHM"]),
        # station truth without any of the holdout stations
        ("jretrievedwh:SwissMetNet", ["KLO", "LUG"], None),
        # gridded truth on an unstructured grid also has a values dimension
        ("/data/analysis.zarr", [0, 1, 2], None),
        # a zarr is gridded even if its path mentions jretrieve
        ("/data/jretrieve-comparison/analysis.zarr", [0, 1, 2], None),
    ],
)
def test_select_holdout_stations(truth_root, values, expected):
    """Holdout stations are only used with station truth, restricted to its stations."""
    from verification_metrics import select_holdout_stations

    truth = xr.Dataset(
        {"T_2M": ("values", np.zeros(len(values)))}, coords={"values": values}
    )
    assert select_holdout_stations(["CHM", "BAS"], truth, Path(truth_root)) == expected


def test_verify_station_groups_split_holdout_and_holdin():
    """With holdout stations, scores are computed separately for all, holdout and
    holdin stations; without, only the "all" group is present."""
    stations = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    coords = _station_coords(len(stations)) | {"values": ("values", stations)}
    # Forecast error 1 at the holdout stations (BBB, EEE), 3 at the others.
    err = np.array([3, 1, 3, 3, 1, 3], dtype=np.float32)
    fcst = xr.Dataset({"T_2M": ("values", err)}, coords=coords)
    obs = xr.Dataset(
        {"T_2M": ("values", np.zeros(len(stations), np.float32))}, coords=coords
    )

    result = verify(
        fcst,
        obs,
        "fcst",
        "obs",
        regions=_REGION,
        num_workers=1,
        holdout_stations=["BBB", "EEE"],
    )
    bias = result["T_2M.BIAS"].sel(region="all", source="fcst")
    assert list(result["station_group"].values) == ["all", "holdout", "holdin"]
    assert bias.sel(station_group="holdout").item() == pytest.approx(1.0)
    assert bias.sel(station_group="holdin").item() == pytest.approx(3.0)
    assert bias.sel(station_group="all").item() == pytest.approx(err.mean())

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)
    assert list(result["station_group"].values) == ["all"]


def test_verify_wind_direction_uses_shortest_angular_error():
    """350 deg forecast vs 10 deg obs is an error of -20 deg, not 340 deg."""
    n = 4
    coords = _station_coords(n)
    fcst = xr.Dataset({"DD_10M": ("values", [350.0, 10.0, 180.0, 90.0])}, coords=coords)
    obs = xr.Dataset({"DD_10M": ("values", [10.0, 350.0, 170.0, 90.0])}, coords=coords)

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    scores = result.sel(region="all", station_group="all", source="fcst")
    errors = np.array([-20.0, 20.0, 10.0, 0.0])
    assert scores["DD_10M.BIAS"].item() == pytest.approx(errors.mean())
    assert scores["DD_10M.MAE"].item() == pytest.approx(np.abs(errors).mean())
    assert scores["DD_10M.MSE"].item() == pytest.approx((errors**2).mean())

    # statistics are circular: mean direction of the unit vectors, no min/max
    rad = np.deg2rad([350.0, 10.0, 180.0, 90.0])
    sin_mean, cos_mean = np.sin(rad).mean(), np.cos(rad).mean()
    assert scores["DD_10M.mean"].item() == pytest.approx(
        np.degrees(np.arctan2(sin_mean, cos_mean)) % 360
    )
    assert scores["DD_10M.var"].item() == pytest.approx(
        1 - np.hypot(sin_mean, cos_mean)
    )
    assert "DD_10M.min" not in result and "DD_10M.max" not in result


def test_circular_statistics_wrap_around_north():
    """The circular mean of 359 and 1 deg is 0 deg, not 180 deg."""
    data = xr.DataArray([359.0, 1.0], dims="values")

    stats = _compute_statistics(data, dim=["values"], prefix="DD_10M.", circular=True)

    mean = stats["DD_10M.mean"].item()
    assert min(mean, 360 - mean) == pytest.approx(0.0, abs=1e-9)
    assert stats["DD_10M.var"].item() == pytest.approx(1 - np.cos(np.deg2rad(1.0)))


def test_verify_precipitation_type_only_gets_categorical_scores():
    n = 4
    coords = _station_coords(n)
    # WMO codes: rain, snow, none, mixed
    fcst = xr.Dataset({"PTYPE": ("values", [1.0, 5.0, 0.0, 7.0])}, coords=coords)
    obs = xr.Dataset({"PTYPE": ("values", [1.0, 5.0, 1.0, 5.0])}, coords=coords)

    result = verify(
        fcst,
        obs,
        "fcst",
        "obs",
        regions=_REGION,
        num_workers=1,
        threshold_dict={"PTYPE": {"eq": [1, 5]}},
    )

    scores = result.sel(region="all", station_group="all", source="fcst")
    for name in ("BIAS", "MSE", "MAE", "CORR"):
        assert np.isnan(scores[f"PTYPE.{name}"]).all()
    table = scores["PTYPE.contingency_table"]
    rain = table.sel({"PTYPE.threshold": "eq_1"})
    snow = table.sel({"PTYPE.threshold": "eq_5"})
    # rain: hit at 0, miss at 2; snow: hit at 1, miss at 3
    for t in (rain, snow):
        assert t.sel(contingency="tp_count").item() == 1
        assert t.sel(contingency="fn_count").item() == 1
        assert t.sel(contingency="fp_count").item() == 0


def test_verify_wind_direction_thresholds_use_raw_forecast():
    """Only the continuous scores use the angular error, not the contingency tables."""
    coords = _station_coords(1)
    fcst = xr.Dataset({"DD_10M": ("values", [350.0])}, coords=coords)
    obs = xr.Dataset({"DD_10M": ("values", [10.0])}, coords=coords)

    result = verify(
        fcst,
        obs,
        "fcst",
        "obs",
        regions=_REGION,
        num_workers=1,
        threshold_dict={"DD_10M": {"gt": [180.0]}},
    )

    table = result["DD_10M.contingency_table"].sel(
        region="all", station_group="all", source="fcst"
    )
    assert table.sel(contingency="fp_count").item() == 1  # 350 > 180, 10 is not


# ---------------------------------------------------------------------------
# station-list regions
# ---------------------------------------------------------------------------


def test_verify_station_list_region_selects_correct_stations():
    """A station-list region masks by nat_abbr, not by coordinates."""
    stations = ["AAA", "BBB", "CCC", "DDD"]
    coords = _station_coords(len(stations)) | {"values": ("values", stations)}
    # Forecast error: 10 at AAA and BBB, 0 at CCC and DDD
    err = np.array([10.0, 10.0, 0.0, 0.0], dtype=np.float32)
    fcst = xr.Dataset({"T_2M": ("values", err)}, coords=coords)
    obs = xr.Dataset(
        {"T_2M": ("values", np.zeros(len(stations), np.float32))}, coords=coords
    )

    regions = [
        {"type": "bbox", "name": "all", "bbox": [1.5, 16, 43, 49.5]},
        {"type": "station_list", "name": "mountain", "stations": ["AAA", "BBB"]},
        {"type": "station_list", "name": "valley", "stations": ["CCC", "DDD"]},
    ]
    result = verify(fcst, obs, "fcst", "obs", regions=regions, num_workers=1)

    bias = result["T_2M.BIAS"].sel(source="fcst", station_group="all")
    assert bias.sel(region="all").item() == pytest.approx(5.0)
    assert bias.sel(region="mountain").item() == pytest.approx(10.0)
    assert bias.sel(region="valley").item() == pytest.approx(0.0)


def test_verify_station_list_region_unknown_stations_ignored():
    """Stations in the list but absent from the data are silently ignored."""
    stations = ["AAA", "BBB"]
    coords = _station_coords(len(stations)) | {"values": ("values", stations)}
    fcst = xr.Dataset({"T_2M": ("values", [1.0, 2.0])}, coords=coords)
    obs = xr.Dataset({"T_2M": ("values", [0.0, 0.0])}, coords=coords)

    regions = [
        {"type": "station_list", "name": "partial", "stations": ["AAA", "MISSING"]},
    ]
    result = verify(fcst, obs, "fcst", "obs", regions=regions, num_workers=1)

    bias = result["T_2M.BIAS"].sel(region="partial", source="fcst", station_group="all")
    assert bias.item() == pytest.approx(1.0)  # only AAA contributes


def test_station_list_region_raises_on_gridded_truth():
    """Station-list regions are invalid with gridded (y, x) truth."""
    from verification import ShapefileSpatialAggregationMasks

    lat, lon = np.meshgrid(
        np.linspace(46.0, 47.0, 3), np.linspace(5.0, 10.0, 4), indexing="ij"
    )
    lon_da = xr.DataArray(lon, dims=("y", "x"))
    lat_da = xr.DataArray(lat, dims=("y", "x"))

    masks_obj = ShapefileSpatialAggregationMasks(
        regions=[{"type": "station_list", "name": "mtn", "stations": ["AAA"]}]
    )
    with pytest.raises(ValueError, match="station-based truth"):
        masks_obj.get_masks(lat_da, lon_da)


def test_verify_skips_missing_points_and_counts_valid_points():
    """Missing points (e.g. below ground) are left out of scores and statistics,
    and n_points counts the points behind them, per source."""
    n = 10
    coords = _station_coords(n)
    obs_vals = np.arange(n, dtype=np.float64)
    fcst_vals = obs_vals + 1.0
    obs_vals[:4] = np.nan  # truth missing (below ground)
    fcst_vals[4] = np.nan  # forecast missing
    fcst = xr.Dataset({"T_850": ("values", fcst_vals)}, coords=coords)
    obs = xr.Dataset({"T_850": ("values", obs_vals)}, coords=coords)

    result = verify(
        fcst,
        obs,
        "fcst",
        "obs",
        regions=_REGION,
        num_workers=1,
        max_missing_fraction=1.0,
    ).sel(region="all", station_group="all")

    n_points = result["T_850.n_points"]
    assert n_points.sel(source="fcst").item() == 5  # points 5..9
    assert n_points.sel(source="obs").item() == 6  # points 4..9
    assert result["T_850.BIAS"].sel(source="fcst").item() == pytest.approx(1.0)
    assert result["T_850.MSE"].sel(source="fcst").item() == pytest.approx(1.0)
    assert result["T_850.mean"].sel(source="obs").item() == pytest.approx(6.5)


def test_verify_counts_zero_points_for_region_without_data():
    n = 4
    coords = _station_coords(n)
    fcst = xr.Dataset({"T_850": ("values", np.ones(n))}, coords=coords)
    obs = xr.Dataset({"T_850": ("values", np.full(n, np.nan))}, coords=coords)

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    sel = result.sel(region="all", station_group="all")
    assert sel["T_850.n_points"].sel(source="fcst").item() == 0
    assert np.isnan(sel["T_850.MSE"].sel(source="fcst").item())


def test_verify_counts_points_of_truth_only_params():
    n = 4
    coords = _station_coords(n)
    fcst = xr.Dataset({"T_2M": ("values", np.ones(n))}, coords=coords)
    obs = xr.Dataset(
        {"T_2M": ("values", np.ones(n)), "T_850": ("values", [1.0, np.nan, 1.0, 1.0])},
        coords=coords,
    )

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    n_points = result["T_850.n_points"].sel(region="all", station_group="all")
    assert n_points.sel(source="obs").item() == 3


def test_mask_forecast_where_truth_missing():
    fcst = xr.Dataset(
        {"T_850": ("values", [1.0, 2.0, 3.0]), "T_2M": ("values", [1.0, 2.0, 3.0])}
    )
    truth = xr.Dataset(
        {
            "T_850": ("values", [1.0, np.nan, 3.0]),
            "T_2M": ("values", [np.nan, np.nan, 3.0]),
        }
    )

    out = mask_forecast_where_truth_missing(fcst, truth, ["T_850"])

    np.testing.assert_array_equal(out["T_850"].isnull(), [False, True, False])
    assert out["T_2M"].notnull().all()


@pytest.mark.parametrize(
    "param, expected",
    [
        ("DD_10M", True),
        ("DD_850", True),
        ("DD_500", True),
        ("SP_850", False),
        ("T_2M", False),
    ],
)
def test_is_circular(param, expected):
    assert is_circular(param) == expected


def test_verify_upper_air_wind_direction_uses_shortest_angular_error():
    n = 4
    coords = _station_coords(n)
    fcst = xr.Dataset({"DD_850": ("values", np.full(n, 355.0))}, coords=coords)
    obs = xr.Dataset({"DD_850": ("values", np.full(n, 5.0))}, coords=coords)

    result = verify(fcst, obs, "fcst", "obs", regions=_REGION, num_workers=1)

    bias = result["DD_850.BIAS"].sel(region="all", station_group="all", source="fcst")
    assert bias.item() == pytest.approx(-10.0)
