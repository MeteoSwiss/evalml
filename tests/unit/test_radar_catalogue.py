import numpy as np
import pandas as pd
import pytest

from events.radar_catalogue import box_mean, classify, window_stats

NY, NX = 40, 40
AREA = np.ones((NY, NX), dtype=bool)


def _hours(value=0.0):
    return np.full((6, NY, NX), value, dtype=float)


def test_local_heavy_cell_is_convective():
    hourly = _hours()
    hourly[2:4, 10:15, 10:15] = 22.0  # 44 mm in 2 h over 25 of 1600 cells

    s = window_stats(hourly, AREA)
    label = classify(pd.DataFrame([s]))[0]

    assert s["peak6_mm"] == pytest.approx(44.0)
    assert s["peak1_mm"] == pytest.approx(22.0)
    assert s["wet_frac"] == pytest.approx(25 / 1600)
    assert label == "convective"


def test_widespread_rain_without_intense_hours_is_synoptic():
    hourly = _hours(1.0)  # 6 mm everywhere
    hourly[:, 5:10, 5:10] = 6.0  # 36 mm in 6 h, but never 20 mm/h

    s = window_stats(hourly, AREA)

    assert s["wet_frac"] == 1.0
    assert classify(pd.DataFrame([s]))[0] == "synoptic"


def test_organised_storm_over_a_large_area_is_convective():
    hourly = _hours(1.0)  # widespread rain ...
    hourly[2, 5:10, 5:10] = 30.0  # ... with a 30 mm/h hour inside

    s = window_stats(hourly, AREA)

    assert s["wet_frac"] == 1.0 and s["peak1_mm"] == pytest.approx(30.0)
    assert classify(pd.DataFrame([s]))[0] == "convective"


def test_heavy_but_steady_local_rain_is_not_convective():
    hourly = _hours()
    hourly[:, 10:15, 10:15] = 6.0  # 36 mm in 6 h, 6 mm/h, small area

    s = window_stats(hourly, AREA)

    assert classify(pd.DataFrame([s]))[0] == ""


def test_single_pixel_spike_is_damped_by_the_box_mean():
    hourly = _hours()
    hourly[:, 20, 20] = 15.0  # 90 mm at one pixel: an artefact, not a storm

    s = window_stats(hourly, AREA)

    assert s["peak6_mm"] == pytest.approx(90 / 9)
    assert classify(pd.DataFrame([s]))[0] == ""


def test_hour_without_data_makes_the_window_incomplete():
    hourly = _hours()
    hourly[:, 10:15, 10:15] = 8.0
    hourly[3] = np.nan  # radar missing for one hour

    s = window_stats(hourly, AREA)

    assert not s["complete"] and np.isnan(s["peak6_mm"])
    assert classify(pd.DataFrame([s]))[0] == ""


def test_cells_outside_coverage_are_ignored():
    hourly = _hours()
    hourly[:, :, :20] = np.nan  # west half outside radar coverage
    hourly[:, 10:15, 25:30] = 8.0

    s = window_stats(hourly, AREA)

    assert s["complete"] and s["valid_frac"] == 0.5
    assert s["wet_frac"] == pytest.approx(25 / 800)


def test_box_mean_needs_half_the_box_valid():
    field = np.full((5, 5), np.nan)
    field[2, 2] = 9.0

    out = box_mean(field)

    assert np.isnan(out[2, 2])  # 1 of 9 cells valid
