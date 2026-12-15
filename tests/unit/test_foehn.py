import numpy as np
import pandas as pd
import pytest

from events.foehn import foehn_hours, foehn_windows
from events.foehn import (
    add_station_values,
    lead_scores,
    model_only_episodes,
    model_points,
    strength,
    timing,
    wind_direction,
)


def _hourly(dp_hpa, dd_alt, start="2025-03-21T01:00"):
    n = len(dp_hpa)
    idx = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame(
        {
            "PMSL_LUG": 101_000 + np.asarray(dp_hpa, float) * 100,
            "PMSL_ALT": np.full(n, 101_000.0),
            "DD_10M_ALT": np.asarray(dd_alt, float),
        },
        index=idx,
    )


def test_needs_both_pressure_gradient_and_south_wind():
    h = foehn_hours(_hourly([6, 6, 2, 6, np.nan, 6], [180, 20, 180, 225, 180, 180]))

    # 6 hPa + S | 6 hPa but N wind | S but weak gradient | edge of sector | missing
    assert h["foehn"].tolist() == [True, False, False, True, False, True]
    assert h["dp_hpa"].iloc[0] == 6


def test_window_needs_three_foehn_hours_and_ends_at_the_window_end():
    # 12 hours from 01 UTC: window ending 06 UTC has 2 foehn hours, the one ending
    # 12 UTC has 4.
    dp = [6, 6, 0, 0, 0, 0] + [6, 6, 6, 6, 0, 0]
    win = foehn_windows(foehn_hours(_hourly(dp, [180] * 12)))

    assert list(win.index.strftime("%H")) == ["06", "12"]
    assert win["foehn_hours"].tolist() == [2, 4]
    assert win["label"].tolist() == ["", "foehn"]
    assert win["dp_max_hpa"].tolist() == [6, 6]


# --- scoring a model against the stations -------------------------------------


INIT = pd.Timestamp("2024-03-25T00")


def test_wind_direction_is_where_the_wind_comes_from():
    assert wind_direction(0.0, -1.0) == 0  # blowing south: from the north
    assert wind_direction(0.0, 1.0) == 180
    assert wind_direction(-1.0, 0.0) == 90


def _points(foehn_steps, source="m", steps=range(0, 126, 6)):
    """Model point table: south wind and 6 hPa at foehn_steps, else 0 hPa."""
    rows = []
    for s in steps:
        on = s in foehn_steps
        rows.append(
            {
                "init": INIT,
                "source": source,
                "step_h": s,
                "valid_time": INIT + pd.Timedelta(hours=s),
                "msl_LUG": 101_000 + (600 if on else 0),
                "msl_ALT": 101_000.0,
                "u_ALT": 0.0,
                "v_ALT": 5.0,  # from the south
            }
        )
    return model_points(pd.DataFrame(rows))


def _stations(foehn_steps):
    idx = pd.date_range(INIT, INIT + pd.Timedelta(hours=126), freq="h")
    on = [(t - INIT) / pd.Timedelta("1h") in foehn_steps for t in idx]
    return pd.DataFrame(
        {
            "dp_hpa": np.where(on, 6.0, 0.0),
            "DD_10M_ALT": 180.0,
            "SP_10M_ALT": 8.0,
            "VMAX_10M_ALT": 20.0,
        },
        index=idx,
    )


STATION = [30, 36, 42]


def _scored(model_steps, source="m"):
    return add_station_values(_points(model_steps, source), _stations(STATION))


def test_points_and_station_values_line_up_and_drop_the_start():
    d = _scored([36, 42, 48])
    assert d["step_h"].min() == 6
    assert d.loc[d["step_h"] == 36, ["dp", "obs_dp", "foehn"]].iloc[0].tolist() == [
        6.0,
        6.0,
        True,
    ]
    assert d["obs_foehn"].sum() == 3


def test_lead_scores_with_an_ensemble_vote():
    d = pd.concat(
        [_scored([30, 36], "e/001"), _scored([36, 42], "e/002"), _scored(STATION, "c")]
    )
    s = lead_scores(d, bands=[0, 120])
    assert s.loc[("(0, 120]", "c"), ("pod", "mean")] == 1.0
    assert s.loc[("(0, 120]", "e"), ("pod", "mean")] == pytest.approx(2 / 3)
    ens = s.loc[("(0, 120]", "ensemble (>= 1 of 2)"), ("pod", "mean")]
    assert ens == 1.0  # half of the members is enough


def test_strength_union_picks_station_or_model_times():
    d = _scored([36, 42, 48])
    assert strength(d, (0, 120), "station")["times"].iloc[0] == 3
    assert strength(d, (0, 120), "model")["times"].iloc[0] == 3
    assert strength(d, (0, 120), "union")["times"].iloc[0] == 4


def test_timing_onset_and_end_error():
    t = timing(_scored([36, 42, 48]))
    assert len(t) == 1
    assert t[["onset_err_h", "end_err_h"]].iloc[0].tolist() == [6.0, 6.0]
    assert t["found"].iloc[0]
    assert not timing(_scored([90]))["found"].iloc[0]


def test_model_only_episodes():
    o = model_only_episodes(_scored([36, 90, 96]))
    assert o.loc["m", "model_episodes"] == 2
    assert o.loc["m", "without_station"] == 1
