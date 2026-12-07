"""South-foehn catalogue from two stations: Lugano (LUG, south of the Alps) and
Altdorf (ALT, Reuss valley, north side).

An hour is a south-foehn hour when

- the sea-level pressure at LUG exceeds that at ALT by at least ``dp_hpa``
  (default 4 hPa): the cross-Alpine pressure gradient that drives the foehn, and
- the 10 m wind at ALT blows from the south (direction within ``wind_dir`` degrees,
  default 135-225), i.e. the foehn has broken through to the valley floor.

A 6 h window (00-06, 06-12, 12-18, 18-24 UTC; hours ending at the window end)
is a foehn window when at least ``min_hours`` (default 3) of its hours are
foehn hours. The window also gets the maximum pressure difference and the
maximum ALT gust, for intensity statistics later.

First version; the thresholds are parameters so they can be tuned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SOUTH, NORTH = "LUG", "ALT"
WINDOW_H = 6


def foehn_hours(
    hourly: pd.DataFrame,
    dp_hpa: float = 4.0,
    wind_dir: tuple[float, float] = (135.0, 225.0),
) -> pd.DataFrame:
    """Add ``dp_hpa`` (LUG - ALT sea-level pressure) and a boolean ``foehn`` column.

    ``hourly`` is indexed by valid time (end of the hour) with columns
    ``PMSL_LUG``, ``PMSL_ALT`` (Pa), ``DD_10M_ALT`` (deg). Hours with any of these
    missing are never foehn hours.
    """
    out = hourly.copy()
    out["dp_hpa"] = (hourly[f"PMSL_{SOUTH}"] - hourly[f"PMSL_{NORTH}"]) / 100.0
    dd = hourly[f"DD_10M_{NORTH}"]
    out["foehn"] = (
        (out["dp_hpa"] >= dp_hpa) & (dd >= wind_dir[0]) & (dd <= wind_dir[1])
    ).fillna(False)
    return out


def foehn_windows(hours: pd.DataFrame, min_hours: int = 3) -> pd.DataFrame:
    """One row per 6 h window, indexed by its end time; label "foehn" or ""."""
    # label="right", closed="right": the window ending at T holds hours T-5h .. T
    grouped = hours.resample(f"{WINDOW_H}h", label="right", closed="right")
    win = pd.DataFrame(
        {
            "foehn_hours": grouped["foehn"].sum().astype(int),
            "n_hours": grouped["dp_hpa"].count(),
            "dp_max_hpa": grouped["dp_hpa"].max(),
        }
    )
    gust = f"VMAX_10M_{NORTH}"
    if gust in hours:
        win["gust_max_alt"] = grouped[gust].max()
    win["label"] = np.where(win["foehn_hours"] >= min_hours, "foehn", "")
    win.index.name = "window_end"
    return win
