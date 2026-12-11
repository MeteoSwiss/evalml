"""Helpers for accumulated fields (e.g. precipitation) shared by the data loaders.

Kept in a separate module so that both ``data_input`` and ``data_input.inca`` can
use them without importing each other.
"""

import numpy as np
import xarray as xr


def _minutes_td(minutes: int) -> np.timedelta64:
    return np.timedelta64(minutes, "m").astype("timedelta64[ns]")


def accumulate_from_period(
    da_period: xr.DataArray,
    steps: list[int],
    period_minutes: int = 60,
    step_minutes: int = 60,
    skipna: bool = True,
) -> xr.DataArray:
    """Reconstruct cumulative-from-start from period-accumulated values.

    ``da_period`` holds the amount accumulated over the ``period_minutes`` before
    each step (e.g. 10-min or hourly precipitation). It must have a 'step'
    dimension with timedelta64 coordinates every ``period_minutes`` from one period
    through max(steps). Computes the cumulative sum, prepends step=0 with value 0
    (IC), then subsets to ``steps``, which are counted in units of ``step_minutes``
    (60: hours, 1: minutes).

    A step that is not a whole number of periods (e.g. +10 min from hourly
    accumulations) cannot be reconstructed and is NaN.

    With ``skipna=False`` a missing (NaN) period makes all later cumulative
    values NaN instead of counting as zero precipitation.
    """
    end = max(steps) * step_minutes
    slots = [_minutes_td(m) for m in range(period_minutes, end + 1, period_minutes)]
    all_p = da_period.sel(step=slots)
    cumul = all_p.cumsum(dim="step", skipna=skipna)
    # expand_dims ensures step is the leading dimension in step0 before concat.
    # Also assign the correct time coord for step=0 (= time of the first period
    # minus one period = reftime) so it agrees with plain-param DataArrays that
    # have time=reftime at step=0, preventing a MergeError when the variables are
    # combined into one Dataset.
    step0 = xr.zeros_like(cumul.isel(step=0)).expand_dims(
        step=[np.timedelta64(0, "ns")]
    )
    if "time" in all_p.coords:
        ref_time = all_p["time"].values[0] - _minutes_td(period_minutes)
        step0 = step0.assign_coords(time=("step", np.array([ref_time])))
    cumul = xr.concat([step0, cumul], dim="step")

    wanted = [_minutes_td(s * step_minutes) for s in steps]
    if all((s * step_minutes) % period_minutes == 0 for s in steps):
        return cumul.sel(step=wanted)
    # Steps between periods are NaN. Their valid time would be NaT, which would
    # clash with the plain params' time coordinate: drop it (the callers rebuild
    # the valid time from the step).
    return cumul.drop_vars("time", errors="ignore").reindex(step=wanted)


def accumulate_from_hourly(
    da_1h: xr.DataArray, steps: list[int], skipna: bool = True
) -> xr.DataArray:
    """Reconstruct cumulative-from-start from 1H period-accumulated values.

    da_1h must have a 'step' dimension with hourly timedelta64 coordinates
    covering steps 1h through max(steps); ``steps`` are in hours. See
    :func:`accumulate_from_period`.
    """
    return accumulate_from_period(da_1h, steps, 60, 60, skipna=skipna)
