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

Scoring a model against the stations (model values at the grid cells nearest
LUG and ALT, every 6 h, compared with the station values of the same hour):

- ``model_points``         derived columns of a model point table (dp, ALT wind, foehn)
- ``add_station_values``   join the hourly station values (``foehn_hours`` output)
- ``lead_scores``          POD, FAR, frequency bias of foehn times per lead
- ``strength``             pressure difference and ALT wind at the foehn times
- ``timing``               onset and end error per station foehn episode
- ``model_only_episodes``  model foehn episodes with no station foehn near them
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SOUTH, NORTH = "LUG", "ALT"
WINDOW_H = 6
DP_HPA = 4.0
SOUTH_SECTOR = (135.0, 225.0)


def wind_direction(u, v):
    """Meteorological wind direction (where the wind comes from), degrees."""
    return np.degrees(np.arctan2(-u, -v)) % 360


def is_foehn(dp, direction, dp_hpa: float = DP_HPA, sector=SOUTH_SECTOR):
    """Foehn: pressure difference ``dp`` (hPa) >= ``dp_hpa`` and ``direction``
    within ``sector`` (inclusive). Missing values are never foehn."""
    return (dp >= dp_hpa) & (direction >= sector[0]) & (direction <= sector[1])


def foehn_hours(
    hourly: pd.DataFrame,
    dp_hpa: float = DP_HPA,
    wind_dir: tuple[float, float] = SOUTH_SECTOR,
) -> pd.DataFrame:
    """Add ``dp_hpa`` (LUG - ALT sea-level pressure) and a boolean ``foehn`` column.

    ``hourly`` is indexed by valid time (end of the hour) with columns
    ``PMSL_LUG``, ``PMSL_ALT`` (Pa), ``DD_10M_ALT`` (deg). Hours with any of these
    missing are never foehn hours.
    """
    out = hourly.copy()
    out["dp_hpa"] = (hourly[f"PMSL_{SOUTH}"] - hourly[f"PMSL_{NORTH}"]) / 100.0
    dd = hourly[f"DD_10M_{NORTH}"]
    out["foehn"] = is_foehn(out["dp_hpa"], dd, dp_hpa, wind_dir).fillna(False)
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


# --- scoring a model against the stations -------------------------------------

LEAD_BANDS = [0, 24, 48, 72, 120]
SELECTIONS = {  # which times count as a foehn case (``strength``)
    "station": "foehn at the station",
    "model": "foehn in the model (this source)",
    "union": "foehn at the station or in the model",
}


def model_name(source: pd.Series) -> pd.Series:
    """The model of a source: "<model>" or "<model>/<member>" -> "<model>"."""
    return source.str.split("/").str[0]


def model_points(points: pd.DataFrame) -> pd.DataFrame:
    """Add ``model``, ``dp`` (LUG - ALT, hPa), ``dir_ALT``, ``ff_ALT`` and
    ``foehn`` to a model point table with columns ``source``, ``msl_LUG``,
    ``msl_ALT`` (Pa), ``u_ALT``, ``v_ALT`` (m/s)."""
    pts = points.copy()
    pts["model"] = model_name(pts["source"])
    pts["dp"] = (pts[f"msl_{SOUTH}"] - pts[f"msl_{NORTH}"]) / 100.0
    pts["dir_ALT"] = wind_direction(pts["u_ALT"], pts["v_ALT"])
    pts["ff_ALT"] = np.hypot(pts["u_ALT"], pts["v_ALT"])
    pts["foehn"] = is_foehn(pts["dp"], pts["dir_ALT"])
    return pts


def add_station_values(points: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Join the station values of the same hour (``valid_time``) to a
    ``model_points`` table, as ``obs_dp``, ``obs_dir_ALT``, ``obs_ff_ALT``,
    ``obs_gust_ALT`` and ``obs_foehn`` (1/0, NaN when dp or direction is
    missing). ``hourly``: station table indexed by time with ``dp_hpa``,
    ``DD_10M_ALT``, ``SP_10M_ALT``, ``VMAX_10M_ALT`` (``foehn_hours`` output).
    Step 0 (the start) is dropped."""
    obs = hourly.rename(
        columns={
            "dp_hpa": "obs_dp",
            "DD_10M_ALT": "obs_dir_ALT",
            "SP_10M_ALT": "obs_ff_ALT",
            "VMAX_10M_ALT": "obs_gust_ALT",
        }
    )
    missing = obs[["obs_dp", "obs_dir_ALT"]].isna().any(axis=1)
    obs["obs_foehn"] = (
        is_foehn(obs["obs_dp"], obs["obs_dir_ALT"]).astype(float).where(~missing)
    )
    cols = ["obs_dp", "obs_dir_ALT", "obs_ff_ALT", "obs_gust_ALT", "obs_foehn"]
    out = points.merge(obs[cols], left_on="valid_time", right_index=True, how="left")
    return out[out["step_h"] > 0]


def _scores(g: pd.DataFrame) -> pd.Series:
    o, f = g["obs_foehn"].astype(bool), g["foehn"].astype(bool)
    hits, misses, fa = (o & f).sum(), (o & ~f).sum(), (~o & f).sum()
    return pd.Series(
        {
            "obs_foehn": int(o.sum()),
            "model_foehn": int(f.sum()),
            "times": len(g),
            "pod": hits / max(1, hits + misses),
            "far": fa / max(1, hits + fa),
            "freq_bias": (hits + fa) / max(1, hits + misses),
        }
    )


def lead_scores(df: pd.DataFrame, bands=LEAD_BANDS) -> pd.DataFrame:
    """POD, FAR and frequency bias of foehn times per lead band (h, right-closed)
    and model: mean, min and max over the sources of a model (its members).
    Each ensemble (a model with "<model>/<member>" sources) is also scored as a
    yes/no forecast: foehn when at least half of the members have it. Bands pool
    the leads, as single leads have few station foehn times."""
    d = df.dropna(subset=["obs_foehn"]).copy()
    if bands is not None:
        d["step_h"] = pd.cut(d["step_h"], bands).astype(str)
    per = d.groupby(["step_h", "source"]).apply(_scores, include_groups=False)
    per = per.reset_index()
    per["model"] = model_name(per["source"])
    agg = per.groupby(["step_h", "model"])[["pod", "far", "freq_bias"]].agg(
        ["mean", "min", "max"]
    )
    members = d[d["source"].str.contains("/", regex=False)]
    ensembles = members["model"].unique()
    parts = [agg]
    for model in ensembles:
        m = members[members["model"] == model]
        n = m["source"].nunique()
        ens = m.groupby(["init", "valid_time", "step_h"]).agg(
            foehn=("foehn", "mean"), obs_foehn=("obs_foehn", "first")
        )
        ens["foehn"] = ens["foehn"] >= 0.5
        ens = ens.reset_index().groupby("step_h").apply(_scores, include_groups=False)
        ens.columns = pd.MultiIndex.from_product([ens.columns, ["mean"]])
        label = f"ensemble (>= {int(np.ceil(n / 2))} of {n})"
        ens["model"] = label if len(ensembles) == 1 else f"{model} {label}"
        ens = ens.reset_index().set_index(["step_h", "model"])
        parts.append(ens[[c for c in agg.columns if c in ens.columns]])
    return pd.concat(parts).sort_index()


def strength(df: pd.DataFrame, leads=(24, 48), select: str = "union") -> pd.DataFrame:
    """Model vs station pressure difference and ALT wind speed, per model, at the
    foehn times picked by ``select`` (``SELECTIONS``), lead in (leads].
    "station" alone is biased: picking the station's strongest times makes any
    model look too weak (A. Michel); "union" is the fair choice."""
    d = df[(df["step_h"] > leads[0]) & (df["step_h"] <= leads[1])]
    d = d.dropna(subset=["obs_foehn"])
    pick = {
        "station": d["obs_foehn"] == 1,
        "model": d["foehn"],
        "union": (d["obs_foehn"] == 1) | d["foehn"],
    }[select]
    d = d[pick]
    d = d.assign(south=d["dir_ALT"].between(*SOUTH_SECTOR))
    g = d.groupby("model")
    return pd.DataFrame(
        {
            "times": g.size() / g["source"].nunique(),
            "station dp (hPa)": g["obs_dp"].mean(),
            "model dp (hPa)": g["dp"].mean(),
            "model foehn (%)": 100 * g["foehn"].mean(),
            "station ALT wind (m/s)": g["obs_ff_ALT"].mean(),
            "model ALT wind (m/s)": g["ff_ALT"].mean(),
            "model ALT wind from S (%)": 100 * g["south"].mean(),
        }
    ).round(2)


def runs(times, gap_h: int = 12) -> pd.DataFrame:
    """Runs of times, split by gaps longer than ``gap_h``: ``onset``, ``end``."""
    t = pd.Series(sorted(times))
    if t.empty:
        return pd.DataFrame(columns=["onset", "end"])
    ep = (t.diff() > pd.Timedelta(hours=gap_h)).cumsum()
    return (
        t.groupby(ep.to_numpy())
        .agg(["min", "max"])
        .rename(columns={"min": "onset", "max": "end"})
    )


def episodes(df: pd.DataFrame, gap_h: int = 12) -> pd.DataFrame:
    """Station foehn episodes at the model times: runs of station foehn times,
    split by gaps longer than ``gap_h``."""
    t = df[["valid_time", "obs_foehn"]].drop_duplicates()
    return runs(t.loc[t["obs_foehn"] == 1, "valid_time"], gap_h)


def timing(df: pd.DataFrame, gap_h: int = 12) -> pd.DataFrame:
    """Onset and end error (model - station, hours) per station episode, start and
    source, for station episodes fully inside the forecast range of the start
    (one 6 h time to spare on each side).

    The model's episode is its own run of foehn times (split by gaps > gap_h, as
    for the station): every model episode that overlaps the station episode, or
    is at most gap_h away from it, is taken, and together they give the model's
    onset and end, so errors are not capped. A model episode that runs into the
    first or last lead may have started earlier or ended later: ``onset_cut`` /
    ``end_cut`` mark those."""
    eps = episodes(df, gap_h)
    tol = pd.Timedelta(hours=gap_h)
    spare = pd.Timedelta(hours=WINDOW_H)
    hour = pd.Timedelta("1h")
    rows = []
    for (init, source), g in df.groupby(["init", "source"]):
        first, last = g["valid_time"].min(), g["valid_time"].max()
        meps = runs(g.loc[g["foehn"], "valid_time"], gap_h)
        for _, e in eps.iterrows():
            if e["onset"] - spare < first or e["end"] + spare > last:
                continue
            m = meps[
                (meps["onset"] <= e["end"] + tol) & (meps["end"] >= e["onset"] - tol)
            ]
            found = len(m) > 0
            on, end = (m["onset"].min(), m["end"].max()) if found else (pd.NaT, pd.NaT)
            rows.append(
                {
                    "init": init,
                    "source": source,
                    "model": source.split("/")[0],
                    "onset": e["onset"],
                    "lead_onset_h": (e["onset"] - init) / hour,
                    "station_hours": (e["end"] - e["onset"]) / hour + WINDOW_H,
                    "found": found,
                    "onset_err_h": (on - e["onset"]) / hour if found else np.nan,
                    "end_err_h": (end - e["end"]) / hour if found else np.nan,
                    "onset_cut": found and on == first,
                    "end_cut": found and end == last,
                }
            )
    return pd.DataFrame(rows)


def model_only_episodes(df: pd.DataFrame, gap_h: int = 12) -> pd.DataFrame:
    """Model foehn episodes with no station foehn episode within ``gap_h`` (false
    alarm episodes), per model: their number, their share of all model episodes
    and the number per start and source. Episodes that touch the first or last
    lead are left out."""
    st = episodes(df, gap_h)
    tol = pd.Timedelta(hours=gap_h)
    rows = []
    for (init, source), g in df.groupby(["init", "source"]):
        first, last = g["valid_time"].min(), g["valid_time"].max()
        for _, m in runs(g.loc[g["foehn"], "valid_time"], gap_h).iterrows():
            if m["onset"] == first or m["end"] == last:
                continue
            hit = (
                (st["onset"] <= m["end"] + tol) & (st["end"] >= m["onset"] - tol)
            ).any()
            rows.append(
                {
                    "init": init,
                    "source": source,
                    "model": source.split("/")[0],
                    "station": hit,
                }
            )
    r = pd.DataFrame(rows)
    n_runs = df.groupby("model")[["init", "source"]].apply(
        lambda x: len(x.drop_duplicates())
    )
    out = r.groupby("model").agg(
        model_episodes=("station", "size"),
        without_station=("station", lambda x: (~x).sum()),
    )
    out["share_without_station"] = out["without_station"] / out["model_episodes"]
    out["per_start"] = out["without_station"] / n_runs
    return out.round(2)
