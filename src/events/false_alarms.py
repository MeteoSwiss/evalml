"""False alarms of rain systems: which ones are made up, and where systems are.

A model system that is a bit off in place or strength is a different error from
one with no observed rain anywhere near it. This module separates the two, on
object tables (one row per rain system, as built from ``events.objects``), so
nothing is recomputed from the fields:

- **Far false alarm:** a model system (>= ``thresholds``) with no observed rain
  at all (no observed system >= ``any_rain``, of any size or strength) within
  D km and +-``dt`` windows. Those are made up, not misplaced. The same the
  other way round: an observed system with no model rain near it is a far miss.
  Distance = between the edges, approximated from the centres and sizes:
  max(0, d_centres - r_a - r_b), r = sqrt(area / pi). Exact for round systems;
  for long bands the true edge distance can be shorter, so the counts are an
  upper bound. Systems with their centre closer than D to the edge of the
  domain can be left out (``far_rates(edge=True)``): the rain that would excuse
  them may lie outside the observed domain.
- **Density:** systems per grid box per 100 windows, for maps.

The object table needs the columns ``init``, ``source``, ``model``, ``role``
("obs" or "fcst"), ``threshold``, ``lead_h``, ``window_end``, ``size`` (cells),
``cy``, ``cx`` (centre, cells). Cells are assumed to be 1 km, so distances in
cells are km.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

KEYS = ["init", "source"]
ANY_RAIN = 1.0  # mm in 6 h: the lowest threshold of the object tables
THRESHOLDS = (5.0, 20.0)
DISTANCES = (25, 50, 100)  # km
WINDOW_H = 6


def edge_distance(area: np.ndarray) -> np.ndarray:
    """Distance (cells) from each cell of the domain ``area`` to its edge (0 outside)."""
    return distance_transform_edt(area)


def nearest_edge(a_win, a_y, a_x, a_r, b_win, b_y, b_x, b_r, dt: int = 1) -> np.ndarray:
    """For each system in a: edge distance to the nearest system in b within
    ``dt`` windows; inf if there is none. ``*_win`` window index, ``*_y``,
    ``*_x`` centre, ``*_r`` radius."""
    out = np.full(len(a_win), np.inf)
    if len(b_win) == 0:
        return out
    for w in np.unique(a_win):
        ia = np.flatnonzero(a_win == w)
        ib = np.flatnonzero(np.abs(b_win - w) <= dt)
        if ib.size == 0:
            continue
        d = np.hypot(a_y[ia, None] - b_y[None, ib], a_x[ia, None] - b_x[None, ib])
        d = np.clip(d - a_r[ia, None] - b_r[None, ib], 0, None)
        out[ia] = d.min(axis=1)
    return out


def nearest_any_rain(
    obj: pd.DataFrame,
    edge: np.ndarray,
    thresholds=THRESHOLDS,
    any_rain: float = ANY_RAIN,
    dt: int = 1,
) -> pd.DataFrame:
    """Systems >= ``thresholds`` (observed and model) with ``d_any``: edge
    distance to the nearest system >= ``any_rain`` on the other side, within
    ``dt`` windows (1: +-6 h); and ``edge_km``: distance of the centre to the
    domain edge, read from ``edge`` (``edge_distance``)."""
    o = obj[obj["threshold"].isin([*thresholds, any_rain])].reset_index(drop=True)
    win = (o["lead_h"] // WINDOW_H).to_numpy(int)
    y, x = o["cy"].to_numpy(float), o["cx"].to_numpy(float)
    r = np.sqrt(o["size"].to_numpy(float) / np.pi)
    is_obs = (o["role"] == "obs").to_numpy()
    is_any = (o["threshold"] == any_rain).to_numpy()
    d_any = np.full(len(o), np.nan)
    for idx in o.groupby(KEYS, sort=False, observed=True).indices.values():
        # observed systems vs model rain, model systems vs observed rain
        for side_a in (True, False):
            a = idx[(is_obs[idx] == side_a) & ~is_any[idx]]
            b = idx[(is_obs[idx] != side_a) & is_any[idx]]
            if a.size:
                d_any[a] = nearest_edge(
                    win[a], y[a], x[a], r[a], win[b], y[b], x[b], r[b], dt
                )
    iy = np.clip(np.round(y).astype(int), 0, edge.shape[0] - 1)
    ix = np.clip(np.round(x).astype(int), 0, edge.shape[1] - 1)
    o = o.assign(d_any=d_any, edge_km=edge[iy, ix])
    return o[~is_any].reset_index(drop=True)


def far_rates(
    fa: pd.DataFrame, by=("model", "threshold"), distances=DISTANCES, edge: bool = True
) -> pd.DataFrame:
    """Per distance D and ``by`` group, from a ``nearest_any_rain`` table: share of
    model systems with no observed rain within D (``far_fa``), share of observed
    systems with no model rain within D (``far_miss``), far false alarms per
    window, and the numbers of systems. ``edge``: only systems whose centre is at
    least D from the domain edge. Per source first, then the mean over the
    sources of a group (e.g. the members of an ensemble)."""
    rows = []
    nwin = fa.groupby([*by, "source"], observed=True).apply(
        lambda g: g[["init", "window_end"]].drop_duplicates().shape[0],
        include_groups=False,
    )
    for D in distances:
        t = (fa[fa["edge_km"] >= D] if edge else fa).assign(
            far=lambda t: t["d_any"] > D
        )
        per = (
            t.groupby([*by, "source", "role"], observed=True)["far"]
            .agg(["mean", "sum", "size"])
            .unstack("role")
        )
        res = pd.DataFrame(
            {
                "far_fa": per[("mean", "fcst")],
                "far_miss": per[("mean", "obs")],
                "far_fa_per_window": per[("sum", "fcst")] / nwin,
                "model_systems": per[("size", "fcst")],
                "radar_systems": per[("size", "obs")],
            }
        )
        rows.append(res.groupby(list(by), observed=True).mean().assign(D=D))
    return pd.concat(rows).reset_index().set_index([*by, "D"]).sort_index()


def density(
    systems: pd.DataFrame, n_windows: int, shape: tuple[int, int], cell: int = 10
) -> np.ndarray:
    """Systems (centres) per ``cell`` x ``cell`` box per 100 windows, on a grid of
    ``shape`` cells."""
    ny, nx = shape[0] // cell + 1, shape[1] // cell + 1
    h = np.zeros((ny, nx))
    iy = (systems["cy"] // cell).astype(int)
    ix = (systems["cx"] // cell).astype(int)
    np.add.at(h, (iy, ix), 1)
    return 100 * h / max(1, n_windows)
