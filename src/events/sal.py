"""SAL (structure, amplitude, location; Wernli et al. 2008) on a masked domain.

Compares a model rain field with the observed one inside an irregular domain
(e.g. Switzerland + 50 km on the CombiPrecip grid), using only the cells where
both have data:

  A  amplitude   (D_mod - D_obs) / (0.5 (D_mod + D_obs)), D = domain mean rain.
                 -2..2; +0.67 = 2 x too much rain, -0.67 = half.
  S  structure   same with V = sum_n R_n V_n / sum_n R_n, V_n = R_n / max_n
                 (R_n total rain of object n). -2..2; S > 0: objects too large
                 or too flat (smooth, widespread rain); S < 0: too small or too
                 peaked (spotty rain).
  L  location    L1 + L2, 0..2. L1 = distance between the centres of mass of
                 the two fields / d (d = largest distance across the domain);
                 L2 = 2 |r_mod - r_obs| / d, r = rain-weighted mean distance of
                 the objects from the centre of mass (how scattered the rain is).

Objects: connected areas (8 neighbours) of rain >= R* = f * R95, f = 1/15,
R95 = 95th percentile of the cells with >= ``wet`` (0.1 mm), for each field on
its own (Wernli et al. 2009), found with ``events.objects.find_objects``;
objects smaller than ``min_size`` cells are dropped. When either field has no
object, S and L are NaN.

How this differs from ``workflow/scripts/verification_sal.py`` (pysteps): there
the domain is a lat/lon rectangle where missing data count as dry and L is
scaled by the rectangle's diagonal. Here cells outside the domain or the radar
coverage are left out, and L is scaled by the largest distance across the
domain itself, which matters for a small, irregular domain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from events.objects import find_objects

F_RSTAR = 1 / 15
WET = 0.1  # mm (in the accumulation period of the field)
MIN_SIZE = 4  # cells
GOOD = 0.2  # |S|, |A| and L below this: a good forecast in all three


def domain_size(area: np.ndarray) -> float:
    """Largest distance (in cells) between two points of the domain ``area``."""
    pts = np.argwhere(area).astype(float)
    hull = pts[ConvexHull(pts).vertices]
    return float(pdist(hull).max())


def _centre(field: np.ndarray) -> np.ndarray:
    tot = field.sum()
    if tot <= 0:
        return np.array([np.nan, np.nan])
    yy, xx = np.indices(field.shape)
    return np.array([(field * yy).sum(), (field * xx).sum()]) / tot


def components(
    field: np.ndarray,
    valid: np.ndarray,
    f_rstar: float = F_RSTAR,
    wet: float = WET,
    min_size: int = MIN_SIZE,
) -> dict:
    """The parts of SAL that depend on one field alone.

    Returns the domain ``mean``, the ``centre`` of mass (cells), the object
    terms ``V`` (rain-weighted scaled volume) and ``r`` (rain-weighted distance
    of the objects from the centre), the number of objects ``n_obj`` and the
    object threshold ``rstar``. Only cells where ``valid`` is True count.
    """
    f = np.where(valid, np.nan_to_num(field), 0.0)
    out = {
        "mean": f[valid].mean() if valid.any() else np.nan,
        "centre": _centre(f),
        "V": np.nan,
        "r": np.nan,
        "n_obj": 0,
        "rstar": np.nan,
    }
    wet_cells = f[valid & (f >= wet)]
    if wet_cells.size == 0:
        return out
    rstar = f_rstar * np.percentile(wet_cells, 95)
    out["rstar"] = rstar
    lab, tab = find_objects(f, valid, max(rstar, wet), min_size)
    if tab.empty:
        return out
    R = tab["total"].to_numpy()
    V = R / tab["max"].to_numpy()
    # rain-weighted centre of each object
    pos = np.array(ndimage.center_of_mass(f, lab, np.arange(1, len(tab) + 1))).reshape(
        -1, 2
    )
    out["V"] = (R * V).sum() / R.sum()
    out["r"] = (R * np.hypot(*(pos - out["centre"]).T)).sum() / R.sum()
    out["n_obj"] = len(tab)
    return out


def _rel(a: float, b: float) -> float:
    s = 0.5 * (a + b)
    return (a - b) / s if s > 0 else np.nan


def sal(obs: dict, mod: dict, d: float) -> dict:
    """S, A, L (and L1, L2) from the ``components`` of the observed and the model
    field, with ``d`` the ``domain_size``; also the means, object counts and R*
    of both fields."""
    L1 = np.hypot(*(mod["centre"] - obs["centre"])) / d
    L2 = 2 * abs(mod["r"] - obs["r"]) / d
    return {
        "S": _rel(mod["V"], obs["V"]),
        "A": _rel(mod["mean"], obs["mean"]),
        "L": L1 + L2,
        "L1": L1,
        "L2": L2,
        "obs_mean": obs["mean"],
        "mod_mean": mod["mean"],
        "obs_n_obj": obs["n_obj"],
        "mod_n_obj": mod["n_obj"],
        "obs_rstar": obs["rstar"],
        "mod_rstar": mod["rstar"],
    }


def wet_windows(d: pd.DataFrame, min_rain: float = 0.1) -> pd.DataFrame:
    """Rows of a SAL table where both the observed and the model domain mean are
    at least ``min_rain``: SAL is meant for rain events."""
    keep = (d["obs_mean"] >= min_rain) & (d["mod_mean"] >= min_rain)
    return d[keep].reset_index(drop=True)


def summary(d: pd.DataFrame, by=("model",), good: float = GOOD) -> pd.DataFrame:
    """Per group: median S, A, L, median |S| and |A|, the share of windows with
    |S|, |A| and L all below ``good``, and the number of windows."""
    d = d.assign(good=(d["S"].abs() < good) & (d["A"].abs() < good) & (d["L"] < good))
    g = d.groupby(list(by), observed=True)
    return pd.DataFrame(
        {
            "S": g["S"].median(),
            "A": g["A"].median(),
            "L": g["L"].median(),
            "|S|": g["S"].apply(lambda x: x.abs().median()),
            "|A|": g["A"].apply(lambda x: x.abs().median()),
            "good": g["good"].mean(),
            "windows": g.size(),
        }
    )
